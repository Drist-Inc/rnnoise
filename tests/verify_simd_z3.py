#!/usr/bin/env python3
"""Layer 5: Formal SMT (Z3 BitVec) verification + mutant refutation for RNNoise SIMD kernels.

Inspired by pg83/str's dev/proof/ methodology ("a proof that cannot fail proves nothing"):
proves UNSAT (zero counterexamples across the entire bitvector domain) for integer SIMD
kernels in src/vec_avx.h and src/vec_neon.h, RTCD CPUID/XCR0 #UD-freedom in src/rtcd_x86.c,
and weight-parser bounds in src/parse_lpcnet_weights.c, AND verifies that deliberate
code/precondition mutants are refuted with concrete SAT counterexamples.

Verified obligations:
  1. SSE2 mm_dpbusds_epi32 (src/vec_avx.h) == exact int32 dot product for all 2^96 inputs.
  2. SSSE3/AVX2 pmaddubsw+pmaddwd+paddd == AVX-VNNI/AVX512-VNNI vpdpbusds == SSE2 under
     RNNoise's exact u in [0, 254] and pairwise weight bound <= 129 (tight bound).
  3. AVX2 vector_ps_to_epi8 packus_epi32 -> permute4x64(0xD8) -> packus_epi16 -> lo64
     == exact 8-lane clamp_u8(xi[0..7]) for all xi <= 32767.
  4. AVX-512 vpmovusdb unsigned saturation and 4-accumulator vpdpbusds tree reduction.
  5. ARM64 NEON vdotprod fallback (vmull_s8 + vpaddq_s16 + vpadalq_s16) == vdotq_s32
     for all quantized activations in [-127, 127] and int8 weights in [-128, 127].
  6. Weight parser framing, sparse index bounds, and 64-bit mul_size_checked invariants.
  7. x86_64 RTCD CPUID + XCR0 (_xgetbv) #UD-freedom in src/rtcd_x86.c over unconstrained
     symbolic CPUID/XCR0 BitVecs (xgetbv OSXSAVE guard + all dispatched SIMD paths).
  8. Mutant refutation suite (12 deliberate mutants across SIMD, parser, and RTCD):
     all MUST return SAT.

Supports incremental K-hash proof caching via --cache-dir / RNNOISE_PROOF_CACHE, keyed
by the normalized SHA-256 ASM signature (K-hash) + SHA-256 of this script.
"""

import argparse
import hashlib
import os
import pathlib
import sys

TESTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from check_isa import compute_archive_khash, file_sha256, load_cache_entry, save_cache_entry


def compute_source_khash() -> str:
    """Fallback content-addressed K-hash over verified C/header sources when --archive is omitted."""
    rel_paths = (
        "src/rtcd_x86.c",
        "src/vec_avx.h",
        "src/vec_neon.h",
        "src/parse_lpcnet_weights.c",
    )
    h = hashlib.sha256()
    for rel in rel_paths:
        p = REPO_ROOT / rel
        if p.is_file():
            h.update(f"{rel}:{file_sha256(p)}\n".encode("ascii"))
    return h.hexdigest()


def resolve_khash(args) -> str:
    if args.khash:
        return args.khash
    if args.archive:
        khash, _ = compute_archive_khash(args.objdump, args.archive, args.arch)
        return khash
    return compute_source_khash()


def run_z3_proofs() -> None:
    import z3

    def bv_sat_s16(x18: z3.BitVecRef) -> z3.BitVecRef:
        """Saturate signed 18-bit BitVec to signed 16-bit [-32768, 32767]."""
        lo = z3.BitVecVal(-32768, 18)
        hi = z3.BitVecVal(32767, 18)
        clamped = z3.If(x18 < lo, lo, z3.If(x18 > hi, hi, x18))
        return z3.Extract(15, 0, clamped)

    def bv_sat_s32(x34: z3.BitVecRef) -> z3.BitVecRef:
        """Saturate signed 34-bit BitVec to signed 32-bit [-2^31, 2^31 - 1]."""
        lo = z3.BitVecVal(-(1 << 31), 34)
        hi = z3.BitVecVal((1 << 31) - 1, 34)
        clamped = z3.If(x34 < lo, lo, z3.If(x34 > hi, hi, x34))
        return z3.Extract(31, 0, clamped)

    def bv_sat_u16_from_s32(x32: z3.BitVecRef) -> z3.BitVecRef:
        """Intel PACKUSDW semantics: saturate signed 32-bit to unsigned 16-bit [0, 65535]."""
        zero = z3.BitVecVal(0, 32)
        hi = z3.BitVecVal(65535, 32)
        clamped = z3.If(x32 < zero, zero, z3.If(x32 > hi, hi, x32))
        return z3.Extract(15, 0, clamped)

    def bv_sat_u8_from_s16(x16: z3.BitVecRef) -> z3.BitVecRef:
        """Intel PACKUSWB semantics: saturate signed 16-bit to unsigned 8-bit [0, 255]."""
        zero = z3.BitVecVal(0, 16)
        hi = z3.BitVecVal(255, 16)
        clamped = z3.If(x16 < zero, zero, z3.If(x16 > hi, hi, x16))
        return z3.Extract(7, 0, clamped)

    def require_unsat(solver: z3.Solver, label: str) -> None:
        solver.set(timeout=60_000)
        res = solver.check()
        if res != z3.unsat:
            model_str = f" model={solver.model()}" if res == z3.sat else ""
            sys.stderr.write(f"[FAIL] Z3 expected UNSAT for {label}, got {res}{model_str}\n")
            sys.exit(1)
        print(f"  [Q.E.D.] {label} (UNSAT)")

    def require_sat_mutant(solver: z3.Solver, label: str) -> None:
        solver.set(timeout=60_000)
        res = solver.check()
        if res != z3.sat:
            sys.stderr.write(f"[FAIL] Z3 mutant was NOT refuted for {label} (got {res})\n")
            sys.exit(1)
        print(f"  [REFUTED] mutant: {label} (SAT counterexample found)")

    def model_sse2_dpbusds(a32: z3.BitVecRef, b32: z3.BitVecRef, src32: z3.BitVecRef,
                           mutant_logical_shift: bool = False) -> z3.BitVecRef:
        """Exact bit-level model of mm_dpbusds_epi32 in src/vec_avx.h (one 32-bit lane)."""
        a_lo16 = z3.Extract(15, 0, a32)
        a_hi16 = z3.Extract(31, 16, a32)
        b_lo16 = z3.Extract(15, 0, b32)
        b_hi16 = z3.Extract(31, 16, b32)

        ah0 = z3.LShR(a_lo16, z3.BitVecVal(8, 16))
        ah1 = z3.LShR(a_hi16, z3.BitVecVal(8, 16))
        if mutant_logical_shift:
            bh0 = z3.LShR(b_lo16, z3.BitVecVal(8, 16))
            bh1 = z3.LShR(b_hi16, z3.BitVecVal(8, 16))
        else:
            bh0 = b_lo16 >> z3.BitVecVal(8, 16)
            bh1 = b_hi16 >> z3.BitVecVal(8, 16)

        al0 = a_lo16 & z3.BitVecVal(0x00FF, 16)
        al1 = a_hi16 & z3.BitVecVal(0x00FF, 16)
        bl0 = (b_lo16 << z3.BitVecVal(8, 16)) >> z3.BitVecVal(8, 16)
        bl1 = (b_hi16 << z3.BitVecVal(8, 16)) >> z3.BitVecVal(8, 16)

        madd_h = (z3.SignExt(16, ah0) * z3.SignExt(16, bh0)) + (z3.SignExt(16, ah1) * z3.SignExt(16, bh1))
        madd_l = (z3.SignExt(16, al0) * z3.SignExt(16, bl0)) + (z3.SignExt(16, al1) * z3.SignExt(16, bl1))
        return src32 + (madd_h + madd_l)

    def mul_u8_s8_s17(u8: z3.BitVecRef, w8: z3.BitVecRef) -> z3.BitVecRef:
        """Exact u8 * s8 product in [-32640, 32385] represented as signed 17-bit BitVec."""
        return z3.ZeroExt(9, u8) * z3.SignExt(9, w8)

    def verify_sse2_dpbusds() -> None:
        s = z3.Solver()
        u = [z3.BitVec(f"sse2_u_{i}", 8) for i in range(4)]
        w = [z3.BitVec(f"sse2_w_{i}", 8) for i in range(4)]
        src = z3.BitVec("sse2_src", 32)
        a32 = z3.Concat(u[3], u[2], u[1], u[0])
        b32 = z3.Concat(w[3], w[2], w[1], w[0])

        sse2_res = model_sse2_dpbusds(a32, b32, src, mutant_logical_shift=False)
        scalar_res = src + sum(z3.ZeroExt(24, u[i]) * z3.SignExt(24, w[i]) for i in range(4))
        s.add(sse2_res != scalar_res)
        require_unsat(s, "SSE2 mm_dpbusds_epi32 == exact int32 scalar (all 2^96 inputs)")

        sm = z3.Solver()
        mut_res = model_sse2_dpbusds(a32, b32, src, mutant_logical_shift=True)
        sm.add(mut_res != scalar_res)
        require_sat_mutant(sm, "SSE2 mm_dpbusds_epi32 with srli instead of srai")

    def verify_avx2_vs_vnni_dpbusds() -> None:
        def build_pair_solver(weight_bound: int) -> z3.Solver:
            s = z3.Solver()
            u0 = z3.BitVec(f"dp_u0_{weight_bound}", 8)
            u1 = z3.BitVec(f"dp_u1_{weight_bound}", 8)
            w0 = z3.BitVec(f"dp_w0_{weight_bound}", 8)
            w1 = z3.BitVec(f"dp_w1_{weight_bound}", 8)

            s.add(z3.ULE(u0, z3.BitVecVal(254, 8)))
            s.add(z3.ULE(u1, z3.BitVecVal(254, 8)))

            zero16 = z3.BitVecVal(0, 16)
            bound16 = z3.BitVecVal(weight_bound, 16)
            w0s = z3.SignExt(8, w0)
            w1s = z3.SignExt(8, w1)
            pos_sum = z3.If(w0s >= zero16, w0s, zero16) + z3.If(w1s >= zero16, w1s, zero16)
            neg_sum = z3.If(-w0s >= zero16, -w0s, zero16) + z3.If(-w1s >= zero16, -w1s, zero16)
            s.add(pos_sum <= bound16, neg_sum <= bound16)

            exact18 = z3.SignExt(1, mul_u8_s8_s17(u0, w0)) + z3.SignExt(1, mul_u8_s8_s17(u1, w1))
            sat16 = bv_sat_s16(exact18)
            s.add(z3.SignExt(2, sat16) != exact18)
            return s

        require_unsat(
            build_pair_solver(129),
            "SSSE3/AVX2 pmaddubsw non-saturation under u<=254 & pair_bound<=129 (exact s16)",
        )
        require_sat_mutant(
            build_pair_solver(130),
            "pmaddubsw saturation when pairwise weight bound is relaxed to 130 (tightness check)",
        )

        sc = z3.Solver()
        p0 = z3.BitVec("dp_p0", 16)
        p1 = z3.BitVec("dp_p1", 16)
        src = z3.BitVec("dp_src", 32)
        sc.add(p0 >= z3.BitVecVal(-32766, 16), p0 <= z3.BitVecVal(32766, 16))
        sc.add(p1 >= z3.BitVecVal(-32766, 16), p1 <= z3.BitVecVal(32766, 16))
        margin = z3.BitVecVal(65532, 32)
        sc.add(src >= z3.BitVecVal(-(1 << 31), 32) + margin)
        sc.add(src <= z3.BitVecVal((1 << 31) - 1, 32) - margin)

        avx2_res = src + (z3.SignExt(16, p0) + z3.SignExt(16, p1))
        wide34 = z3.SignExt(2, src) + z3.SignExt(18, p0) + z3.SignExt(18, p1)
        vnni_res = bv_sat_s32(wide34)
        sc.add(avx2_res != vnni_res)
        require_unsat(
            sc,
            "SSSE3/AVX2 (pmaddwd+paddd) == VNNI (vpdpbusds) == SSE2 composition (no s32 sat)",
        )

    def model_avx2_pack_epi32_to_u8(xi, perm_imm: int):
        q0 = z3.Concat(
            bv_sat_u16_from_s32(xi[3]),
            bv_sat_u16_from_s32(xi[2]),
            bv_sat_u16_from_s32(xi[1]),
            bv_sat_u16_from_s32(xi[0]),
        )
        q1 = z3.BitVecVal(0, 64)
        q2 = z3.Concat(
            bv_sat_u16_from_s32(xi[7]),
            bv_sat_u16_from_s32(xi[6]),
            bv_sat_u16_from_s32(xi[5]),
            bv_sat_u16_from_s32(xi[4]),
        )
        q3 = z3.BitVecVal(0, 64)
        qwords = [q0, q1, q2, q3]
        p = [qwords[(perm_imm >> (2 * k)) & 3] for k in range(4)]
        lo128 = z3.Concat(p[1], p[0])
        s16_lanes = [z3.Extract(16 * k + 15, 16 * k, lo128) for k in range(8)]
        return [bv_sat_u8_from_s16(v) for v in s16_lanes]

    def verify_avx2_vector_ps_to_epi8_pack() -> None:
        xi = [z3.BitVec(f"pack_xi_{k}", 32) for k in range(8)]
        ref_bytes = [
            z3.Extract(
                7,
                0,
                z3.If(
                    xi[k] < z3.BitVecVal(0, 32),
                    z3.BitVecVal(0, 32),
                    z3.If(xi[k] > z3.BitVecVal(255, 32), z3.BitVecVal(255, 32), xi[k]),
                ),
            )
            for k in range(8)
        ]

        s = z3.Solver()
        for x in xi:
            s.add(x <= z3.BitVecVal(32767, 32))
        out_bytes = model_avx2_pack_epi32_to_u8(xi, perm_imm=0xD8)
        s.add(z3.Or(*[out_bytes[k] != ref_bytes[k] for k in range(8)]))
        require_unsat(
            s,
            "AVX2 vector_ps_to_epi8 packus_epi32+permute4x64(0xD8)+packus_epi16 == clamp_u8 (xi<=32767)",
        )

        sm = z3.Solver()
        for x in xi:
            sm.add(x >= z3.BitVecVal(0, 32), x <= z3.BitVecVal(254, 32))
        mut_bytes = model_avx2_pack_epi32_to_u8(xi, perm_imm=0xE4)
        sm.add(z3.Or(*[mut_bytes[k] != ref_bytes[k] for k in range(8)]))
        require_sat_mutant(sm, "AVX2 vector_ps_to_epi8 with permute4x64(0xE4) instead of 0xD8")

    def verify_neon_vdotprod() -> None:
        def build_solver(allow_neg128_activation: bool) -> z3.Solver:
            s = z3.Solver()
            tag = "mut" if allow_neg128_activation else "ok"
            a = [z3.BitVec(f"neon_{tag}_a_{i}", 8) for i in range(4)]
            b = [z3.BitVec(f"neon_{tag}_b_{i}", 8) for i in range(4)]
            acc = z3.BitVec(f"neon_{tag}_acc", 32)

            if not allow_neg128_activation:
                for bi in b:
                    s.add(bi >= z3.BitVecVal(-127, 8))

            prod = [z3.SignExt(8, a[i]) * z3.SignExt(8, b[i]) for i in range(4)]
            pair0 = prod[0] + prod[1]
            pair1 = prod[2] + prod[3]
            neon_fallback = acc + z3.SignExt(16, pair0) + z3.SignExt(16, pair1)
            neon_sdot = acc + sum(z3.SignExt(16, prod[i]) for i in range(4))
            s.add(neon_fallback != neon_sdot)
            return s

        require_unsat(
            build_solver(allow_neg128_activation=False),
            "ARM64 NEON vdotprod fallback (vmull_s8+vpaddq_s16+vpadalq_s16) == vdotq_s32 (b in [-127,127])",
        )
        require_sat_mutant(
            build_solver(allow_neg128_activation=True),
            "ARM64 NEON vdotprod fallback without b>=-127 (catches -128*-128 + -128*-128 int16 wrap)",
        )

    def verify_weight_parser_invariants() -> None:
        def build_parse_record_solver(mutant_overflow_check: bool) -> z3.Solver:
            s = z3.Solver()
            tag = "mut" if mutant_overflow_check else "ok"
            length = z3.BitVec(f"pr_len_{tag}", 32)
            h_size = z3.BitVec(f"pr_size_{tag}", 32)
            h_block = z3.BitVec(f"pr_blk_{tag}", 32)
            hdr = z3.BitVecVal(64, 32)

            s.add(length >= hdr)
            s.add(h_size > z3.BitVecVal(0, 32))
            s.add(h_block >= h_size)
            if mutant_overflow_check:
                s.add(h_block + hdr <= length)
            else:
                s.add(h_block <= length - hdr)

            len64 = z3.SignExt(32, length)
            blk64 = z3.SignExt(32, h_block)
            sz64 = z3.SignExt(32, h_size)
            step32 = h_block + hdr
            step64 = blk64 + z3.BitVecVal(64, 64)
            new_len32 = length - step32
            new_len64 = len64 - step64

            safe = z3.And(
                z3.SignExt(32, step32) == step64,
                z3.SignExt(32, new_len32) == new_len64,
                new_len64 >= z3.BitVecVal(0, 64),
                new_len64 < len64,
                z3.BitVecVal(64, 64) + sz64 <= len64,
            )
            s.add(z3.Not(safe))
            return s

        require_unsat(
            build_parse_record_solver(mutant_overflow_check=False),
            "parse_record framing: 0 <= new_len < len (termination), no s32 overflow, payload in-bounds",
        )
        require_sat_mutant(
            build_parse_record_solver(mutant_overflow_check=True),
            "parse_record with overflowing (h.block_size + 64 <= len) check",
        )

        def build_idx_solver(mutant_pos_slack: int) -> z3.Solver:
            s = z3.Solver()
            tag = f"s{mutant_pos_slack}"
            nb_in = z3.BitVec(f"idx_nbin_{tag}", 32)
            remain = z3.BitVec(f"idx_rem_{tag}", 32)
            nb_blocks = z3.BitVec(f"idx_nblk_{tag}", 32)
            pos = z3.BitVec(f"idx_pos_{tag}", 32)
            total_blocks = z3.BitVec(f"idx_tot_{tag}", 32)
            int_max = z3.BitVecVal(0x7FFFFFFF, 32)

            s.add(nb_in >= z3.BitVecVal(4, 32), nb_in <= z3.BitVecVal(2048, 32))
            s.add(remain > z3.BitVecVal(0, 32))
            s.add(nb_blocks >= z3.BitVecVal(0, 32), nb_blocks <= remain - z3.BitVecVal(1, 32))
            s.add(pos >= z3.BitVecVal(0, 32), pos <= nb_in - z3.BitVecVal(4 - mutant_pos_slack, 32))
            s.add((pos & z3.BitVecVal(3, 32)) == z3.BitVecVal(0, 32))
            s.add(total_blocks >= z3.BitVecVal(0, 32))
            s.add(total_blocks <= (int_max / z3.BitVecVal(32, 32)) - nb_blocks)

            new_remain = remain - (nb_blocks + z3.BitVecVal(1, 32))
            new_total64 = z3.SignExt(32, total_blocks) + z3.SignExt(32, nb_blocks)
            elems64 = new_total64 * z3.BitVecVal(32, 64)

            safe = z3.And(
                pos >= z3.BitVecVal(0, 32),
                pos + z3.BitVecVal(3, 32) < nb_in,
                new_remain >= z3.BitVecVal(0, 32),
                new_remain < remain,
                elems64 <= z3.BitVecVal(0x7FFFFFFF, 64),
            )
            s.add(z3.Not(safe))
            return s

        require_unsat(
            build_idx_solver(mutant_pos_slack=0),
            "find_idx_check: x[pos..pos+3] in-bounds, 32*total_blocks <= INT_MAX, strict termination",
        )
        require_sat_mutant(
            build_idx_solver(mutant_pos_slack=1),
            "find_idx_check allowing pos <= nb_in - 3 (catches 1-byte over-read in sparse_cgemv8x4)",
        )

        def build_mul_solver(mutant_strict_lt: bool) -> z3.Solver:
            s = z3.Solver()
            tag = "mut" if mutant_strict_lt else "ok"
            a = z3.Int(f"mul_a_{tag}")
            b = z3.Int(f"mul_b_{tag}")
            q = z3.Int(f"mul_q_{tag}")
            size_max = (1 << 64) - 1
            s.add(a >= 0, a <= size_max, b >= 0, b <= size_max)
            s.add(z3.Implies(a > 0, z3.And(q >= 0, a * q <= size_max, a * (q + 1) > size_max)))
            exact_fits = (a * b <= size_max)
            if mutant_strict_lt:
                guarded = z3.Or(a == 0, b < q)
            else:
                guarded = z3.Or(a == 0, b <= q)
            s.add(guarded != exact_fits)
            return s

        require_unsat(
            build_mul_solver(mutant_strict_lt=False),
            "mul_size_checked (64-bit): (a==0 || b<=SIZE_MAX/a) <=> exact a*b <= SIZE_MAX",
        )
        require_sat_mutant(
            build_mul_solver(mutant_strict_lt=True),
            "mul_size_checked (64-bit) with strict '<' instead of '<=' (rejects valid a=1, b=SIZE_MAX)",
        )

    def verify_avx512_vpmovusdb_and_4acc() -> None:
        def build_vpmovusdb_solver(allow_negative: bool) -> z3.Solver:
            s = z3.Solver()
            xi = z3.BitVec(f"zmm_xi_{allow_negative}", 32)
            if not allow_negative:
                s.add(xi >= z3.BitVecVal(0, 32))
            vpmovusdb = z3.Extract(
                7, 0,
                z3.If(z3.UGT(xi, z3.BitVecVal(255, 32)), z3.BitVecVal(255, 32), xi),
            )
            signed_clamp = z3.Extract(
                7, 0,
                z3.If(
                    xi < z3.BitVecVal(0, 32),
                    z3.BitVecVal(0, 32),
                    z3.If(xi > z3.BitVecVal(255, 32), z3.BitVecVal(255, 32), xi),
                ),
            )
            s.add(vpmovusdb != signed_clamp)
            return s

        require_unsat(
            build_vpmovusdb_solver(allow_negative=False),
            "AVX-512 vpmovusdb (_mm512_cvtusepi32_epi8) == signed clamp_u8 for all xi >= 0",
        )
        require_sat_mutant(
            build_vpmovusdb_solver(allow_negative=True),
            "AVX-512 vpmovusdb without lower-bound clamp (negative xi wraps to 255)",
        )

        s = z3.Solver()
        bound = z3.BitVecVal(2048 * 254 * 128, 34)
        accs = [z3.BitVec(f"acc4_{k}", 32) for k in range(4)]
        for a in accs:
            a34 = z3.SignExt(2, a)
            s.add(a34 >= -bound, a34 <= bound)
        tree = (accs[0] + accs[1]) + (accs[2] + accs[3])
        seq = ((accs[0] + accs[1]) + accs[2]) + accs[3]
        exact34 = sum(z3.SignExt(2, a) for a in accs)
        s.add(z3.Or(tree != seq, z3.SignExt(2, tree) != exact34))
        require_unsat(
            s,
            "4-accumulator vpdpbusds tree reduction == sequential int32 sum (no overflow for cols<=2048)",
        )

    def verify_rtcd_ud_freedom() -> None:
        """Model src/rtcd_x86.c CPUID + XCR0 (_xgetbv) detection and dispatch for #UD-freedom."""
        def bit_set(bv: z3.BitVecRef, bit: int) -> z3.BoolRef:
            return (bv & z3.BitVecVal(1 << bit, bv.size())) != z3.BitVecVal(0, bv.size())

        def build_rtcd_solver(
            tag: str,
            mutant_drop_xcr0_zmm: bool = False,
            mutant_drop_osxsave: bool = False,
            mutant_drop_avx512vl: bool = False,
            mutant_drop_leaf7_subleaf: bool = False,
        ) -> z3.Solver:
            s = z3.Solver()
            max_leaf = z3.BitVec(f"rtcd_{tag}_max_leaf", 32)
            ecx1 = z3.BitVec(f"rtcd_{tag}_ecx1", 32)
            xcr0 = z3.BitVec(f"rtcd_{tag}_xcr0", 64)
            leaf7_eax = z3.BitVec(f"rtcd_{tag}_leaf7_eax", 32)
            leaf7_ebx = z3.BitVec(f"rtcd_{tag}_leaf7_ebx", 32)
            leaf7_ecx = z3.BitVec(f"rtcd_{tag}_leaf7_ecx", 32)
            leaf7_1_eax = z3.BitVec(f"rtcd_{tag}_leaf7_1_eax", 32)
            have_avx_vnni = z3.Bool(f"rtcd_{tag}_have_avx_vnni")
            have_avx512_vnni = z3.Bool(f"rtcd_{tag}_have_avx512_vnni")
            override_arch = z3.BitVec(f"rtcd_{tag}_override", 32)

            # Hardware / OS ground-truth requirements to avoid #UD
            hw_leaf1 = z3.UGE(max_leaf, z3.BitVecVal(1, 32))
            hw_leaf7 = z3.UGE(max_leaf, z3.BitVecVal(7, 32))
            hw_ssse3 = z3.And(hw_leaf1, bit_set(ecx1, 9))
            hw_sse41 = z3.And(hw_leaf1, bit_set(ecx1, 19))
            hw_fma = z3.And(hw_leaf1, bit_set(ecx1, 12))
            hw_osxsave = z3.And(hw_leaf1, bit_set(ecx1, 27))
            hw_avx = z3.And(hw_leaf1, bit_set(ecx1, 28))
            hw_xcr0_ymm = (xcr0 & z3.BitVecVal(0x6, 64)) == z3.BitVecVal(0x6, 64)
            hw_xcr0_zmm = (xcr0 & z3.BitVecVal(0xE6, 64)) == z3.BitVecVal(0xE6, 64)
            hw_avx2 = z3.And(hw_leaf7, bit_set(leaf7_ebx, 5))
            hw_leaf7_1 = z3.And(hw_leaf7, z3.UGE(leaf7_eax, z3.BitVecVal(1, 32)))
            hw_avx_vnni = z3.And(hw_leaf7_1, bit_set(leaf7_1_eax, 4))
            hw_avx512f = z3.And(hw_leaf7, bit_set(leaf7_ebx, 16))
            hw_avx512vl = z3.And(hw_leaf7, bit_set(leaf7_ebx, 31))
            hw_avx512_vnni = z3.And(hw_leaf7, bit_set(leaf7_ecx, 11))

            req_sse41 = z3.And(hw_ssse3, hw_sse41)
            req_avx2 = z3.And(req_sse41, hw_fma, hw_osxsave, hw_avx, hw_xcr0_ymm, hw_avx2)
            req_avx_vnni = z3.And(have_avx_vnni, req_avx2, hw_avx_vnni)
            req_avx512_vnni = z3.And(
                have_avx512_vnni, req_avx2, hw_xcr0_zmm, hw_avx512f, hw_avx512vl, hw_avx512_vnni
            )

            # Exact model of rnn_detect_x86_mask() in src/rtcd_x86.c
            c_leaf1 = z3.UGE(max_leaf, z3.BitVecVal(1, 32))
            c_sse41 = z3.And(c_leaf1, bit_set(ecx1, 9), bit_set(ecx1, 19))
            c_osxsave_guard = z3.BoolVal(True) if mutant_drop_osxsave else bit_set(ecx1, 27)
            xgetbv_called = z3.And(
                c_sse41,
                bit_set(ecx1, 12),
                c_osxsave_guard,
                bit_set(ecx1, 28),
                z3.UGE(max_leaf, z3.BitVecVal(7, 32)),
            )
            c_avx2 = z3.And(
                xgetbv_called,
                (xcr0 & z3.BitVecVal(0x6, 64)) == z3.BitVecVal(0x6, 64),
                bit_set(leaf7_ebx, 5),
            )
            c_subleaf1 = z3.BoolVal(True) if mutant_drop_leaf7_subleaf else z3.UGE(leaf7_eax, z3.BitVecVal(1, 32))
            c_avx_vnni = z3.And(c_avx2, have_avx_vnni, c_subleaf1, bit_set(leaf7_1_eax, 4))

            c_xcr0_zmm = (
                z3.BoolVal(True)
                if mutant_drop_xcr0_zmm
                else ((xcr0 & z3.BitVecVal(0xE6, 64)) == z3.BitVecVal(0xE6, 64))
            )
            c_avx512vl = z3.BoolVal(True) if mutant_drop_avx512vl else bit_set(leaf7_ebx, 31)
            c_avx512_vnni = z3.And(
                c_avx2,
                have_avx512_vnni,
                c_xcr0_zmm,
                bit_set(leaf7_ebx, 16),
                c_avx512vl,
                bit_set(leaf7_ecx, 11),
            )

            mask = z3.BitVecVal(1, 32)
            mask = z3.If(c_sse41, mask | z3.BitVecVal(1 << 1, 32), mask)
            mask = z3.If(c_avx2, mask | z3.BitVecVal(1 << 2, 32), mask)
            mask = z3.If(c_avx_vnni, mask | z3.BitVecVal(1 << 3, 32), mask)
            mask = z3.If(c_avx512_vnni, mask | z3.BitVecVal(1 << 4, 32), mask)

            # Exact model of rnn_best_arch_from_mask()
            best_arch = z3.If(
                bit_set(mask, 4), z3.BitVecVal(4, 32),
                z3.If(
                    bit_set(mask, 3), z3.BitVecVal(3, 32),
                    z3.If(
                        bit_set(mask, 2), z3.BitVecVal(2, 32),
                        z3.If(bit_set(mask, 1), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)),
                    ),
                ),
            )

            # Exact model of rnnoise_test_set_arch_override() + rnn_select_arch()
            override_valid = z3.And(
                override_arch >= z3.BitVecVal(0, 32),
                override_arch <= z3.BitVecVal(4, 32),
                (mask & (z3.BitVecVal(1, 32) << override_arch)) != z3.BitVecVal(0, 32),
            )
            selected_arch = z3.If(override_valid, override_arch, best_arch)

            def arch_is_safe(arch: z3.BitVecRef) -> z3.BoolRef:
                idx = arch & z3.BitVecVal(7, 32)
                return z3.And(
                    idx == arch,
                    z3.Implies(idx == z3.BitVecVal(1, 32), req_sse41),
                    z3.Implies(idx == z3.BitVecVal(2, 32), req_avx2),
                    z3.Implies(idx == z3.BitVecVal(3, 32), req_avx_vnni),
                    z3.Implies(idx == z3.BitVecVal(4, 32), req_avx512_vnni),
                )

            all_safe = z3.And(
                z3.Implies(xgetbv_called, hw_osxsave),
                z3.Implies(bit_set(mask, 1), req_sse41),
                z3.Implies(bit_set(mask, 2), req_avx2),
                z3.Implies(bit_set(mask, 3), req_avx_vnni),
                z3.Implies(bit_set(mask, 4), req_avx512_vnni),
                arch_is_safe(best_arch),
                arch_is_safe(selected_arch),
            )
            s.add(z3.Not(all_safe))
            return s

        require_unsat(
            build_rtcd_solver("ok"),
            "x86_64 RTCD #UD-freedom: xgetbv OSXSAVE guard + CPUID/XCR0 dispatch for arch 0..4",
        )
        require_sat_mutant(
            build_rtcd_solver("mut_xcr0_zmm", mutant_drop_xcr0_zmm=True),
            "RTCD omitting XCR0[7:5] (0xE6) check for AVX-512-VNNI",
        )
        require_sat_mutant(
            build_rtcd_solver("mut_osxsave", mutant_drop_osxsave=True),
            "RTCD omitting OSXSAVE (CPUID(1).ECX[27]) guard before xgetbv",
        )
        require_sat_mutant(
            build_rtcd_solver("mut_avx512vl", mutant_drop_avx512vl=True),
            "RTCD omitting AVX-512VL (CPUID(7,0).EBX[31]) check for AVX-512-VNNI",
        )
        require_sat_mutant(
            build_rtcd_solver("mut_leaf7_subleaf", mutant_drop_leaf7_subleaf=True),
            "RTCD omitting CPUID(7,0).EAX >= 1 subleaf guard before AVX-VNNI probe",
        )

    print(f"RNNoise Z3 SIMD, RTCD & parser formal verification (Z3 {z3.get_version_string()}):")
    verify_sse2_dpbusds()
    verify_avx2_vs_vnni_dpbusds()
    verify_avx2_vector_ps_to_epi8_pack()
    verify_avx512_vpmovusdb_and_4acc()
    verify_neon_vdotprod()
    verify_weight_parser_invariants()
    verify_rtcd_ud_freedom()


def main() -> int:
    parser = argparse.ArgumentParser(description="Z3 SMT verification for RNNoise SIMD, RTCD, and parser")
    parser.add_argument("--archive", help="Optional path to librnnoise.a for ASM K-hash cache keying")
    parser.add_argument("--objdump", default="objdump", help="Path to objdump executable")
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), default="x86_64")
    parser.add_argument("--khash", default="", help="Optional precomputed archive K-hash")
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("RNNOISE_PROOF_CACHE", ""),
        help="Optional directory for incremental K-hash proof cache (env: RNNOISE_PROOF_CACHE)",
    )
    args = parser.parse_args()

    script_sha = file_sha256(pathlib.Path(__file__).resolve())
    khash = ""
    cache_key = ""
    if args.cache_dir:
        try:
            khash = resolve_khash(args)
        except RuntimeError as exc:
            sys.stderr.write(f"[FAIL] {exc}\n")
            return 1
        cache_key = hashlib.sha256(
            f"verify_simd_z3:v2:{script_sha}:{khash}".encode("ascii")
        ).hexdigest()
        cached = load_cache_entry(args.cache_dir, "verify_simd_z3", cache_key)
        if cached is not None:
            print(f"[CACHE HIT] verify_simd_z3 (K-hash={khash[:16]}, script={script_sha[:12]})")
            print("[PASS] verify_simd_z3: all 11 formal proofs Q.E.D. and all 12 mutants refuted (cached).")
            return 0

    run_z3_proofs()

    if args.cache_dir:
        save_cache_entry(args.cache_dir, "verify_simd_z3", cache_key, {
            "khash": khash,
            "script_sha256": script_sha,
            "proofs": 11,
            "mutants": 12,
        })
        print(f"[CACHE MISS] verify_simd_z3 (K-hash={khash[:16]}, script={script_sha[:12]}) -> cached")

    print("[PASS] verify_simd_z3: all 11 formal proofs Q.E.D. and all 12 mutants refuted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
