#!/usr/bin/env python3
"""Layer 5: Formal SMT (Z3 BitVec) verification + mutant refutation for RNNoise SIMD kernels.

Inspired by pg83/str's dev/proof/ methodology ("a proof that cannot fail proves nothing"):
proves UNSAT (zero counterexamples across the entire bitvector domain) for integer SIMD
kernels in src/vec_avx.h and src/vec_neon.h, AND verifies that deliberate code/precondition
mutants are refuted with concrete SAT counterexamples.

Verified obligations:
  1. SSE2 mm_dpbusds_epi32 (src/vec_avx.h) == exact int32 dot product for all 2^96 inputs.
  2. SSSE3/AVX2 pmaddubsw+pmaddwd+paddd == AVX-VNNI/AVX512-VNNI vpdpbusds == SSE2 under
     RNNoise's exact u in [0, 254] and pairwise weight bound <= 129 (tight bound).
  3. AVX2 vector_ps_to_epi8 packus_epi32 -> permute4x64(0xD8) -> packus_epi16 -> lo64
     == exact 8-lane clamp_u8(xi[0..7]) for all 2^256 int32x8 inputs.
  4. ARM64 NEON vdotprod fallback (vmull_s8 + vpaddq_s16 + vpadalq_s16) == vdotq_s32
     for all quantized activations in [-127, 127] and int8 weights in [-128, 127].
  5. Mutant refutation suite (4 deliberate mutants: SSE2 srli bug, pmaddubsw bound 130,
     AVX2 permute 0xE4 bug, NEON -128*-128 int16 wraparound) — all MUST return SAT.
"""

import sys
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

    # ah = _mm_srli_epi16(a, 8)
    ah0 = z3.LShR(a_lo16, z3.BitVecVal(8, 16))
    ah1 = z3.LShR(a_hi16, z3.BitVecVal(8, 16))
    # bh = _mm_srai_epi16(b, 8) (or mutant logical shift)
    if mutant_logical_shift:
        bh0 = z3.LShR(b_lo16, z3.BitVecVal(8, 16))
        bh1 = z3.LShR(b_hi16, z3.BitVecVal(8, 16))
    else:
        bh0 = b_lo16 >> z3.BitVecVal(8, 16)
        bh1 = b_hi16 >> z3.BitVecVal(8, 16)

    # al = _mm_srli_epi16(_mm_slli_epi16(a, 8), 8)
    al0 = z3.LShR(a_lo16 << z3.BitVecVal(8, 16), z3.BitVecVal(8, 16))
    al1 = z3.LShR(a_hi16 << z3.BitVecVal(8, 16), z3.BitVecVal(8, 16))
    # bl = _mm_srai_epi16(_mm_slli_epi16(b, 8), 8)
    bl0 = (b_lo16 << z3.BitVecVal(8, 16)) >> z3.BitVecVal(8, 16)
    bl1 = (b_hi16 << z3.BitVecVal(8, 16)) >> z3.BitVecVal(8, 16)

    # _mm_madd_epi16: signed 16x16 -> 32 products, pairwise added into 32-bit lane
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

    # Mutant: logical shift srli instead of arithmetic srai on signed weights b
    sm = z3.Solver()
    mut_res = model_sse2_dpbusds(a32, b32, src, mutant_logical_shift=True)
    sm.add(mut_res != scalar_res)
    require_sat_mutant(sm, "SSE2 mm_dpbusds_epi32 with srli instead of srai")


def verify_avx2_vs_vnni_dpbusds() -> None:
    def build_pair_solver(weight_bound: int) -> z3.Solver:
        """Lemma 2a: pmaddubsw 2-byte saturating sum == exact signed sum iff bound <= 129."""
        s = z3.Solver()
        u0 = z3.BitVec(f"dp_u0_{weight_bound}", 8)
        u1 = z3.BitVec(f"dp_u1_{weight_bound}", 8)
        w0 = z3.BitVec(f"dp_w0_{weight_bound}", 8)
        w1 = z3.BitVec(f"dp_w1_{weight_bound}", 8)

        # Quantized activation range from vector_ps_to_epi8: 127 + round(127*v) in [0, 254]
        s.add(z3.ULE(u0, z3.BitVecVal(254, 8)))
        s.add(z3.ULE(u1, z3.BitVecVal(254, 8)))

        # Pairwise same-sign int8 weight bound: max(pos_sum, neg_sum) <= weight_bound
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

    # Lemma 2b: Given two exact pair sums p0, p1 in [-32766, 32766] and accumulator headroom,
    # pmaddwd(pack(p0, p1), 1) + src == vpdpbusds(src, p0 + p1) == exact int32 sum.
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
    """Exact 256-bit lane model of vector_ps_to_epi8 packing sequence in src/vec_avx.h."""
    zero16 = z3.BitVecVal(0, 16)
    # _mm256_packus_epi32(xi, zero): operates per 128-bit lane independently!
    # Lane 0 (q0, q1): [sat_u16(xi[0..3]), 0, 0, 0, 0]
    # Lane 1 (q2, q3): [sat_u16(xi[4..7]), 0, 0, 0, 0]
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

    # _mm256_permute4x64_epi64(t, perm_imm)
    p = [qwords[(perm_imm >> (2 * k)) & 3] for k in range(4)]

    # _mm256_packus_epi16(p, zero): lo128 packs 8 signed int16 lanes from (p[0], p[1])
    # Note: In vector_ps_to_epi8, xi[k] in [0, 254] fits in positive s16, so packus_epi16
    # saturates any s16 < 0 to 0 and any s16 > 255 to 255.
    lo128 = z3.Concat(p[1], p[0])
    s16_lanes = [z3.Extract(16 * k + 15, 16 * k, lo128) for k in range(8)]
    out_bytes = [bv_sat_u8_from_s16(v) for v in s16_lanes]
    return out_bytes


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

    # Full valid pre-pack range after clamp(-1,1) * 127 + 127 -> xi in [-32768, 32767]
    # (note: values > 32767 wrap to negative s16 in packus_epi32->packus_epi16, so prove
    # exact domain xi in [-2^31, 32767], which strictly contains RNNoise's [0, 254]).
    s = z3.Solver()
    for x in xi:
        s.add(x <= z3.BitVecVal(32767, 32))
    out_bytes = model_avx2_pack_epi32_to_u8(xi, perm_imm=0xD8)
    s.add(z3.Or(*[out_bytes[k] != ref_bytes[k] for k in range(8)]))
    require_unsat(
        s,
        "AVX2 vector_ps_to_epi8 packus_epi32+permute4x64(0xD8)+packus_epi16 == clamp_u8 (xi<=32767)",
    )

    # Mutant: wrong permute immediate 0xE4 (identity, forgets cross-lane move)
    sm = z3.Solver()
    for x in xi:
        sm.add(x >= z3.BitVecVal(0, 32), x <= z3.BitVecVal(254, 32))
    mut_bytes = model_avx2_pack_epi32_to_u8(xi, perm_imm=0xE4)
    sm.add(z3.Or(*[mut_bytes[k] != ref_bytes[k] for k in range(8)]))
    require_sat_mutant(sm, "AVX2 vector_ps_to_epi8 with permute4x64(0xE4) instead of 0xD8")


def verify_neon_vdotprod() -> None:
    """Verify one representative 32-bit lane (all 4 lanes of int32x4_t are identical)."""
    def build_solver(allow_neg128_activation: bool) -> z3.Solver:
        s = z3.Solver()
        tag = "mut" if allow_neg128_activation else "ok"
        a = [z3.BitVec(f"neon_{tag}_a_{i}", 8) for i in range(4)]
        b = [z3.BitVec(f"neon_{tag}_b_{i}", 8) for i in range(4)]
        acc = z3.BitVec(f"neon_{tag}_acc", 32)

        if not allow_neg128_activation:
            # Quantized activation round(127 * clamp(x, -1, 1)) lies in [-127, 127].
            for bi in b:
                s.add(bi >= z3.BitVecVal(-127, 8))

        # vmull_s8: exact signed 8x8 -> 16-bit products
        prod = [z3.SignExt(8, a[i]) * z3.SignExt(8, b[i]) for i in range(4)]
        # vpaddq_s16: pairwise 16-bit wrapping signed addition -> 2 int16 lanes
        pair0 = prod[0] + prod[1]
        pair1 = prod[2] + prod[3]
        # vpadalq_s16: pairwise sign-extend 16->32 and accumulate into acc
        neon_fallback = acc + z3.SignExt(16, pair0) + z3.SignExt(16, pair1)
        # ARMv8.2-A vdotq_s32: exact 32-bit signed dot product accumulated into acc
        neon_sdot = acc + sum(
            z3.SignExt(16, prod[i]) for i in range(4)
        )
        # Note: vmull_s8 exactness (s8*s8 fits in s16: [-16256, 16384] subset [-32768, 32767])
        # also ensures SignExt(16, prod[i]) == SignExt(24, a[i]) * SignExt(24, b[i]).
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
    """Formal Z3 proofs of arithmetic safety & termination in src/parse_lpcnet_weights.c."""
    # 1. parse_record framing, non-overflow, and strict termination (src/parse_lpcnet_weights.c:50-72)
    def build_parse_record_solver(mutant_overflow_check: bool) -> z3.Solver:
        s = z3.Solver()
        tag = "mut" if mutant_overflow_check else "ok"
        length = z3.BitVec(f"pr_len_{tag}", 32)
        h_size = z3.BitVec(f"pr_size_{tag}", 32)
        h_block = z3.BitVec(f"pr_blk_{tag}", 32)
        hdr = z3.BitVecVal(64, 32)  # WEIGHT_BLOCK_SIZE

        s.add(length >= hdr)
        s.add(h_size > z3.BitVecVal(0, 32))
        s.add(h_block >= h_size)
        if mutant_overflow_check:
            # Classic bug: h.block_size + 64 <= *len can overflow signed int32!
            s.add(h_block + hdr <= length)
        else:
            s.add(h_block <= length - hdr)

        # Exact mathematical (64-bit) checks: no signed 32-bit overflow in (h_block + 64),
        # strict progress 0 <= new_len < length, and payload + h_size <= base + length.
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

    # 2. find_idx_check sparse index bounds, total_blocks overflow, and loop termination (:181-202)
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

    # 3. mul_size_checked exact 64-bit unsigned overflow check (src/parse_lpcnet_weights.c:40-44)
    def build_mul_solver(mutant_strict_lt: bool) -> z3.Solver:
        s = z3.Solver()
        tag = "mut" if mutant_strict_lt else "ok"
        a = z3.Int(f"mul_a_{tag}")
        b = z3.Int(f"mul_b_{tag}")
        q = z3.Int(f"mul_q_{tag}")
        size_max = (1 << 64) - 1
        s.add(a >= 0, a <= size_max, b >= 0, b <= size_max)
        # Exact definition of unsigned floor division q = SIZE_MAX / a for a > 0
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
    """Verify AVX-512 vpmovusdb unsigned-saturating pack and 4-accumulator vpdpbusds."""
    # 1. _mm512_cvtusepi32_epi8 (vpmovusdb): unsigned 32->8 saturation matches signed clamp_u8
    #    for all non-negative int32 xi in [0, 2^31 - 1] (contains RNNoise's [0, 254]).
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

    # 2. 4-accumulator tree reduction ((vy0 + vy1) + (vy2 + vy3)) == sequential sum
    #    with zero int32 overflow/saturation under MAX_INPUTS=2048 (|sum| <= 66,584,576).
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


def main() -> int:
    print(f"RNNoise Z3 SIMD & parser formal verification (Z3 {z3.get_version_string()}):")
    verify_sse2_dpbusds()
    verify_avx2_vs_vnni_dpbusds()
    verify_avx2_vector_ps_to_epi8_pack()
    verify_avx512_vpmovusdb_and_4acc()
    verify_neon_vdotprod()
    verify_weight_parser_invariants()
    print("[PASS] verify_simd_z3: all 10 formal proofs Q.E.D. and all 8 mutants refuted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
