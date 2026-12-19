#!/usr/bin/env python3
"""Layer 3: Binary ISA purity checker for RNNoise static archive.

Works with both GNU objdump and LLVM objdump (llvm-objdump).
Uses raw instruction bytes (not just text heuristics) to reliably distinguish
legacy, VEX (0xC4/0xC5), and EVEX (0x62) encodings on x86_64.

On x86_64, verifies:
  1. Baseline / RTCD objects contain ZERO SSE3, SSSE3, SSE4.1, SSE4.2, AES/PCLMUL,
     BMI/POPCNT, AVX/AVX2, FMA, VNNI, or AVX-512/EVEX instructions.
  2. nnet_sse4_1.c.o contains both SSSE3 and SSE4.1 instructions (> 0) and ZERO
     SSE4.2, BMI, AVX/AVX2, FMA, VNNI, or AVX-512/EVEX instructions.
  3. nnet_avx2.c.o contains AVX/AVX2 and FMA instructions (> 0) and ZERO
     SSE4.2, BMI, VNNI, or AVX-512/EVEX instructions.
  4. nnet_avx_vnni.c.o (when built) contains VEX-encoded VNNI (> 0), AVX/AVX2,
     and FMA (> 0), and ZERO EVEX/AVX-512, SSE4.2, or BMI instructions.
  5. nnet_avx512_vnni.c.o (when built) contains EVEX-encoded VNNI (> 0),
     AVX/AVX2, and FMA (> 0), and ZERO VEX-encoded VNNI instructions.

On aarch64, verifies that nnet_default.c.o emits NEON vector instructions.
"""

import argparse
import re
import subprocess
import sys
from collections import defaultdict

# Matches both GNU ("obj.o: file format ...") and LLVM ("lib.a(obj.o): file format ...")
OBJECT_HEADER_RE = re.compile(r"^(?:[^\s:(]+\()?([^\s:()]+\.o)\)?:\s+file format")

# Matches x86_64 disassembly lines with raw hex bytes:
#   "  12a:  62 f2 75 28 51 01   vpdpbusds (%rcx),%ymm1,%ymm0"
#   "  12a:  c4 e2 75 51 01      {vex} vpdpbusds (%rcx),%ymm1,%ymm0"
#   "  12a:  ff ff               (bad)" / "<unknown>"
RAW_INSN_LINE_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+((?:[0-9a-fA-F]{2}\s+)+)\s*"
    r"(?:(\{(?:vex|vex2|vex3|evex|rex|rex2)\})\s+)?"
    r"(\(bad\)|<unknown>|[a-zA-Z][a-zA-Z0-9_.]*)(?:\s+(.*))?$"
)

# Matches AArch64 disassembly lines with 32-bit hex instruction words (GNU & LLVM):
#   "  12a:  4e22cc20   fmla v0.4s, v1.4s, v2.4s"
AARCH64_INSN_LINE_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+([0-9a-fA-F]{8})\s+"
    r"(\(bad\)|<unknown>|[a-zA-Z][a-zA-Z0-9_.]*)(?:\s+(.*))?$"
)

YMM_RE = re.compile(r"\bymm\d+\b")
ZMM_RE = re.compile(r"\bzmm\d+\b")
EVEX_OP_RE = re.compile(r"(?:\{k[1-7]\}|\{z\}|\{1to\d+\}|\{r[nduz]-sae\}|\{sae\}|%k[0-7]\b|\bk[0-7]\b)")

VNNI_MNEMONICS = {
    "vpdpbusd", "vpdpbusds", "vpdpwssd", "vpdpwssds",
    "vpdpbssd", "vpdpbssds", "vpdpbsud", "vpdpbsuds",
    "vpdpbuud", "vpdpbuuds",
}

AVX512_ONLY_PREFIXES = (
    "kmov", "kand", "kor", "kxor", "kxnor", "knot", "kshift", "kortest",
    "ktest", "kadd", "kunpck", "vpternlog", "vpermt2", "vpermi2", "vcompress",
    "vexpand", "vscatter", "vpmovm2", "vpmovb2m", "vpmovw2m", "vpmovd2m",
    "vpmovq2m", "vrcp14", "vrsqrt14", "vscalef", "vrndscale", "valign",
    "vdbpsadbw", "vmovdqu8", "vmovdqu16", "vmovdqu32", "vmovdqu64",
    "vmovdqa32", "vmovdqa64",
)

SSE3_MNEMONICS = {
    "addsubpd", "addsubps",
    "haddpd", "haddps", "hsubpd", "hsubps",
    "lddqu", "movddup", "movshdup", "movsldup",
    "fisttp", "fisttpl", "fisttpq",
}

SSSE3_MNEMONICS = {
    "pabsb", "pabsd", "pabsw",
    "palignr",
    "phaddd", "phaddsw", "phaddw",
    "phsubd", "phsubsw", "phsubw",
    "pmaddubsw", "pmulhrsw",
    "pshufb",
    "psignb", "psignd", "psignw",
}

SSE41_MNEMONICS = {
    "blendpd", "blendps", "blendvpd", "blendvps",
    "dppd", "dpps",
    "extractps", "insertps",
    "movntdqa", "mpsadbw",
    "packusdw", "pblendvb", "pblendw", "pcmpeqq",
    "pextrb", "pextrd", "pextrq", "phminposuw",
    "pinsrb", "pinsrd", "pinsrq",
    "pmaxsb", "pmaxsd", "pmaxud", "pmaxuw",
    "pminsb", "pminsd", "pminud", "pminuw",
    "pmovsxbd", "pmovsxbq", "pmovsxbw", "pmovsxdq", "pmovsxwd", "pmovsxwq",
    "pmovzxbd", "pmovzxbq", "pmovzxbw", "pmovzxdq", "pmovzxwd", "pmovzxwq",
    "pmuldq", "pmulld", "ptest",
    "roundpd", "roundps", "roundsd", "roundss",
}

SSE42_MNEMONICS = {
    "crc32", "crc32b", "crc32w", "crc32l", "crc32q",
    "pcmpestri", "pcmpestrm", "pcmpistri", "pcmpistrm", "pcmpgtq",
    "popcnt", "popcntw", "popcntl", "popcntq",
}

AES_PCLMUL_MNEMONICS = {
    "aesenc", "aesenclast", "aesdec", "aesdeclast", "aesimc", "aeskeygenassist",
    "pclmulqdq",
}

BMI_MNEMONICS = {
    "andn", "andnl", "andnq",
    "bextr", "bextrl", "bextrq",
    "blsi", "blsil", "blsiq",
    "blsmsk", "blsmskl", "blsmskq",
    "blsr", "blsrl", "blsrq",
    "tzcnt", "tzcntw", "tzcntl", "tzcntq",
    "lzcnt", "lzcntw", "lzcntl", "lzcntq",
    "bzhi", "bzhil", "bzhiq",
    "mulx", "mulxl", "mulxq",
    "pdep", "pdepl", "pdepq",
    "pext", "pextl", "pextq",
    "rorx", "rorxl", "rorxq",
    "sarx", "sarxl", "sarxq",
    "shlx", "shlxl", "shlxq",
    "shrx", "shrxl", "shrxq",
}

LEGACY_PREFIX_BYTES = {
    0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67, 0xF0, 0xF2, 0xF3,
}

AARCH64_NEON_OP_RE = re.compile(r"\bv\d+\.(?:16b|8b|8h|4h|4s|2s|2d)\b")


def decode_encoding_prefix(raw_bytes):
    """Return ('evex'|'vex'|'legacy') from raw x86_64 instruction bytes."""
    i = 0
    n = len(raw_bytes)
    while i < n and raw_bytes[i] in LEGACY_PREFIX_BYTES:
        i += 1
    if i >= n:
        return "legacy"
    b = raw_bytes[i]
    if b == 0x62:
        return "evex"
    if b in (0xC4, 0xC5):
        return "vex"
    return "legacy"


def is_compat_bsf_tzcnt(raw_bytes):
    """F3 [REX] 0F BC executes as BSF on pre-BMI1 CPUs (valid on baseline x86-64)."""
    if len(raw_bytes) >= 3 and raw_bytes[0] == 0xF3:
        if raw_bytes[1] == 0x0F and raw_bytes[2] == 0xBC:
            return True
        if len(raw_bytes) >= 4 and (0x40 <= raw_bytes[1] <= 0x4F) and raw_bytes[2] == 0x0F and raw_bytes[3] == 0xBC:
            return True
    return False


def classify_x86(raw_bytes, mnemonic: str, operands: str, prefix: str = ""):
    mn = mnemonic.lower()
    ops = operands.lower()
    pfx = prefix.lower()
    enc = decode_encoding_prefix(raw_bytes)

    is_bad = mn in ("(bad)", "<unknown>")
    is_evex = (
        enc == "evex"
        or pfx == "{evex}"
        or bool(ZMM_RE.search(ops))
        or bool(EVEX_OP_RE.search(ops))
        or mn.startswith(AVX512_ONLY_PREFIXES)
    )
    is_vex = (enc == "vex")
    is_vnni = (mn in VNNI_MNEMONICS)
    is_vnni_vex = is_vnni and is_vex and not is_evex
    is_vnni_evex = is_vnni and is_evex
    is_fma = mn.startswith(("vfmadd", "vfnmadd", "vfmsub", "vfnmsub"))
    # BMI instructions (andn/bextr/shlx/etc.) also use VEX encoding; exclude them from AVX SIMD count.
    is_bmi = (mn in BMI_MNEMONICS) and not is_compat_bsf_tzcnt(raw_bytes)
    is_avx = (not is_bmi) and (is_vex or is_evex or bool(YMM_RE.search(ops)))
    is_sse3 = (not is_avx) and (mn in SSE3_MNEMONICS)
    is_ssse3 = (not is_avx) and (mn in SSSE3_MNEMONICS)
    is_sse41 = (not is_avx) and (mn in SSE41_MNEMONICS)
    is_sse42 = (not is_avx) and (mn in SSE42_MNEMONICS)
    is_aes = (not is_avx) and (mn in AES_PCLMUL_MNEMONICS)

    return {
        "bad": is_bad,
        "sse3": is_sse3,
        "ssse3": is_ssse3,
        "sse41": is_sse41,
        "sse42": is_sse42,
        "aes": is_aes,
        "bmi": is_bmi,
        "avx": is_avx,
        "fma": is_fma,
        "vnni_vex": is_vnni_vex,
        "vnni_evex": is_vnni_evex,
        "avx512": is_evex,
    }


def check_aarch64(objdump: str, archive: str) -> int:
    proc = subprocess.run(
        [objdump, "-d", archive],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"[FAIL] objdump exited with {proc.returncode}: {proc.stderr}\n")
        return 1

    counts = defaultdict(lambda: {"total": 0, "neon": 0, "bad": 0})
    current_obj = None

    for line in proc.stdout.splitlines():
        m_obj = OBJECT_HEADER_RE.match(line)
        if m_obj:
            current_obj = m_obj.group(1)
            _ = counts[current_obj]
            continue
        if current_obj is None:
            continue
        m_insn = AARCH64_INSN_LINE_RE.match(line)
        if not m_insn:
            continue
        counts[current_obj]["total"] += 1
        if m_insn.group(2).lower() in ("(bad)", "<unknown>"):
            counts[current_obj]["bad"] += 1
        if AARCH64_NEON_OP_RE.search((m_insn.group(3) or "").lower()):
            counts[current_obj]["neon"] += 1

    if not counts:
        sys.stderr.write(f"[FAIL] No object files found in {archive}\n")
        return 1

    print(f"{'Object':<28} {'Total':>8} {'NEON':>8}  Status")
    print("-" * 56)
    saw_nnet_default = False
    errors = []
    for obj in sorted(counts.keys()):
        c = counts[obj]
        status = "OK"
        if "nnet_default" in obj:
            saw_nnet_default = True
            if c["neon"] == 0:
                status = "FAIL (missing NEON)"
                errors.append(f"{obj}: expected NEON vector instructions, got 0")
        print(f"{obj:<28} {c['total']:>8} {c['neon']:>8}  {status}")

    if not saw_nnet_default:
        errors.append("Missing nnet_default object file in archive")

    if errors:
        sys.stderr.write("\n[FAIL] AArch64 NEON check failed:\n")
        for err in errors:
            sys.stderr.write(f"  - {err}\n")
        return 1

    print("\n[PASS] check_isa: AArch64 NEON vectorization verified.")
    return 0


def check_x86_64(objdump: str, archive: str, expect_avx_vnni: bool, expect_avx512_vnni: bool) -> int:
    proc = subprocess.run(
        [objdump, "-d", archive],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"[FAIL] objdump exited with {proc.returncode}: {proc.stderr}\n")
        return 1

    cats = ("bad", "sse3", "ssse3", "sse41", "sse42", "aes", "bmi", "avx", "fma", "vnni_vex", "vnni_evex", "avx512")
    counts = defaultdict(lambda: {k: 0 for k in ("total",) + cats})
    samples = defaultdict(lambda: {k: [] for k in cats})
    current_obj = None

    for line in proc.stdout.splitlines():
        m_obj = OBJECT_HEADER_RE.match(line)
        if m_obj:
            current_obj = m_obj.group(1)
            _ = counts[current_obj]
            continue

        if current_obj is None:
            continue

        m_insn = RAW_INSN_LINE_RE.match(line)
        if not m_insn:
            continue

        raw_hex = m_insn.group(1).strip().split()
        raw_bytes = [int(b, 16) for b in raw_hex]
        prefix = m_insn.group(2) or ""
        mnemonic = m_insn.group(3)
        operands = (m_insn.group(4) or "").strip()
        counts[current_obj]["total"] += 1

        cls = classify_x86(raw_bytes, mnemonic, operands, prefix)
        for k in cats:
            if cls[k]:
                counts[current_obj][k] += 1
                if len(samples[current_obj][k]) < 5:
                    samples[current_obj][k].append(f"{prefix} {mnemonic} {operands}".strip())

    if not counts:
        sys.stderr.write(f"[FAIL] No object files found in {archive}\n")
        return 1

    header = (
        f"{'Object':<25} {'Total':>6} {'SSSE3':>5} {'SSE41':>5} {'SSE42':>5} "
        f"{'BMI':>4} {'AVX2':>5} {'FMA':>4} {'VEXV':>4} {'EVXV':>4} {'EVEX':>5}  Status"
    )
    print(header)
    print("-" * len(header))

    errors = []
    seen = {
        "sse4_1": False,
        "avx2": False,
        "avx_vnni": False,
        "avx512_vnni": False,
        "denoise": False,
        "nnet_default": False,
        "rtcd_x86": False,
    }

    for obj in sorted(counts.keys()):
        c = counts[obj]
        s = samples[obj]
        status = "OK"

        if "denoise" in obj and c["total"] > 0:
            seen["denoise"] = True
        if "nnet_default" in obj and c["total"] > 0:
            seen["nnet_default"] = True
        if "rtcd_x86" in obj and c["total"] > 0:
            seen["rtcd_x86"] = True

        if c["bad"] > 0:
            status = "FAIL (bad insn)"
            errors.append(f"{obj}: undecodable (bad) instructions: {s['bad']}")
        elif "nnet_avx512_vnni" in obj:
            seen["avx512_vnni"] = True
            leaks = [f"{k}={s[k]}" for k in ("sse42", "aes", "bmi", "vnni_vex") if c[k] > 0]
            if leaks:
                status = "FAIL (ISA leak)"
                errors.append(f"{obj}: forbidden ISA in AVX-512-VNNI TU: {', '.join(leaks)}")
            elif c["avx"] == 0 or c["fma"] == 0 or c["vnni_evex"] == 0:
                status = "FAIL (missing EVEX VNNI)"
                errors.append(
                    f"{obj}: expected AVX/FMA/EVEX-VNNI, got avx={c['avx']} fma={c['fma']} vnni_evex={c['vnni_evex']}"
                )
        elif "nnet_avx_vnni" in obj:
            seen["avx_vnni"] = True
            leaks = [f"{k}={s[k]}" for k in ("sse42", "aes", "bmi", "vnni_evex", "avx512") if c[k] > 0]
            if leaks:
                status = "FAIL (ISA leak)"
                errors.append(f"{obj}: forbidden ISA in VEX AVX-VNNI TU: {', '.join(leaks)}")
            elif c["avx"] == 0 or c["fma"] == 0 or c["vnni_vex"] == 0:
                status = "FAIL (missing VEX VNNI)"
                errors.append(
                    f"{obj}: expected AVX/FMA/VEX-VNNI, got avx={c['avx']} fma={c['fma']} vnni_vex={c['vnni_vex']}"
                )
        elif "nnet_avx2" in obj:
            seen["avx2"] = True
            leaks = [f"{k}={s[k]}" for k in ("sse42", "aes", "bmi", "vnni_vex", "vnni_evex", "avx512") if c[k] > 0]
            if leaks:
                status = "FAIL (ISA leak)"
                errors.append(f"{obj}: forbidden ISA in AVX2 TU: {', '.join(leaks)}")
            elif c["avx"] == 0 or c["fma"] == 0:
                status = "FAIL (missing AVX2/FMA)"
                errors.append(f"{obj}: expected AVX2 and FMA, got avx={c['avx']} fma={c['fma']}")
        elif "nnet_sse4_1" in obj:
            seen["sse4_1"] = True
            leaks = [f"{k}={s[k]}" for k in ("sse42", "aes", "bmi", "avx", "fma", "vnni_vex", "vnni_evex", "avx512") if c[k] > 0]
            if leaks:
                status = "FAIL (ISA leak)"
                errors.append(f"{obj}: forbidden ISA in SSE4.1 TU: {', '.join(leaks)}")
            elif c["ssse3"] == 0 or c["sse41"] == 0:
                status = "FAIL (missing SSSE3/SSE4.1)"
                errors.append(f"{obj}: expected both SSSE3 and SSE4.1, got ssse3={c['ssse3']} sse41={c['sse41']}")
        else:
            leaks = [f"{k}={s[k]}" for k in cats if k != "bad" and c[k] > 0]
            if leaks:
                status = "FAIL (ISA leak)"
                errors.append(f"{obj}: baseline/RTCD ISA leak: {', '.join(leaks)}")

        print(
            f"{obj:<25} {c['total']:>6} {c['ssse3']:>5} {c['sse41']:>5} {c['sse42']:>5} "
            f"{c['bmi']:>4} {c['avx']:>5} {c['fma']:>4} {c['vnni_vex']:>4} {c['vnni_evex']:>4} {c['avx512']:>5}  {status}"
        )

    for req in ("denoise", "nnet_default", "rtcd_x86", "sse4_1", "avx2"):
        if not seen[req]:
            errors.append(f"Missing required object member matching '{req}' in archive")
    if expect_avx_vnni and not seen["avx_vnni"]:
        errors.append("Missing nnet_avx_vnni object file in archive")
    if expect_avx512_vnni and not seen["avx512_vnni"]:
        errors.append("Missing nnet_avx512_vnni object file in archive")

    if errors:
        sys.stderr.write("\n[FAIL] ISA purity check failed:\n")
        for err in errors:
            sys.stderr.write(f"  - {err}\n")
        return 1

    print("\n[PASS] check_isa: 0 SIMD leaks (raw-byte VEX/EVEX verified across all objects).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify binary ISA purity of librnnoise.a")
    parser.add_argument("--objdump", default="objdump", help="Path to objdump executable")
    parser.add_argument("--archive", required=True, help="Path to librnnoise.a")
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), default="x86_64")
    parser.add_argument("--expect-avx-vnni", action="store_true")
    parser.add_argument("--expect-avx512-vnni", action="store_true")
    args = parser.parse_args()

    if args.arch == "aarch64":
        return check_aarch64(args.objdump, args.archive)
    return check_x86_64(args.objdump, args.archive, args.expect_avx_vnni, args.expect_avx512_vnni)


if __name__ == "__main__":
    sys.exit(main())
