#!/usr/bin/env python3
"""Layer 3: Binary ISA purity checker for RNNoise static archive.

On x86_64, disassembles every object member inside librnnoise.a via objdump
and verifies:
  1. Baseline / RTCD objects contain ZERO SSSE3, SSE4.1, SSE4.2, BMI/POPCNT,
     AVX/AVX2, FMA, VNNI, or AVX-512 instructions.
  2. nnet_sse4_1.c.o contains SSE4.1/SSSE3 instructions (> 0) and ZERO
     SSE4.2, BMI, AVX/AVX2, FMA, VNNI, or AVX-512 instructions.
  3. nnet_avx2.c.o contains AVX/AVX2 and FMA instructions (> 0) and ZERO
     VNNI or AVX-512 instructions.
  4. nnet_avx_vnni.c.o (when built) contains AVX/AVX2, FMA, and VNNI (> 0)
     and ZERO AVX-512/EVEX instructions.
  5. nnet_avx512_vnni.c.o (when built) contains AVX/AVX2, FMA, and VNNI (> 0).

On aarch64, verifies that nnet_default.c.o emits NEON vector instructions.
"""

import argparse
import re
import subprocess
import sys
from collections import defaultdict

OBJECT_HEADER_RE = re.compile(r"^([^\s:]+\.o):\s+file format")
INSN_LINE_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+(?:(\{(?:vex|vex2|vex3|evex|rex|rex2)\})\s+)?([a-zA-Z][a-zA-Z0-9_.]*)\b(.*)$"
)

# x86_64 register and operand patterns
YMM_RE = re.compile(r"\bymm\d+\b")
ZMM_RE = re.compile(r"\bzmm\d+\b")
EVEX_OP_RE = re.compile(r"(?:\{k[1-7]\}|\{z\}|\{1to\d+\}|\{r[nduz]-sae\}|\{sae\}|%k[0-7]\b|\bk[0-7]\b)")

VEX_SIMD_MNEMONIC_RE = re.compile(
    r"^(v(?:fmadd|fnmadd|fmsub|fnmsub|add|sub|mul|div|max|min|sqrt|rcp|rsqrt|"
    r"mov|padd|psub|pmul|pmadd|pavg|pmax|pmin|pand|por|pxor|psll|psrl|psra|"
    r"punpck|pshuf|palign|pblend|pextr|pinsr|pmov|pbroadcast|perm|insert|"
    r"extract|gather|broadcast|cvt|comi|ucomi|cmp|xor|and|or|shuf|unpck|"
    r"blend|dp|round|test|zeroupper|zeroall|maskmov|lddqu|hadd|hsub|addsub|"
    r"phadd|phsub|psign|pabs|pack|pcmp|ptest|psad|mpsad|phminpos|aes|pclmul|"
    r"pdpbusd|pdpwssd|ternlog|compress|expand|scatter|scalef|rndscale|align|"
    r"dbpsadbw))"
)

VNNI_MNEMONICS = {
    "vpdpbusd", "vpdpbusds", "vpdpwssd", "vpdpwssds",
}

AVX512_ONLY_PREFIXES = (
    "kmov", "kand", "kor", "kxor", "kxnor", "knot", "kshift", "kortest",
    "ktest", "kadd", "kunpck", "vternlog", "vpermt2", "vpermi2", "vcompress",
    "vexpand", "vscatter", "vpmovm2", "vpmovb2m", "vpmovw2m", "vpmovd2m",
    "vpmovq2m", "vrcp14", "vrsqrt14", "vscalef", "vrndscale", "valign",
    "vdbpsadbw",
)

# SSSE3-only non-VEX mnemonics (absent from SSE2/SSE3).
SSSE3_MNEMONICS = {
    "pabsb", "pabsd", "pabsw",
    "palignr",
    "phaddd", "phaddsw", "phaddw",
    "phsubd", "phsubsw", "phsubw",
    "pmaddubsw", "pmulhrsw",
    "pshufb",
    "psignb", "psignd", "psignw",
}

# SSE4.1-only non-VEX mnemonics (absent from SSE2/SSE3/SSSE3).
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

# SSE4.2 / POPCNT non-VEX mnemonics.
SSE42_MNEMONICS = {
    "crc32", "crc32b", "crc32w", "crc32l", "crc32q",
    "pcmpestri", "pcmpestrm", "pcmpistri", "pcmpistrm", "pcmpgtq",
    "popcnt", "popcntw", "popcntl", "popcntq",
}

# BMI1 / BMI2 / LZCNT mnemonics (not in baseline x86_64 SSE2).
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

# AArch64 NEON vector register pattern.
AARCH64_NEON_OP_RE = re.compile(r"\bv\d+\.(?:16b|8b|8h|4h|4s|2s|2d)\b")


def classify_x86(mnemonic: str, operands: str, prefix: str = ""):
    mn = mnemonic.lower()
    ops = operands.lower()
    pfx = prefix.lower()

    is_avx512 = (
        pfx == "{evex}"
        or bool(ZMM_RE.search(ops))
        or bool(EVEX_OP_RE.search(ops))
        or mn.startswith(AVX512_ONLY_PREFIXES)
    )
    is_vnni = mn in VNNI_MNEMONICS
    is_avx = is_avx512 or is_vnni or bool(YMM_RE.search(ops)) or bool(VEX_SIMD_MNEMONIC_RE.match(mn))
    is_fma = mn.startswith(("vfmadd", "vfnmadd", "vfmsub", "vfnmsub"))
    is_ssse3 = (not is_avx) and (mn in SSSE3_MNEMONICS)
    is_sse41 = (not is_avx) and (mn in SSE41_MNEMONICS)
    is_sse42 = (not is_avx) and (mn in SSE42_MNEMONICS)
    is_bmi = mn in BMI_MNEMONICS

    # Objdump prints "{evex}" prefix on EVEX-encoded 256-bit vpdpbusds etc.
    if "{evex}" in ops:
        is_avx512 = True

    return {
        "ssse3": is_ssse3,
        "sse41": is_sse41,
        "sse42": is_sse42,
        "bmi": is_bmi,
        "avx": is_avx,
        "fma": is_fma,
        "vnni": is_vnni,
        "avx512": is_avx512,
    }


def check_aarch64(objdump: str, archive: str) -> int:
    proc = subprocess.run(
        [objdump, "-d", "--no-show-raw-insn", archive],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"[FAIL] objdump exited with {proc.returncode}: {proc.stderr}\n")
        return 1

    counts = defaultdict(lambda: {"total": 0, "neon": 0})
    current_obj = None

    for line in proc.stdout.splitlines():
        m_obj = OBJECT_HEADER_RE.match(line)
        if m_obj:
            current_obj = m_obj.group(1)
            _ = counts[current_obj]
            continue
        if current_obj is None:
            continue
        m_insn = INSN_LINE_RE.match(line)
        if not m_insn:
            continue
        counts[current_obj]["total"] += 1
        if AARCH64_NEON_OP_RE.search(m_insn.group(3).lower()):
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
        [objdump, "-d", "--no-show-raw-insn", archive],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"[FAIL] objdump exited with {proc.returncode}: {proc.stderr}\n")
        return 1

    cats = ("ssse3", "sse41", "sse42", "bmi", "avx", "fma", "vnni", "avx512")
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

        m_insn = INSN_LINE_RE.match(line)
        if not m_insn:
            continue

        prefix = m_insn.group(1) or ""
        mnemonic = m_insn.group(2)
        operands = m_insn.group(3).strip()
        counts[current_obj]["total"] += 1

        cls = classify_x86(mnemonic, operands, prefix)
        for k in cats:
            if cls[k]:
                counts[current_obj][k] += 1
                if len(samples[current_obj][k]) < 5:
                    samples[current_obj][k].append(f"{mnemonic} {operands}".strip())

    if not counts:
        sys.stderr.write(f"[FAIL] No object files found in {archive}\n")
        return 1

    header = (
        f"{'Object':<26} {'Total':>6} {'SSSE3':>6} {'SSE41':>6} {'SSE42':>6} "
        f"{'BMI':>5} {'AVX2':>6} {'FMA':>5} {'VNNI':>5} {'A512':>5}  Status"
    )
    print(header)
    print("-" * len(header))

    errors = []
    seen = {
        "sse4_1": False,
        "avx2": False,
        "avx_vnni": False,
        "avx512_vnni": False,
    }

    for obj in sorted(counts.keys()):
        c = counts[obj]
        s = samples[obj]
        status = "OK"

        if "nnet_avx512_vnni" in obj:
            seen["avx512_vnni"] = True
            if c["avx"] == 0 or c["fma"] == 0 or c["vnni"] == 0:
                status = "FAIL (missing AVX512-VNNI)"
                errors.append(
                    f"{obj}: expected AVX/FMA/VNNI instructions, got "
                    f"avx={c['avx']} fma={c['fma']} vnni={c['vnni']}"
                )
        elif "nnet_avx_vnni" in obj:
            seen["avx_vnni"] = True
            if c["avx512"] > 0:
                status = "FAIL (AVX-512 leak)"
                errors.append(f"{obj}: AVX-512/EVEX leak in VEX AVX-VNNI TU: {s['avx512']}")
            elif c["avx"] == 0 or c["fma"] == 0 or c["vnni"] == 0:
                status = "FAIL (missing AVX-VNNI)"
                errors.append(
                    f"{obj}: expected AVX/FMA/VNNI instructions, got "
                    f"avx={c['avx']} fma={c['fma']} vnni={c['vnni']}"
                )
        elif "nnet_avx2" in obj:
            seen["avx2"] = True
            if c["avx512"] > 0 or c["vnni"] > 0:
                status = "FAIL (VNNI/AVX-512 leak)"
                errors.append(f"{obj}: VNNI/AVX-512 leak: vnni={s['vnni']} avx512={s['avx512']}")
            elif c["avx"] == 0 or c["fma"] == 0:
                status = "FAIL (missing AVX2/FMA)"
                errors.append(f"{obj}: expected AVX2 and FMA instructions, got avx={c['avx']} fma={c['fma']}")
        elif "nnet_sse4_1" in obj:
            seen["sse4_1"] = True
            leaks = []
            for k in ("sse42", "bmi", "avx", "fma", "vnni", "avx512"):
                if c[k] > 0:
                    leaks.append(f"{k}={s[k]}")
            if leaks:
                status = "FAIL (ISA leak)"
                errors.append(f"{obj}: forbidden ISA leak: {', '.join(leaks)}")
            elif c["ssse3"] + c["sse41"] == 0:
                status = "FAIL (missing SSSE3/SSE4.1)"
                errors.append(f"{obj}: expected SSSE3/SSE4.1 instructions, got 0")
        else:
            leaks = []
            for k in cats:
                if c[k] > 0:
                    leaks.append(f"{k}={s[k]}")
            if leaks:
                status = "FAIL (ISA leak)"
                errors.append(f"{obj}: baseline/RTCD ISA leak: {', '.join(leaks)}")

        print(
            f"{obj:<26} {c['total']:>6} {c['ssse3']:>6} {c['sse41']:>6} {c['sse42']:>6} "
            f"{c['bmi']:>5} {c['avx']:>6} {c['fma']:>5} {c['vnni']:>5} {c['avx512']:>5}  {status}"
        )

    if not seen["sse4_1"]:
        errors.append("Missing nnet_sse4_1 object file in archive")
    if not seen["avx2"]:
        errors.append("Missing nnet_avx2 object file in archive")
    if expect_avx_vnni and not seen["avx_vnni"]:
        errors.append("Missing nnet_avx_vnni object file in archive")
    if expect_avx512_vnni and not seen["avx512_vnni"]:
        errors.append("Missing nnet_avx512_vnni object file in archive")

    if errors:
        sys.stderr.write("\n[FAIL] ISA purity check failed:\n")
        for err in errors:
            sys.stderr.write(f"  - {err}\n")
        return 1

    print("\n[PASS] check_isa: 0 SIMD leaks across SSSE3/SSE4.1/SSE4.2/BMI/AVX2/FMA/VNNI/AVX-512.")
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
