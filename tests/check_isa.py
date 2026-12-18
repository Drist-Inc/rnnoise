#!/usr/bin/env python3
"""Layer 3: Binary ISA purity checker for RNNoise static archive.

Disassembles every object member inside librnnoise.a via objdump and verifies:
  1. AVX / AVX2 / FMA instructions appear ONLY in nnet_avx2.c.o (and are > 0).
  2. SSE4.1 instructions appear ONLY in nnet_sse4_1.c.o (and are > 0), with 0 AVX/FMA.
  3. All baseline / RTCD objects (rtcd_x86.c.o, denoise.c.o, nnet.c.o,
     nnet_default.c.o, rnn.c.o, kiss_fft.c.o, pitch.c.o, etc.) contain
     ZERO AVX/AVX2/FMA and ZERO SSE4.1 instructions.
"""

import argparse
import re
import subprocess
import sys
from collections import defaultdict

OBJECT_HEADER_RE = re.compile(r"^([^\s:]+\.o):\s+file format")
INSN_LINE_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s+([a-zA-Z][a-zA-Z0-9_]*)\b(.*)$")

# VEX/EVEX SIMD registers or mnemonics (AVX / AVX2 / FMA).
YMM_ZMM_RE = re.compile(r"\b[yz]mm\d+\b")
VEX_SIMD_MNEMONIC_RE = re.compile(
    r"^(v(?:fmadd|fnmadd|fmsub|fnmsub|add|sub|mul|div|max|min|sqrt|rcp|rsqrt|"
    r"mov|padd|psub|pmul|pmadd|pavg|pmax|pmin|pand|por|pxor|psll|psrl|psra|"
    r"punpck|pshuf|palign|pblend|pextr|pinsr|pmov|pbroadcast|perm|insert|"
    r"extract|gather|broadcast|cvt|comi|ucomi|cmp|xor|and|or|shuf|unpck|"
    r"blend|dp|round|test|zeroupper|zeroall|maskmov|lddqu|hadd|hsub|addsub|"
    r"phadd|phsub|psign|pabs|pack|pcmp|ptest|psad|mpsad|phminpos|aes|pclmul))"
)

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


def classify_instruction(mnemonic: str, operands: str):
    mn = mnemonic.lower()
    ops = operands.lower()
    is_avx = bool(YMM_ZMM_RE.search(ops)) or bool(VEX_SIMD_MNEMONIC_RE.match(mn))
    is_fma = mn.startswith(("vfmadd", "vfnmadd", "vfmsub", "vfnmsub"))
    is_sse41 = (not is_avx) and (mn in SSE41_MNEMONICS)
    return is_avx, is_fma, is_sse41


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify x86_64 ISA purity of librnnoise.a")
    parser.add_argument("--objdump", default="objdump", help="Path to objdump executable")
    parser.add_argument("--archive", required=True, help="Path to librnnoise.a")
    args = parser.parse_args()

    proc = subprocess.run(
        [args.objdump, "-d", "--no-show-raw-insn", args.archive],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"[FAIL] objdump exited with {proc.returncode}: {proc.stderr}\n")
        return 1

    counts = defaultdict(lambda: {"total": 0, "avx": 0, "fma": 0, "sse41": 0})
    samples = defaultdict(lambda: {"avx": [], "sse41": []})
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

        mnemonic = m_insn.group(1)
        operands = m_insn.group(2).strip()
        counts[current_obj]["total"] += 1

        is_avx, is_fma, is_sse41 = classify_instruction(mnemonic, operands)
        if is_avx:
            counts[current_obj]["avx"] += 1
            if len(samples[current_obj]["avx"]) < 5:
                samples[current_obj]["avx"].append(f"{mnemonic} {operands}".strip())
        if is_fma:
            counts[current_obj]["fma"] += 1
        if is_sse41:
            counts[current_obj]["sse41"] += 1
            if len(samples[current_obj]["sse41"]) < 5:
                samples[current_obj]["sse41"].append(f"{mnemonic} {operands}".strip())

    if not counts:
        sys.stderr.write(f"[FAIL] No object files found in {args.archive}\n")
        return 1

    print(f"{'Object':<28} {'Total':>8} {'SSE4.1':>8} {'AVX/AVX2':>10} {'FMA':>8}  Status")
    print("-" * 76)

    errors = []
    saw_avx2_obj = False
    saw_sse41_obj = False

    for obj in sorted(counts.keys()):
        c = counts[obj]
        status = "OK"
        if "nnet_avx2" in obj:
            saw_avx2_obj = True
            if c["avx"] == 0 or c["fma"] == 0:
                status = "FAIL (missing AVX2/FMA)"
                errors.append(f"{obj}: expected AVX2 and FMA instructions, got avx={c['avx']} fma={c['fma']}")
        elif "nnet_sse4_1" in obj:
            saw_sse41_obj = True
            if c["avx"] > 0 or c["fma"] > 0:
                status = "FAIL (AVX/FMA leak)"
                errors.append(f"{obj}: AVX/FMA leak: {samples[obj]['avx']}")
            elif c["sse41"] == 0:
                status = "FAIL (missing SSE4.1)"
                errors.append(f"{obj}: expected SSE4.1 instructions, got 0")
        else:
            if c["avx"] > 0 or c["fma"] > 0:
                status = "FAIL (AVX/FMA leak)"
                errors.append(f"{obj}: AVX/FMA leak: {samples[obj]['avx']}")
            elif c["sse41"] > 0:
                status = "FAIL (SSE4.1 leak)"
                errors.append(f"{obj}: SSE4.1 leak: {samples[obj]['sse41']}")

        print(f"{obj:<28} {c['total']:>8} {c['sse41']:>8} {c['avx']:>10} {c['fma']:>8}  {status}")

    if not saw_avx2_obj:
        errors.append("Missing nnet_avx2 object file in archive")
    if not saw_sse41_obj:
        errors.append("Missing nnet_sse4_1 object file in archive")

    if errors:
        sys.stderr.write("\n[FAIL] ISA purity check failed:\n")
        for err in errors:
            sys.stderr.write(f"  - {err}\n")
        return 1

    print("\n[PASS] check_isa: 0 SIMD leaks in baseline/RTCD objects; SSE4.1 and AVX2+FMA verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
