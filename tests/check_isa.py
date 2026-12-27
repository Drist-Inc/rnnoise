#!/usr/bin/env python3
"""Layer 3: Binary ISA purity, RTCD symbol completeness, AVX-SSE hygiene, and K-hash checker.

Works with both GNU objdump and LLVM objdump (llvm-objdump).
Uses raw instruction bytes (not just text heuristics) to reliably distinguish
legacy, VEX (0xC4/0xC5), and EVEX (0x62) encodings and AVX-512 sub-extensions
(AVX-512F/VL vs AVX-512BW vs AVX-512DQ vs AVX-512-VNNI) on x86_64.

Inspired by pg83/str's binary verification (dev/proof/check_targets.py, dev/lab/sigs.py,
and mutant self-checks):
  0. Runs a built-in raw-byte decoder self-test (--self-test) so regressions in the
     ISA classifier itself are caught immediately.
  1. Verifies ISA isolation on x86_64:
     - Baseline / RTCD objects contain ZERO SSE3, SSSE3, SSE4.1, SSE4.2, AES/PCLMUL,
       BMI/POPCNT, AVX/AVX2, FMA, VNNI, or AVX-512/EVEX instructions.
     - nnet_sse4_1.c.o contains both SSSE3 and SSE4.1 (> 0) and ZERO SSE4.2, BMI,
       AVX/AVX2, FMA, VNNI, or AVX-512/EVEX.
     - nnet_avx2.c.o contains AVX/AVX2, FMA, and vzeroupper (> 0) and ZERO legacy SSE
       vector ops (no AVX-SSE transition stalls), SSE4.2, BMI, VNNI, or AVX-512/EVEX.
     - pitch_avx2.c.o is required separately and must not fuse multiply-adds.
     - nnet_avx_vnni.c.o (when built) contains VEX-encoded VNNI, AVX/AVX2, FMA, and
       vzeroupper (> 0), and ZERO EVEX/AVX-512, legacy SSE, SSE4.2, or BMI.
     - nnet_avx512_vnni.c.o (when built) contains EVEX-encoded VNNI, AVX/AVX2, FMA, and
       vzeroupper (> 0), and ZERO AVX-512BW, AVX-512DQ (not gated by src/rtcd_x86.c),
       VEX-encoded VNNI, legacy SSE, SSE4.2, or BMI.
  2. Verifies RTCD symbol completeness (all rnn_compute_{linear,activation,conv2d}_*
     dispatch targets and rnn_select_arch exist in their expected object files).
  3. Emits normalized per-object and archive SHA-256 ASM signatures (K-hash) and
     supports incremental proof caching via --cache-dir / RNNOISE_PROOF_CACHE.

On aarch64, verifies that nnet_default.c.o emits NEON vector instructions and defines
the expected compute_* dispatch symbols. Only nnet_dotprod.c.o may use SDOT or UDOT.
"""

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
from collections import defaultdict

# Matches both GNU ("obj.o: file format ...") and LLVM ("lib.a(obj.o): file format ...")
OBJECT_HEADER_RE = re.compile(r"^(?:[^\s:(]+\()?([^\s:()]+\.o)\)?:\s+file format")

# Matches function symbol headers in GNU & LLVM objdump:
#   "0000000000000000 <rnn_compute_linear_avx2>:"
SYMBOL_HEADER_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")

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
    r"(\(bad\)|<unknown>|\.inst|[a-zA-Z][a-zA-Z0-9_.]*)(?:\s+(.*))?$"
)

XMM_RE = re.compile(r"\bxmm\d+\b")
YMM_RE = re.compile(r"\bymm\d+\b")
ZMM_RE = re.compile(r"\bzmm\d+\b")
EVEX_OP_RE = re.compile(r"(?:\{k[1-7]\}|\{z\}|\{1to\d+\}|\{r[nduz]-sae\}|\{sae\}|%k[0-7]\b|\bk[0-7]\b)")
COMMENT_RE = re.compile(r"\s*#.*$")
HEX_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")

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

# EVEX-encoded byte/word instructions that require AVX-512BW (not gated by src/rtcd_x86.c).
AVX512BW_MNEMONICS = {
    "vpshufb", "vpalignr", "vpmaddubsw", "vpmulhrsw",
    "vpabsb", "vpabsw",
    "vpacksswb", "vpackuswb", "vpackssdw", "vpackusdw",
    "vpaddb", "vpaddw", "vpaddsb", "vpaddsw", "vpaddusb", "vpaddusw",
    "vpsubb", "vpsubw", "vpsubsb", "vpsubsw", "vpsubusb", "vpsubusw",
    "vpavgb", "vpavgw",
    "vpcmpeqb", "vpcmpeqw", "vpcmpgtb", "vpcmpgtw",
    "vpcmpb", "vpcmpub", "vpcmpw", "vpcmpuw",
    "vpmaxsb", "vpmaxsw", "vpmaxub", "vpmaxuw",
    "vpminsb", "vpminsw", "vpminub", "vpminuw",
    "vpmulhuw", "vpmulhw", "vpmullw", "vpmaddwd",
    "vpsadbw", "vdbpsadbw",
    "vpmovsxbw", "vpmovzxbw", "vpmovwb", "vpmovswb", "vpmovuswb",
    "vpunpckhbw", "vpunpckhwd", "vpunpcklbw", "vpunpcklwd",
    "vpsllw", "vpsllvw", "vpsrlw", "vpsrlvw", "vpsraw", "vpsravw",
    "vpshufhw", "vpshuflw", "vpermw", "vpermi2w", "vpermt2w",
    "vpbroadcastb", "vpbroadcastw",
    "vmovdqu8", "vmovdqu16",
    "vpblendmb", "vpblendmw",
    "vptestmb", "vptestmw", "vptestnmb", "vptestnmw",
    "vpmovm2b", "vpmovm2w", "vpmovb2m", "vpmovw2m",
}

# 32-bit and 64-bit opmask instructions require AVX-512BW.
AVX512BW_OPMASK_MNEMONICS = {
    "kmovd", "kmovq", "kaddd", "kaddq", "kandd", "kandq", "kandnd", "kandnq",
    "knotd", "knotq", "kord", "korq", "kortestd", "kortestq",
    "kshiftld", "kshiftlq", "kshiftrd", "kshiftrq", "ktestd", "ktestq",
    "kunpckwd", "kunpckdq", "kxnord", "kxnorq", "kxord", "kxorq",
}

# EVEX-encoded doubleword/quadword instructions that require AVX-512DQ (not gated by src/rtcd_x86.c).
AVX512DQ_MNEMONICS = {
    "vpmullq",
    "vandps", "vandpd", "vandnps", "vandnpd",
    "vorps", "vorpd", "vxorps", "vxorpd",
    "vcvtqq2ps", "vcvtqq2pd", "vcvtuqq2ps", "vcvtuqq2pd",
    "vcvtps2qq", "vcvtpd2qq", "vcvtps2uqq", "vcvtpd2uqq",
    "vcvttps2qq", "vcvttpd2qq", "vcvttps2uqq", "vcvttpd2uqq",
    "vextractf64x2", "vextracti64x2", "vinsertf64x2", "vinserti64x2",
    "vbroadcastf32x2", "vbroadcastf64x2", "vbroadcasti32x2", "vbroadcasti64x2",
    "vfpclassps", "vfpclasspd", "vfpclassss", "vfpclasssd",
    "vrangeps", "vrangepd", "vrangess", "vrangesd",
    "vreduceps", "vreducepd", "vreducess", "vreducesd",
    "vpmovm2d", "vpmovm2q", "vpmovd2m", "vpmovq2m",
}

# 8-bit opmask instructions (plus kaddw/ktestw) require AVX-512DQ.
AVX512DQ_OPMASK_MNEMONICS = {
    "kmovb", "kaddb", "kaddw", "kandb", "kandnb", "knotb", "korb",
    "kortestb", "kshiftlb", "kshiftrb", "ktestb", "ktestw", "kxnorb", "kxorb",
}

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

REQUIRED_RTCD_SYMBOLS = {
    "nnet_default": ("rnn_compute_linear_c", "rnn_compute_activation_c", "rnn_compute_conv2d_c"),
    "nnet_sse4_1": ("rnn_compute_linear_sse4_1", "rnn_compute_activation_sse4_1", "rnn_compute_conv2d_sse4_1"),
    "nnet_avx2": ("rnn_compute_linear_avx2", "rnn_compute_activation_avx2", "rnn_compute_conv2d_avx2"),
    "nnet_avx_vnni": ("rnn_compute_linear_avx_vnni", "rnn_compute_activation_avx_vnni", "rnn_compute_conv2d_avx_vnni"),
    "nnet_avx512_vnni": ("rnn_compute_linear_avx512_vnni", "rnn_compute_activation_avx512_vnni", "rnn_compute_conv2d_avx512_vnni"),
    "rtcd_x86": ("rnn_select_arch",),
}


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
    is_avx512bw = (is_evex and mn in AVX512BW_MNEMONICS) or (mn in AVX512BW_OPMASK_MNEMONICS)
    is_avx512dq = (is_evex and mn in AVX512DQ_MNEMONICS) or (mn in AVX512DQ_OPMASK_MNEMONICS)
    is_avx512f_vl = is_evex and not is_vnni_evex and not is_avx512bw and not is_avx512dq
    is_avx512 = is_evex or is_avx512bw or is_avx512dq
    is_fma = mn.startswith(("vfmadd", "vfnmadd", "vfmsub", "vfnmsub"))
    # BMI instructions (andn/bextr/shlx/etc.) also use VEX encoding; exclude them from AVX SIMD count.
    is_bmi = (mn in BMI_MNEMONICS) and not is_compat_bsf_tzcnt(raw_bytes)
    is_avx = (not is_bmi) and (is_vex or is_avx512 or bool(YMM_RE.search(ops)))
    is_legacy_sse = (enc == "legacy") and (not is_avx) and bool(XMM_RE.search(ops))
    is_vzeroupper = (mn in ("vzeroupper", "vzeroall"))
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
        "avx512f_vl": is_avx512f_vl,
        "avx512bw": is_avx512bw,
        "avx512dq": is_avx512dq,
        "avx512": is_avx512,
        "legacy_sse": is_legacy_sse,
        "vzeroupper": is_vzeroupper,
    }


def normalize_insn_for_sig(mnemonic: str, operands: str) -> str:
    """Normalize an instruction for deterministic ASM SHA-256 fingerprinting."""
    clean_ops = COMMENT_RE.sub("", operands).strip()
    clean_ops = HEX_ADDR_RE.sub("0x?", clean_ops)
    return f"{mnemonic.lower()} {clean_ops}".strip()


def disassemble_and_khash(objdump: str, archive: str, arch: str = "x86_64"):
    """Run objdump -d and compute normalized per-object SHA-256 and archive K-hash."""
    proc = subprocess.run(
        [objdump, "-d", archive],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"objdump exited with {proc.returncode}: {proc.stderr}")

    lines = proc.stdout.splitlines()
    hashers = defaultdict(hashlib.sha256)
    current_obj = None
    insn_re = AARCH64_INSN_LINE_RE if arch == "aarch64" else RAW_INSN_LINE_RE

    for line in lines:
        m_obj = OBJECT_HEADER_RE.match(line)
        if m_obj:
            current_obj = m_obj.group(1)
            _ = hashers[current_obj]
            continue
        if current_obj is None:
            continue
        m_sym = SYMBOL_HEADER_RE.match(line)
        if m_sym:
            hashers[current_obj].update(f"@{m_sym.group(1)}\n".encode("ascii", "replace"))
            continue
        m_insn = insn_re.match(line)
        if not m_insn:
            continue
        if arch == "aarch64":
            mn = m_insn.group(2)
            ops = (m_insn.group(3) or "").strip()
        else:
            mn = m_insn.group(3)
            ops = (m_insn.group(4) or "").strip()
        hashers[current_obj].update(
            (normalize_insn_for_sig(mn, ops) + "\n").encode("ascii", "replace")
        )

    object_sigs = {obj: h.hexdigest() for obj, h in sorted(hashers.items())}
    archive_h = hashlib.sha256()
    for obj, sig in object_sigs.items():
        archive_h.update(f"{obj}:{sig}\n".encode("ascii", "replace"))
    return archive_h.hexdigest(), object_sigs, lines


def compute_archive_khash(objdump: str, archive: str, arch: str = "x86_64"):
    """Compute normalized archive K-hash and per-object SHA-256 signatures."""
    khash, object_sigs, _ = disassemble_and_khash(objdump, archive, arch)
    return khash, object_sigs


def file_sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cache_entry(cache_dir: str, prefix: str, cache_key: str):
    if not cache_dir:
        return None
    entry_path = pathlib.Path(cache_dir) / f"{prefix}_{cache_key[:32]}.json"
    if not entry_path.is_file():
        return None
    try:
        data = json.loads(entry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("cache_key") != cache_key or data.get("status") != "PASS":
        return None
    return data


def save_cache_entry(cache_dir: str, prefix: str, cache_key: str, payload: dict) -> None:
    if not cache_dir:
        return
    cdir = pathlib.Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    entry_path = cdir / f"{prefix}_{cache_key[:32]}.json"
    tmp_path = cdir / f"{prefix}_{cache_key[:32]}.json.tmp.{os.getpid()}"
    data = dict(payload)
    data["cache_key"] = cache_key
    data["status"] = "PASS"
    tmp_path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, entry_path)


def run_self_test() -> int:
    """Verify classify_x86 on synthetic raw-byte mutants (fail-closed checker sanity)."""
    cases = [
        ("evex_vnni_ymm", [0x62, 0xF2, 0x75, 0x28, 0x51, 0x01], "vpdpbusds", "(%rcx),%ymm1,%ymm0", "",
         {"vnni_evex": True, "avx512": True, "avx512f_vl": False, "avx512bw": False, "avx512dq": False,
          "vnni_vex": False, "avx": True, "legacy_sse": False}),
        ("evex_vnni_zmm", [0x62, 0xF2, 0x75, 0x48, 0x51, 0x01], "vpdpbusds", "(%rcx),%zmm1,%zmm0", "",
         {"vnni_evex": True, "avx512": True, "avx512f_vl": False, "avx512bw": False, "avx512dq": False,
          "vnni_vex": False, "avx": True, "legacy_sse": False}),
        ("vex_vnni_ymm", [0xC4, 0xE2, 0x75, 0x51, 0x01], "vpdpbusds", "(%rcx),%ymm1,%ymm0", "{vex}",
         {"vnni_vex": True, "vnni_evex": False, "avx512": False, "avx512f_vl": False,
          "avx512bw": False, "avx512dq": False, "avx": True, "legacy_sse": False}),
        ("avx512bw_vpshufb_zmm", [0x62, 0xF2, 0x75, 0x48, 0x00, 0xC2], "vpshufb", "%zmm2,%zmm1,%zmm0", "",
         {"avx512bw": True, "avx512": True, "avx512dq": False, "avx512f_vl": False, "vnni_evex": False}),
        ("avx512dq_vpmullq_zmm", [0x62, 0xF2, 0xF5, 0x48, 0x40, 0xC2], "vpmullq", "%zmm2,%zmm1,%zmm0", "",
         {"avx512dq": True, "avx512": True, "avx512bw": False, "avx512f_vl": False, "vnni_evex": False}),
        ("avx512dq_vandps_zmm", [0x62, 0xF1, 0x74, 0x48, 0x54, 0xC2], "vandps", "%zmm2,%zmm1,%zmm0", "",
         {"avx512dq": True, "avx512": True, "avx512bw": False, "avx512f_vl": False}),
        ("avx512f_vpmovusdb", [0x62, 0xF2, 0x7E, 0x48, 0x11, 0x07], "vpmovusdb", "%zmm0,(%rdi)", "",
         {"avx512f_vl": True, "avx512": True, "avx512bw": False, "avx512dq": False, "vnni_evex": False}),
        ("vex_vpshufb_ymm", [0xC4, 0xE2, 0x75, 0x00, 0xC2], "vpshufb", "%ymm2,%ymm1,%ymm0", "",
         {"avx": True, "avx512": False, "avx512bw": False, "avx512dq": False}),
        ("vex_vandps_ymm", [0xC5, 0xF4, 0x54, 0xC2], "vandps", "%ymm2,%ymm1,%ymm0", "",
         {"avx": True, "avx512": False, "avx512dq": False, "avx512bw": False}),
        ("avx2_fma", [0xC4, 0xE2, 0x7D, 0xB8, 0xC1], "vfmadd231ps", "%ymm1,%ymm0,%ymm0", "",
         {"avx": True, "fma": True, "avx512": False, "legacy_sse": False}),
        ("vzeroupper", [0xC5, 0xF8, 0x77], "vzeroupper", "", "",
         {"vzeroupper": True, "avx": True, "legacy_sse": False}),
        ("legacy_sse2", [0x0F, 0x58, 0xC1], "addps", "%xmm1,%xmm0", "",
         {"legacy_sse": True, "avx": False, "ssse3": False, "sse41": False}),
        ("ssse3_pmaddubsw", [0x66, 0x0F, 0x38, 0x04, 0xC1], "pmaddubsw", "%xmm1,%xmm0", "",
         {"ssse3": True, "legacy_sse": True, "avx": False}),
        ("sse41_roundps", [0x66, 0x0F, 0x3A, 0x08, 0xC0, 0x01], "roundps", "$0x1,%xmm0,%xmm0", "",
         {"sse41": True, "legacy_sse": True, "avx": False}),
        ("sse42_popcnt", [0xF3, 0x0F, 0xB8, 0xC0], "popcnt", "%eax,%eax", "",
         {"sse42": True, "avx": False}),
        ("bmi2_shrx", [0xC4, 0xE2, 0x7B, 0xF7, 0xC1], "shrx", "%eax,%ecx,%eax", "",
         {"bmi": True, "avx": False}),
        ("compat_bsf_tzcnt", [0xF3, 0x0F, 0xBC, 0xC1], "tzcnt", "%ecx,%eax", "",
         {"bmi": False, "avx": False}),
        ("bad_insn", [0xFF, 0xFF], "(bad)", "", "",
         {"bad": True}),
    ]
    for name, raw_bytes, mn, ops, pfx, expected in cases:
        got = classify_x86(raw_bytes, mn, ops, pfx)
        for key, exp_val in expected.items():
            if got[key] != exp_val:
                sys.stderr.write(
                    f"[FAIL] check_isa self-test '{name}': expected {key}={exp_val}, got {got[key]}\n"
                )
                return 1
    return 0


def check_aarch64(objdump: str, archive: str, cache_dir: str = "") -> int:
    try:
        khash, object_sigs, lines = disassemble_and_khash(objdump, archive, "aarch64")
    except RuntimeError as exc:
        sys.stderr.write(f"[FAIL] {exc}\n")
        return 1

    if not object_sigs:
        sys.stderr.write(f"[FAIL] No object files found in {archive}\n")
        return 1

    script_sha = file_sha256(pathlib.Path(__file__).resolve())
    cache_key = hashlib.sha256(
        f"check_isa:v2:aarch64:{script_sha}:{khash}".encode("ascii")
    ).hexdigest()
    cached = load_cache_entry(cache_dir, "check_isa", cache_key)
    if cached is not None:
        print(f"[CACHE HIT] check_isa (K-hash={khash[:16]}, script={script_sha[:12]})")
        print("[PASS] check_isa: AArch64 NEON vectorization & symbols verified (cached).")
        return 0

    counts = defaultdict(lambda: {"total": 0, "neon": 0, "dot": 0, "bad": 0})
    symbols = defaultdict(set)
    current_obj = None

    for line in lines:
        m_obj = OBJECT_HEADER_RE.match(line)
        if m_obj:
            current_obj = m_obj.group(1)
            _ = counts[current_obj]
            continue
        if current_obj is None:
            continue
        m_sym = SYMBOL_HEADER_RE.match(line)
        if m_sym:
            symbols[current_obj].add(m_sym.group(1))
            continue
        m_insn = AARCH64_INSN_LINE_RE.match(line)
        if not m_insn:
            continue
        counts[current_obj]["total"] += 1
        mn = m_insn.group(2)
        ops = (m_insn.group(3) or "").strip()
        if mn.lower() in ("(bad)", "<unknown>", ".inst"):
            counts[current_obj]["bad"] += 1
        if mn.lower().split(".")[0] in ("sdot", "udot"):
            counts[current_obj]["dot"] += 1
        if AARCH64_NEON_OP_RE.search(ops.lower()):
            counts[current_obj]["neon"] += 1

    print(f"{'Object':<28} {'Total':>8} {'NEON':>8} {'K-hash':>12}  Status")
    print("-" * 70)
    saw_nnet_default = False
    errors = []
    for obj in sorted(counts.keys()):
        c = counts[obj]
        sig = object_sigs[obj][:12]
        status = "OK"
        if c["bad"]:
            status = "FAIL (bad insn)"
            errors.append(f"{obj}: {c['bad']} undecodable instructions")
        if pathlib.Path(obj).name in ("nnet_dotprod.c.o", "nnet_dotprod.o"):
            if not c["dot"] or "rnn_compute_linear_dotprod" not in symbols[obj]:
                status = "FAIL (missing dotprod)"
                errors.append(f"{obj}: expected ARM dotprod kernel")
        elif c["dot"]:
            status = "FAIL (dotprod leak)"
            errors.append(f"{obj}: dotprod in baseline object")
        if "nnet_default" in obj:
            saw_nnet_default = True
            if c["neon"] == 0:
                status = "FAIL (missing NEON)"
                errors.append(f"{obj}: expected NEON vector instructions, got 0")
            missing_syms = [s for s in REQUIRED_RTCD_SYMBOLS["nnet_default"] if s not in symbols[obj]]
            if missing_syms:
                status = "FAIL (missing symbols)"
                errors.append(f"{obj}: missing expected symbols: {missing_syms}")
        print(f"{obj:<28} {c['total']:>8} {c['neon']:>8} {sig:>12}  {status}")

    if not saw_nnet_default:
        errors.append("Missing nnet_default object file in archive")

    if errors:
        sys.stderr.write("\n[FAIL] AArch64 NEON check failed:\n")
        for err in errors:
            sys.stderr.write(f"  - {err}\n")
        return 1

    print(f"\nArchive K-hash: {khash}")
    if cache_dir:
        save_cache_entry(cache_dir, "check_isa", cache_key, {
            "arch": "aarch64",
            "khash": khash,
            "script_sha256": script_sha,
            "object_sigs": object_sigs,
        })
        print(f"[CACHE MISS] check_isa (K-hash={khash[:16]}, script={script_sha[:12]}) -> cached")
    print("[PASS] check_isa: AArch64 NEON vectorization & symbols verified.")
    return 0


def check_x86_64(
    objdump: str,
    archive: str,
    expect_avx_vnni: bool,
    expect_avx512_vnni: bool,
    cache_dir: str = "",
) -> int:
    try:
        khash, object_sigs, lines = disassemble_and_khash(objdump, archive, "x86_64")
    except RuntimeError as exc:
        sys.stderr.write(f"[FAIL] {exc}\n")
        return 1

    if not object_sigs:
        sys.stderr.write(f"[FAIL] No object files found in {archive}\n")
        return 1

    script_sha = file_sha256(pathlib.Path(__file__).resolve())
    cache_key = hashlib.sha256(
        f"check_isa:v2:x86_64:{int(expect_avx_vnni)}:{int(expect_avx512_vnni)}:{script_sha}:{khash}".encode("ascii")
    ).hexdigest()
    cached = load_cache_entry(cache_dir, "check_isa", cache_key)
    if cached is not None:
        print(f"[CACHE HIT] check_isa (K-hash={khash[:16]}, script={script_sha[:12]})")
        print(
            "[PASS] check_isa: decoder self-test OK, 0 SIMD/BW/DQ/legacy-SSE leaks, "
            "RTCD symbols & vzeroupper verified (cached)."
        )
        return 0

    if run_self_test() != 0:
        return 1

    cats = (
        "bad", "sse3", "ssse3", "sse41", "sse42", "aes", "bmi",
        "avx", "fma", "vnni_vex", "vnni_evex", "avx512f_vl", "avx512bw",
        "avx512dq", "avx512", "legacy_sse", "vzeroupper",
    )
    counts = defaultdict(lambda: {k: 0 for k in ("total",) + cats})
    samples = defaultdict(lambda: {k: [] for k in cats})
    symbols = defaultdict(set)
    current_obj = None

    for line in lines:
        m_obj = OBJECT_HEADER_RE.match(line)
        if m_obj:
            current_obj = m_obj.group(1)
            _ = counts[current_obj]
            continue

        if current_obj is None:
            continue

        m_sym = SYMBOL_HEADER_RE.match(line)
        if m_sym:
            symbols[current_obj].add(m_sym.group(1))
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

    header = (
        f"{'Object':<24} {'Total':>6} {'S41':>4} {'AVX2':>5} {'FMA':>4} "
        f"{'VEXV':>4} {'EVXV':>4} {'512F':>4} {'512BW':>5} {'512DQ':>5} "
        f"{'VZUP':>4} {'K-hash':>12}  Status"
    )
    print(header)
    print("-" * len(header))

    errors = []
    seen = {
        "sse4_1": False,
        "nnet_avx2": False,
        "pitch_avx2": False,
        "avx_vnni": False,
        "avx512_vnni": False,
        "denoise": False,
        "nnet_default": False,
        "rtcd_x86": False,
    }
    baseline_forbidden = (
        "sse3", "ssse3", "sse41", "sse42", "aes", "bmi",
        "avx", "fma", "vnni_vex", "vnni_evex", "avx512f_vl",
        "avx512bw", "avx512dq", "avx512", "vzeroupper",
    )

    for obj in sorted(counts.keys()):
        c = counts[obj]
        s = samples[obj]
        sig = object_sigs[obj][:12]
        status = "OK"

        if "denoise" in obj and c["total"] > 0:
            seen["denoise"] = True
        if "nnet_default" in obj and c["total"] > 0:
            seen["nnet_default"] = True
            missing = [sym for sym in REQUIRED_RTCD_SYMBOLS["nnet_default"] if sym not in symbols[obj]]
            if missing:
                status = "FAIL (missing symbols)"
                errors.append(f"{obj}: missing RTCD symbols {missing}")
        if "rtcd_x86" in obj and c["total"] > 0:
            seen["rtcd_x86"] = True
            missing = [sym for sym in REQUIRED_RTCD_SYMBOLS["rtcd_x86"] if sym not in symbols[obj]]
            if missing:
                status = "FAIL (missing symbols)"
                errors.append(f"{obj}: missing RTCD symbols {missing}")

        if c["bad"] > 0:
            status = "FAIL (bad insn)"
            errors.append(f"{obj}: undecodable (bad) instructions: {s['bad']}")
        elif "nnet_avx512_vnni" in obj:
            seen["avx512_vnni"] = True
            leaks = [
                f"{k}={s[k]}"
                for k in ("sse42", "aes", "bmi", "vnni_vex", "avx512bw", "avx512dq", "legacy_sse")
                if c[k] > 0
            ]
            missing = [sym for sym in REQUIRED_RTCD_SYMBOLS["nnet_avx512_vnni"] if sym not in symbols[obj]]
            if leaks:
                status = "FAIL (ISA leak)"
                errors.append(f"{obj}: forbidden ISA in AVX-512-VNNI TU: {', '.join(leaks)}")
            elif missing:
                status = "FAIL (missing symbols)"
                errors.append(f"{obj}: missing RTCD symbols {missing}")
            elif c["avx"] == 0 or c["fma"] == 0 or c["vnni_evex"] == 0 or c["vzeroupper"] == 0:
                status = "FAIL (missing EVEX VNNI)"
                errors.append(
                    f"{obj}: expected AVX/FMA/EVEX-VNNI/vzeroupper, got avx={c['avx']} fma={c['fma']} "
                    f"vnni_evex={c['vnni_evex']} vzeroupper={c['vzeroupper']}"
                )
        elif "nnet_avx_vnni" in obj:
            seen["avx_vnni"] = True
            leaks = [
                f"{k}={s[k]}"
                for k in ("sse42", "aes", "bmi", "vnni_evex", "avx512f_vl", "avx512bw", "avx512dq", "avx512", "legacy_sse")
                if c[k] > 0
            ]
            missing = [sym for sym in REQUIRED_RTCD_SYMBOLS["nnet_avx_vnni"] if sym not in symbols[obj]]
            if leaks:
                status = "FAIL (ISA leak)"
                errors.append(f"{obj}: forbidden ISA in VEX AVX-VNNI TU: {', '.join(leaks)}")
            elif missing:
                status = "FAIL (missing symbols)"
                errors.append(f"{obj}: missing RTCD symbols {missing}")
            elif c["avx"] == 0 or c["fma"] == 0 or c["vnni_vex"] == 0 or c["vzeroupper"] == 0:
                status = "FAIL (missing VEX VNNI)"
                errors.append(
                    f"{obj}: expected AVX/FMA/VEX-VNNI/vzeroupper, got avx={c['avx']} fma={c['fma']} "
                    f"vnni_vex={c['vnni_vex']} vzeroupper={c['vzeroupper']}"
                )
        elif "nnet_avx2" in obj or "pitch_avx2" in obj:
            pitch = "pitch_avx2" in obj
            seen["pitch_avx2" if pitch else "nnet_avx2"] = True
            leaks = [
                f"{k}={s[k]}"
                for k in ("sse42", "aes", "bmi", "vnni_vex", "vnni_evex", "avx512f_vl", "avx512bw", "avx512dq", "avx512", "legacy_sse")
                if c[k] > 0
            ]
            required = ("rnn_pitch_xcorr_avx2",) if pitch else REQUIRED_RTCD_SYMBOLS["nnet_avx2"]
            missing = [sym for sym in required if sym not in symbols[obj]]
            if pitch and c["fma"]:
                leaks.append("fused pitch accumulation")
            if leaks:
                status = "FAIL (ISA leak)"
                errors.append(f"{obj}: forbidden ISA in AVX2 TU: {', '.join(leaks)}")
            elif missing:
                status = "FAIL (missing symbols)"
                errors.append(f"{obj}: missing RTCD symbols {missing}")
            elif c["avx"] == 0 or (not pitch and c["fma"] == 0) or c["vzeroupper"] == 0:
                status = "FAIL (missing AVX2/FMA)"
                errors.append(
                    f"{obj}: expected AVX2, FMA, and vzeroupper, got avx={c['avx']} fma={c['fma']} "
                    f"vzeroupper={c['vzeroupper']}"
                )
        elif "nnet_sse4_1" in obj:
            seen["sse4_1"] = True
            leaks = [
                f"{k}={s[k]}"
                for k in ("sse42", "aes", "bmi", "avx", "fma", "vnni_vex", "vnni_evex",
                          "avx512f_vl", "avx512bw", "avx512dq", "avx512", "vzeroupper")
                if c[k] > 0
            ]
            missing = [sym for sym in REQUIRED_RTCD_SYMBOLS["nnet_sse4_1"] if sym not in symbols[obj]]
            if leaks:
                status = "FAIL (ISA leak)"
                errors.append(f"{obj}: forbidden ISA in SSE4.1 TU: {', '.join(leaks)}")
            elif missing:
                status = "FAIL (missing symbols)"
                errors.append(f"{obj}: missing RTCD symbols {missing}")
            elif c["ssse3"] == 0 or c["sse41"] == 0:
                status = "FAIL (missing SSSE3/SSE4.1)"
                errors.append(f"{obj}: expected both SSSE3 and SSE4.1, got ssse3={c['ssse3']} sse41={c['sse41']}")
        else:
            leaks = [f"{k}={s[k]}" for k in baseline_forbidden if c[k] > 0]
            if leaks:
                status = "FAIL (ISA leak)"
                errors.append(f"{obj}: baseline/RTCD ISA leak: {', '.join(leaks)}")

        print(
            f"{obj:<24} {c['total']:>6} {c['sse41']:>4} {c['avx']:>5} {c['fma']:>4} "
            f"{c['vnni_vex']:>4} {c['vnni_evex']:>4} {c['avx512f_vl']:>4} {c['avx512bw']:>5} "
            f"{c['avx512dq']:>5} {c['vzeroupper']:>4} {sig:>12}  {status}"
        )

    for req in ("denoise", "nnet_default", "rtcd_x86", "sse4_1", "nnet_avx2", "pitch_avx2"):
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

    print(f"\nArchive K-hash: {khash}")
    if cache_dir:
        save_cache_entry(cache_dir, "check_isa", cache_key, {
            "arch": "x86_64",
            "expect_avx_vnni": expect_avx_vnni,
            "expect_avx512_vnni": expect_avx512_vnni,
            "khash": khash,
            "script_sha256": script_sha,
            "object_sigs": object_sigs,
        })
        print(f"[CACHE MISS] check_isa (K-hash={khash[:16]}, script={script_sha[:12]}) -> cached")
    print(
        "[PASS] check_isa: decoder self-test OK, 0 SIMD/BW/DQ/legacy-SSE leaks, "
        "RTCD symbols & vzeroupper verified across all objects."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify binary ISA purity of librnnoise.a")
    parser.add_argument("--objdump", default="objdump", help="Path to objdump executable")
    parser.add_argument("--archive", help="Path to librnnoise.a")
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), default="x86_64")
    parser.add_argument("--expect-avx-vnni", action="store_true")
    parser.add_argument("--expect-avx512-vnni", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Run decoder mutant self-test only")
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("RNNOISE_PROOF_CACHE", ""),
        help="Optional directory for incremental K-hash proof cache (env: RNNOISE_PROOF_CACHE)",
    )
    args = parser.parse_args()

    if args.self_test:
        rc = run_self_test()
        if rc == 0:
            print("[PASS] check_isa: raw-byte decoder self-test passed (18 cases).")
        return rc

    if not args.archive:
        parser.error("--archive is required unless --self-test is specified")

    if args.arch == "aarch64":
        return check_aarch64(args.objdump, args.archive, args.cache_dir)
    return check_x86_64(
        args.objdump,
        args.archive,
        args.expect_avx_vnni,
        args.expect_avx512_vnni,
        args.cache_dir,
    )


if __name__ == "__main__":
    sys.exit(main())
