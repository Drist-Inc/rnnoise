#!/usr/bin/env python3
"""Layer 3: Binary ISA purity, RTCD symbol completeness, and K-hash checker for librnnoise.a.

Thin project adapter over the unified `simd_verify` package (auto-falls back to the
vendored zero-dependency copy in `tests/_vendor/simd-verify/src/simd_verify`).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

TESTS_DIR = pathlib.Path(__file__).resolve().parent
VENDOR_DIR = TESTS_DIR / "_vendor" / "simd-verify" / "src"
if str(VENDOR_DIR) not in sys.path:
    sys.path.append(str(VENDOR_DIR))

from simd_verify.cache import file_sha256, load_cache_entry, save_cache_entry  # noqa: E402
from simd_verify.isa import (  # noqa: E402
    PolicyError,
    audit_archive,
    compute_archive_khash,
    load_policy_toml,
    run_decoder_self_test,
)

POLICY_PATH = TESTS_DIR / "verify.toml"

__all__ = [
    "compute_archive_khash",
    "file_sha256",
    "load_cache_entry",
    "save_cache_entry",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify binary ISA purity of librnnoise.a")
    parser.add_argument("--objdump", default="objdump", help="Path to objdump executable")
    parser.add_argument("--archive", help="Path to librnnoise.a")
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), default="x86_64")
    parser.add_argument("--expect-avx-vnni", action="store_true")
    parser.add_argument("--expect-avx512-vnni", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Run decoder self-test only")
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("RNNOISE_PROOF_CACHE", ""),
        help="Optional directory for incremental K-hash proof cache (env: RNNOISE_PROOF_CACHE)",
    )
    args = parser.parse_args()

    if args.self_test:
        errs = run_decoder_self_test()
        if errs:
            for e in errs:
                sys.stderr.write(f"[FAIL] {e}\n")
            return 1
        print("[PASS] check_isa: raw-byte decoder self-test passed.")
        return 0

    if not args.archive:
        parser.error("--archive is required unless --self-test is specified")

    flags: list[str] = []
    if args.expect_avx_vnni:
        flags.append("expect_avx_vnni")
    if args.expect_avx512_vnni:
        flags.append("expect_avx512_vnni")

    try:
        policy = load_policy_toml(POLICY_PATH)
        res = audit_archive(
            args.archive,
            policy=policy,
            objdump=args.objdump,
            arch=args.arch,
            active_flags=flags,
            cache_dir=args.cache_dir,
            cache_prefix="check_isa",
            extra_cache_parts=(file_sha256(POLICY_PATH),),
        )
    except (OSError, ValueError, PolicyError) as exc:
        sys.stderr.write(f"[FAIL] {exc}\n")
        return 1

    if res.cache_hit:
        print(f"[CACHE HIT] check_isa (arch={res.arch}, K-hash={res.khash[:16]})")
        print("[PASS] check_isa: ISA purity & RTCD symbols verified (cached).")
        return 0

    if not res.ok:
        sys.stderr.write("[FAIL] ISA purity check failed:\n")
        for err in res.errors:
            sys.stderr.write(f"  - {err}\n")
        return 1

    print(f"Archive K-hash: {res.khash}")
    print(
        f"[PASS] check_isa: decoder self-test OK, {len(res.objects)} objects verified "
        f"(arch={res.arch}, 0 SIMD/BW/DQ/legacy-SSE leaks)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
