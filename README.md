# rnnoise

Standalone CMake build of RNNoise 0.2 (`xiph/rnnoise` commit `70f1d256acd4b34a572f999a05c87bf00b67730d`, model `0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37`) with:

- **x86_64 Runtime CPU Detection (RTCD)** in `src/rtcd_x86.c`:
  - `arch=0`: Baseline (SSE2)
  - `arch=1`: SSE4.1 (`CPUID(1).ECX[19]`)
  - `arch=2`: AVX2 + FMA (`OSXSAVE`, `XCR0[2:1] == 0x6`, `FMA`, `AVX`, `AVX2`)
  - `arch=3`: AVX2 + FMA + AVX-VNNI (VEX `vpdpbusds`, `CPUID(7,1).EAX[4]`)
  - `arch=4`: AVX2 + FMA + AVX-512-VNNI (EVEX+VL `vpdpbusds`, `XCR0[7:5,2:1] == 0xE6`, `AVX512F`, `AVX512VL`, `AVX512_VNNI`)
  - Dispatches `compute_linear`, `compute_activation`, and `compute_conv2d` via cached RTCD bitmask.
- **ARM64 NEON**: automatically enabled on `aarch64` / `arm64` (Linux, macOS Apple Silicon, Android `arm64-v8a`, Windows ARM64) via `src/vec_neon.h`.
- **Fine pitch batching** in `src/pitch.c`: batches 4 lags through `xcorr_kernel` while preserving each sum's exact accumulation order.
- **5-layer SIMD validation** in `tests/` (inspired by `pg83/str`):
  1. `test_guard_pages.c`: `mmap` + `mprotect(PROT_NONE)` guard-page harness around both I/O buffers (right-aligned, left-aligned, unaligned offsets `+0/+4/+8/+12/+16/+28`, cross-aligned, in-place) and `DenoiseState` itself (`rnnoise_get_size()` + `rnnoise_init()`), with hardware `PROT_READ` input-page protection, `0xA5` intra-page canaries, and quiet-`NaN` output pre-poisoning.
  2. `test_diff_simd.c`: 720-frame multi-regime differential numerical validator across all host-supported backends (silence, impulses, sines, white noise, speech+noise, bursts, mid-stream `rnnoise_init` reset, subnormals/denormals, full-scale/overdrive), 4-thread determinism, `rnnoise_model_from_buffer()` / `rnnoise_model_from_filename()` robustness checks, and a full model weight certificate verifying 100% of `int8` weight pairs against the Z3 `<= 129` precondition.
  3. `check_isa.py`: raw-byte VEX/EVEX `objdump -d` binary ISA purity check verifying zero SSSE3/SSE4.1/SSE4.2/BMI/AVX2/FMA/VNNI/AVX-512 leaks, zero legacy SSE ops inside AVX TUs, `vzeroupper` emission, RTCD symbol completeness, per-object normalized ASM SHA-256 signatures, and built-in raw-byte decoder self-test (plus `--arch aarch64` NEON verification).
  4. `test_rtcd.c` + `bench_rnnoise.c`: cold-start thread-safe RTCD verification against `/proc/cpuinfo` and 3-round interleaved median micro-benchmark (`CLOCK_PROCESS_CPUTIME_ID`) with `--assert-speedup` regression gate.
  5. `verify_simd_z3.py`: formal SMT (Z3) equivalence, bounds, and termination proofs (`UNSAT`) for integer SIMD kernels (`SSE2 mm_dpbusds_epi32`, `SSSE3/AVX2 pmaddubsw` vs `VNNI vpdpbusds` under `u<=254` & pairwise bound `<=129`, `AVX2 vector_ps_to_epi8` lane-pack permute `0xD8`, `ARM64 NEON vdotprod` fallback vs `vdotq_s32`) and weight-parser invariants (`parse_record`, `find_idx_check`, 64-bit `mul_size_checked`), plus 7 mandatory mutant refutations (`SAT` counterexamples). Auto-enabled in `ctest` when Python `z3` is installed (`-DRNNOISE_REQUIRE_Z3=ON` to enforce).

## Benchmark (AMD Ryzen 9 5950X, 48 kHz, 10 ms frame)

Measured with `bench_rnnoise --assert-speedup` (200 warmup + 3000 frames = 30.0 s audio, Release):

| Compiler | Backend | us/frame | xRealtime | % of 1 core | Speedup vs C | Speedup vs SSE4.1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GCC 16.2.1 | C (SSE2) | 187.25 | 53.4x | 1.87% | 1.00x | n/a |
| GCC 16.2.1 | SSE4.1 | 125.32 | 79.8x | 1.25% | 1.49x | 1.00x |
| GCC 16.2.1 | AVX2+FMA | 90.05 | 111.0x | 0.90% | 2.08x | 1.39x |
| Clang 23.1.7 | C (SSE2) | 165.79 | 60.3x | 1.66% | 1.00x | n/a |
| Clang 23.1.7 | SSE4.1 | 107.32 | 93.2x | 1.07% | 1.54x | 1.00x |
| Clang 23.1.7 | AVX2+FMA | 81.18 | 123.2x | 0.81% | 2.04x | 1.32x |

## CMake FetchContent usage

```cmake
include(FetchContent)

FetchContent_Declare(
    rnnoise
    GIT_REPOSITORY https://github.com/interceo/rnnoise.git
    GIT_TAG        main
)
# Optional: point to a pre-extracted model directory to avoid downloading the 56 MB weights archive.
# set(RNNOISE_MODEL_DIR "/path/to/rnnoise_model/src" CACHE PATH "" FORCE)
FetchContent_MakeAvailable(rnnoise)

target_link_libraries(my_app PRIVATE rnnoise::rnnoise)
```

## Build and test

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 12
ctest --test-dir build --output-on-failure --verbose
./build/bench_rnnoise --assert-speedup

# ASan + UBSan build
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=clang -DRNNOISE_ENABLE_SANITIZERS=ON -DRNNOISE_BUILD_BENCH=OFF
cmake --build build-asan -j 12
ctest --test-dir build-asan --output-on-failure --verbose
```

## License

BSD-3-Clause (see `COPYING`).
