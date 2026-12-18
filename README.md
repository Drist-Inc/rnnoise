# rnnoise

Standalone CMake build of RNNoise 0.2 (`xiph/rnnoise` commit `70f1d256acd4b34a572f999a05c87bf00b67730d`, model `0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37`) with:

- **x86_64 Runtime CPU Detection (RTCD)** in `src/rtcd_x86.c`:
  - Baseline (SSE2), SSE4.1 (`CPUID(1).ECX[19]`), and AVX2+FMA (`OSXSAVE`, `xgetbv(0) & 0x6 == 0x6`, `FMA`, `AVX`, `AVX2`).
  - Dispatches `compute_linear`, `compute_activation`, and `compute_conv2d` to `*_sse4_1` and `*_avx2`.
- **ARM64 NEON**: automatically enabled on `aarch64` / `arm64` (Linux, macOS Apple Silicon, Android `arm64-v8a`, Windows ARM64) via `src/vec_neon.h`.
- **Fine pitch batching** in `src/pitch.c`: batches 4 lags through `xcorr_kernel` while preserving each sum's exact accumulation order.
- **4-layer SIMD validation** in `tests/`:
  1. `test_guard_pages.c`: `mmap` + `mprotect(PROT_NONE)` guard-page harness (right-aligned, left-aligned, unaligned offsets `+0/+4/+8/+12/+16/+28`, in-place).
  2. `test_diff_simd.c`: 600-frame multi-regime differential numerical validator (`C` vs `SSE4.1` vs `AVX2+FMA`, including mid-stream `rnnoise_init` reset).
  3. `check_isa.py`: `objdump -d` binary ISA purity check verifying zero SSE4.1/AVX2/FMA leaks outside their respective SIMD object files.
  4. `test_rtcd.c` + `bench_rnnoise.c`: RTCD verification and 3000-frame micro-benchmark.

## Benchmark (AMD Ryzen 9 5950X, 48 kHz, 10 ms frame)

Measured with `bench_rnnoise` (200 warmup + 3000 frames = 30.0 s audio, Release):

| Compiler | Backend | us/frame | xRealtime | % of 1 core | Speedup vs C | Speedup vs SSE4.1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GCC 16.2.1 | C (SSE2) | 187.25 | 53.4x | 1.87% | 1.00x | n/a |
| GCC 16.2.1 | SSE4.1 | 125.32 | 79.8x | 1.25% | 1.49x | 1.00x |
| GCC 16.2.1 | AVX2+FMA | 90.05 | 111.0x | 0.90% | 2.08x | 1.39x |
| Clang 23.1.7 | C (SSE2) | 163.35 | 61.2x | 1.63% | 1.00x | n/a |
| Clang 23.1.7 | SSE4.1 | 105.63 | 94.7x | 1.06% | 1.55x | 1.00x |
| Clang 23.1.7 | AVX2+FMA | 81.32 | 123.0x | 0.81% | 2.01x | 1.30x |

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
./build/bench_rnnoise
```

## License

BSD-3-Clause (see `COPYING`).
