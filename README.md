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
- **960-point FFT** in `src/kiss_fft.c` uses fixed strides for the five butterfly stages of `rnn_kfft`. Other plans retain generic dispatch.
- **Pitch search** in `src/pitch.c` batches 24 coarse lags and 4 fine lags, preserving the accumulation order of each sum.
- **5-layer SIMD validation** in `tests/` (inspired by `pg83/str`):
  1. `test_guard_pages.c`: `mmap` + `mprotect(PROT_NONE)` guard-page harness around both I/O buffers (right-aligned, left-aligned, unaligned offsets `+0/+4/+8/+12/+16/+28`, cross-aligned, in-place) and `DenoiseState` itself (`rnnoise_get_size()` + `rnnoise_init()`), with hardware `PROT_READ` input-page protection, `0xA5` intra-page canaries, quiet-`NaN` output pre-poisoning, 64-byte model weight cache-line alignment verification, and 504 direct kernel-level guard-page cases (`sgemv`, `cgemv8x4`, `sparse_cgemv8x4`) across tail and unaligned layouts.
  2. `test_diff_simd.c` checks the fixed FFT bit for bit against generic dispatch and pitch correlations against scalar dot products. It compares all host-supported backends on 720 frames (silence, impulses, sines, noise, speech, bursts, a mid-stream reset, subnormals and overdrive), checks 4-thread determinism and model loading, and verifies all `int8` weight pairs against the Z3 `<= 129` precondition.
  3. `check_isa.py`: raw-byte VEX/EVEX `objdump -d` binary ISA purity check verifying zero SSSE3/SSE4.1/SSE4.2/BMI/AVX2/FMA/VNNI/AVX-512 leaks, zero legacy SSE ops inside AVX TUs, `vzeroupper` emission, RTCD symbol completeness, per-object normalized ASM SHA-256 signatures, and built-in raw-byte decoder self-test (plus `--arch aarch64` NEON verification).
  4. `test_rtcd.c` + `bench_rnnoise.c`: cold-start thread-safe RTCD verification against `/proc/cpuinfo` and 3-round interleaved median micro-benchmark (`CLOCK_PROCESS_CPUTIME_ID`) with `--assert-speedup` regression gate.
  5. `verify_simd_z3.py`: formal SMT (Z3) equivalence, bounds, and termination proofs (`UNSAT`) for integer SIMD kernels (`SSE2 mm_dpbusds_epi32`, `SSSE3/AVX2 pmaddubsw` vs `VNNI vpdpbusds` under `u<=254` & pairwise bound `<=129`, `AVX2 vector_ps_to_epi8` lane-pack permute `0xD8`, `AVX-512 vpmovusdb` unsigned saturation, 4-accumulator `vpdpbusds` tree reduction, `ARM64 NEON vdotprod` fallback vs `vdotq_s32`) and weight-parser invariants (`parse_record`, `find_idx_check`, 64-bit `mul_size_checked`), plus 8 mandatory mutant refutations (`SAT` counterexamples). Auto-enabled in `ctest` when Python `z3` is installed (`-DRNNOISE_REQUIRE_Z3=ON` to enforce).

## Benchmark (AMD Ryzen 9 5950X, 48 kHz, 10 ms frame)

An external A/B harness timed `rnnoise_process_frame` in Linux Release builds on one pinned CPU.
Each entry is the median CPU time over 16 paired runs with balanced run order, 64 warmup frames
and 1,000 timed frames. Input was the first 10 seconds of WebRTC's `audio_short48.pcm` plus
Gaussian noise (standard deviation 800 in S16 units, NumPy `default_rng(42)`).

| Compiler | Backend | `50c22d0` (us/frame) | FFT + pitch (us/frame) | CPU time saved |
| --- | --- | ---: | ---: | ---: |
| GCC 16.2.1 | C (SSE2) | 196.26 | 179.17 | 8.7% |
| GCC 16.2.1 | SSE4.1 | 113.98 | 104.57 | 8.3% |
| GCC 16.2.1 | AVX2+FMA | 90.99 | 81.14 | 10.8% |
| Clang 23.1.7 | C (SSE2) | 168.50 | 161.35 | 4.2% |
| Clang 23.1.7 | SSE4.1 | 99.09 | 90.62 | 8.5% |
| Clang 23.1.7 | AVX2+FMA | 78.13 | 70.14 | 10.2% |

PCM and VAD matched `50c22d0` bit for bit over the 720-frame test corpus in both in-place
and separate-buffer runs for each compiler and backend above.

## CMake FetchContent usage

```cmake
include(FetchContent)

FetchContent_Declare(
    rnnoise
    GIT_REPOSITORY https://github.com/Drist-Inc/rnnoise.git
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
