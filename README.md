# rnnoise

Standalone CMake build of RNNoise 0.2 (`xiph/rnnoise` commit `70f1d256acd4b34a572f999a05c87bf00b67730d`, model `0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37`) with:

- **x86_64 Runtime CPU Detection (RTCD)** in `src/rtcd_x86.c`:
  - `arch=0`: Baseline (SSE2)
  - `arch=1`: SSE4.1 (`CPUID(1).ECX[19]`)
  - `arch=2`: AVX2 + FMA (`OSXSAVE`, `XCR0[2:1] == 0x6`, `FMA`, `AVX`, `AVX2`)
  - `arch=3`: AVX2 + FMA + AVX-VNNI (VEX `vpdpbusds`, `CPUID(7,1).EAX[4]`)
  - `arch=4`: AVX2 + FMA + AVX-512-VNNI (EVEX+VL `vpdpbusds`, `XCR0[7:5,2:1] == 0xE6`, `AVX512F`, `AVX512VL`, `AVX512_VNNI`)
  - Dispatches `compute_linear`, `compute_activation`, and `compute_conv2d` via cached RTCD bitmask.
- **ARM64 NEON** is automatic on Linux, macOS Apple Silicon, Android `arm64-v8a` and Windows ARM64. On Linux and Android with toolchain support, `rnnoise_init` checks `HWCAP_ASIMDDP` and selects the dot product kernel or baseline NEON. Apple Silicon builds with `__ARM_FEATURE_DOTPROD` use the kernel directly. Each 16-byte input load feeds eight lane-indexed `SDOT` instructions.
- **960-point FFT & feature DSP** in `src/kiss_fft.c` and `src/denoise.c`: fixed strides for the five butterfly stages of `rnn_kfft`, combined 2-real-in-1-complex forward FFT (`X` and pitch `P` in a single 960-point transform), fused single-pass band energy/correlation accumulation, and contiguous-stride DCT.
- **Pitch search** batches 48 coarse lags on AVX2 and both VNNI backends, with 24-lag portable batches and 4-lag fine search. The AVX2 kernel keeps the SSE2 rounding and accumulation order.
- **64-byte cache-line alignment**: compiled model weight tables (`src/rnnoise_data_aligned.c`) and stack activation buffers are 64-byte aligned to eliminate cache-line split loads across GCC, Clang, and MSVC.
- **5-layer SIMD validation** in `tests/` (inspired by `pg83/str`):
  1. `test_guard_pages.c`: `mmap` + `mprotect(PROT_NONE)` guard-page harness around both I/O buffers (right-aligned, left-aligned, unaligned offsets `+0/+4/+8/+12/+16/+28`, cross-aligned, in-place) and `DenoiseState` itself (`rnnoise_get_size()` + `rnnoise_init()`), with hardware `PROT_READ` input-page protection, `0xA5` intra-page canaries, quiet-`NaN` output pre-poisoning, 64-byte model weight cache-line alignment verification, and 504 direct kernel-level guard-page cases (`sgemv`, `cgemv8x4`, `sparse_cgemv8x4`) across tail and unaligned layouts.
  2. `test_diff_simd.c` checks the fixed FFT bit for bit against generic dispatch and pitch correlations against scalar dot products. It compares all host-supported backends on 720 frames (silence, impulses, sines, noise, speech, bursts, a mid-stream reset, subnormals and overdrive), checks 4-thread determinism and model loading, and verifies all `int8` weight pairs against the Z3 `<= 129` precondition. ARM64 runtime dispatch must produce bit-identical audio and VAD on both paths. Unsanitized Linux tests wrap heap allocation and free calls during every `rnnoise_process_frame`, including the first frame after initialization.
  3. `check_isa.py`: raw-byte VEX/EVEX `objdump -d` binary ISA purity check distinguishing `AVX-512F/VL`, `AVX-512BW`, `AVX-512DQ`, and EVEX vs VEX `VNNI`, verifying zero SSSE3/SSE4.1/SSE4.2/BMI/AVX2/FMA/VNNI/AVX-512BW/AVX-512DQ leaks, zero legacy SSE ops inside AVX TUs, `vzeroupper` emission, RTCD symbol completeness, normalized SHA-256 ASM signatures (`K-hash`), built-in 18-case raw-byte decoder self-test, and incremental `RNNOISE_PROOF_CACHE` caching (plus `--arch aarch64` NEON verification).
  4. `test_rtcd.c` + `bench_rnnoise.c`: cold-start thread-safe RTCD verification against `/proc/cpuinfo` and 3-round interleaved median micro-benchmark (`CLOCK_PROCESS_CPUTIME_ID`) with `--assert-speedup` regression gate.
  5. `verify_simd_z3.py`: formal SMT (Z3) equivalence, bounds, `#UD`-freedom, and termination proofs (`UNSAT`) for integer SIMD kernels (`SSE2 mm_dpbusds_epi32`, `SSSE3/AVX2 pmaddubsw` vs `VNNI vpdpbusds` under `u<=254` & pairwise bound `<=129`, `AVX2 vector_ps_to_epi8` lane-pack permute `0xD8`, `AVX-512 vpmovusdb` unsigned saturation, 4-accumulator `vpdpbusds` tree reduction, `ARM64 NEON vdotprod` fallback vs `vdotq_s32`), x86_64 RTCD `CPUID`/`XCR0` `#UD`-freedom (`src/rtcd_x86.c`), and weight-parser invariants (`parse_record`, `find_idx_check`, 64-bit `mul_size_checked`), plus 12 mandatory mutant refutations (`SAT` counterexamples) and incremental `K-hash` proof caching (`--cache-dir` / `RNNOISE_PROOF_CACHE`). Auto-enabled in `ctest` when Python `z3` is installed (`-DRNNOISE_REQUIRE_Z3=ON` to enforce).

## Benchmark: upstream `xiph/rnnoise` vs this fork

Measured with `tests/bench_rnnoise.c` (Linux Release builds, 48 kHz, 10 ms frame = 480 samples,
200 warmup frames + 3,000 timed frames = 30.0 s audio) comparing verbatim upstream `xiph/rnnoise`
(`70f1d256`) against this fork on the same machine, compiler, and model (`0a8755f8`).

### AMD Ryzen 9 7900X (Zen 4, AVX-512-VNNI + AVX2)

| Compiler | Backend | Upstream (`70f1d256`) | This fork | Speedup vs upstream | xRealtime (fork) |
| --- | --- | ---: | ---: | ---: | ---: |
| GCC 16.2 | C (SSE2) | 133.60 us | 110.04 us | 1.21x (-17.6%) | 90.9x |
| GCC 16.2 | SSE4.1 | 82.77 us | 69.17 us | 1.20x (-16.4%) | 144.6x |
| GCC 16.2 | AVX2+FMA | 63.13 us | 46.48 us | 1.36x (-26.4%) | 215.2x |
| GCC 16.2 | AVX512-VNNI | n/a (best: 63.13 us) | **46.03 us** | **1.37x (-27.1%)** | **217.2x** |
| Clang 21.1 | C (SSE2) | 125.52 us | 107.98 us | 1.16x (-14.0%) | 92.6x |
| Clang 21.1 | SSE4.1 | 80.39 us | 64.66 us | 1.24x (-19.6%) | 154.7x |
| Clang 21.1 | AVX2+FMA | 61.41 us | 44.13 us | 1.39x (-28.1%) | 226.6x |
| Clang 21.1 | AVX512-VNNI | n/a (best: 61.41 us) | **42.99 us** | **1.43x (-30.0%)** | **232.6x** |

Note: the seven `int8` RNN layers stream 2.80 MB of weights per frame from L3 cache. On Zen 4
single-core L3 read bandwidth (~135 GB/s), `cgemv8x4` saturates the ~20-21 us L3 ceiling on
`AVX512-VNNI`, while L1/L2-resident float layers (`conv1`, `dense_out`, `vad_dense`) scale with
4-accumulator AVX2/AVX-512 FMAs.

### AMD Ryzen 9 5950X (Zen 3, AVX2, no AVX-512)

| Compiler | Backend | Upstream (`70f1d256`) | This fork | Speedup vs upstream | xRealtime (fork) |
| --- | --- | ---: | ---: | ---: | ---: |
| GCC 16.2 | C (SSE2) | 172.73 us | 135.92 us | 1.27x (-21.3%) | 73.6x |
| GCC 16.2 | SSE4.1 | 104.43 us | 87.58 us | 1.19x (-16.1%) | 114.2x |
| GCC 16.2 | AVX2+FMA | 81.79 us | **61.85 us** | **1.32x (-24.4%)** | **161.7x** |
| Clang 23.1 | C (SSE2) | 149.53 us | 134.87 us | 1.11x (-9.8%) | 74.1x |
| Clang 23.1 | SSE4.1 | 106.80 us | 84.13 us | 1.27x (-21.2%) | 118.9x |
| Clang 23.1 | AVX2+FMA | 79.17 us | **61.16 us** | **1.29x (-22.7%)** | **163.5x** |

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
