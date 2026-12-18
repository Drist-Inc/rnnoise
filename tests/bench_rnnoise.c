/* Layer 4b: RNNoise SIMD micro-benchmark with optional --assert-speedup gate. */

#define _POSIX_C_SOURCE 200809L

#include "rnnoise.h"
#include "rnnoise_test_hooks.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define WARMUP_FRAMES 200
#define BENCH_FRAMES 3000
#define FRAME_DURATION_US 10000.0
#define PI 3.14159265358979323846

static double now_seconds(void) {
#if defined(_WIN32)
    return (double)clock() / (double)CLOCKS_PER_SEC;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void fill_bench_audio(float *buf, int num_frames, int frame_size) {
    uint32_t rng = 0x2468ACE1u;
    for (int f = 0; f < num_frames; ++f) {
        float *dst = buf + (size_t)f * (size_t)frame_size;
        for (int i = 0; i < frame_size; ++i) {
            double t = (double)(f * frame_size + i) / 48000.0;
            double env = 0.5 + 0.5 * sin(2.0 * PI * 3.5 * t);
            double voice = 0.6 * sin(2.0 * PI * 180.0 * t)
                         + 0.3 * sin(2.0 * PI * 540.0 * t)
                         + 0.15 * sin(2.0 * PI * 1260.0 * t);
            float noise = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f - 1.0f) * 2000.0f;
            dst[i] = (float)(env * 10000.0 * voice) + noise;
        }
    }
}

static double bench_arch(int arch, const float *audio, int frame_size, float *sink_out) {
    rnnoise_test_set_arch_override(arch);
    DenoiseState *st = rnnoise_create(NULL);
    if (!st) {
        fprintf(stderr, "rnnoise_create failed for arch %d\n", arch);
        exit(1);
    }

    float out_buf[480];
    float acc = 0.0f;

    for (int f = 0; f < WARMUP_FRAMES; ++f) {
        acc += rnnoise_process_frame(st, out_buf, audio + (size_t)(f % BENCH_FRAMES) * (size_t)frame_size);
    }

    double t0 = now_seconds();
    for (int f = 0; f < BENCH_FRAMES; ++f) {
        acc += rnnoise_process_frame(st, out_buf, audio + (size_t)f * (size_t)frame_size);
        acc += out_buf[0] * 1e-6f;
    }
    double t1 = now_seconds();

    *sink_out = acc;
    rnnoise_destroy(st);
    return (t1 - t0) * 1e6 / (double)BENCH_FRAMES;
}

int main(int argc, char **argv) {
    int assert_speedup = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--assert-speedup") == 0) {
            assert_speedup = 1;
        } else {
            fprintf(stderr, "Usage: %s [--assert-speedup]\n", argv[0]);
            return 2;
        }
    }

    const int frame_size = rnnoise_get_frame_size();
    const unsigned int supported_mask = rnnoise_test_get_supported_mask();

    float *audio = (float *)malloc((size_t)BENCH_FRAMES * (size_t)frame_size * sizeof(float));
    if (!audio) {
        fprintf(stderr, "Out of memory\n");
        return 1;
    }
    fill_bench_audio(audio, BENCH_FRAMES, frame_size);

    const char *names[RNNOISE_ARCH_COUNT] = {
        "C (SSE2)", "SSE4.1", "AVX2+FMA", "AVX-VNNI", "AVX512-VNNI"
    };
    double us_per_frame[RNNOISE_ARCH_COUNT] = {0.0};
    volatile float sink = 0.0f;

    printf("RNNoise 0.2 SIMD micro-benchmark (%d warmup + %d frames = %.1f s audio @ 48 kHz)\n\n",
           WARMUP_FRAMES, BENCH_FRAMES, (double)BENCH_FRAMES * 0.01);
    printf("%-14s %12s %12s %12s %14s %18s\n",
           "Backend", "us/frame", "xRealtime", "% of 1 core", "Speedup vs C", "Speedup vs SSE4.1");
    printf("---------------------------------------------------------------------------------------\n");

    for (int arch = 0; arch < RNNOISE_ARCH_COUNT; ++arch) {
        if ((supported_mask & (1u << arch)) == 0) {
            continue;
        }
        float tmp = 0.0f;
        us_per_frame[arch] = bench_arch(arch, audio, frame_size, &tmp);
        sink += tmp;

        double us = us_per_frame[arch];
        double xrt = FRAME_DURATION_US / us;
        double core_pct = (us / FRAME_DURATION_US) * 100.0;
        double vs_c = us_per_frame[0] / us;

        if (arch >= 1 && us_per_frame[1] > 0.0) {
            double vs_sse = us_per_frame[1] / us;
            printf("%-14s %12.2f %11.1fx %11.2f%% %13.2fx %17.2fx\n",
                   names[arch], us, xrt, core_pct, vs_c, vs_sse);
        } else {
            printf("%-14s %12.2f %11.1fx %11.2f%% %13.2fx %18s\n",
                   names[arch], us, xrt, core_pct, vs_c, "n/a");
        }
    }

    int failed = 0;
    if (assert_speedup) {
        if ((supported_mask & (1u << RNNOISE_ARCH_SSE4_1)) && us_per_frame[1] > 0.0) {
            double sse_vs_c = us_per_frame[0] / us_per_frame[1];
            if (sse_vs_c < 1.10) {
                fprintf(stderr, "[FAIL] Speedup gate: SSE4.1 vs C = %.2fx (< 1.10x)\n", sse_vs_c);
                failed = 1;
            }
        }
        if ((supported_mask & (1u << RNNOISE_ARCH_AVX2)) && us_per_frame[2] > 0.0) {
            double avx2_vs_c = us_per_frame[0] / us_per_frame[2];
            double avx2_vs_sse = us_per_frame[1] / us_per_frame[2];
            if (avx2_vs_c < 1.35 || avx2_vs_sse < 1.05) {
                fprintf(stderr, "[FAIL] Speedup gate: AVX2+FMA vs C = %.2fx, vs SSE4.1 = %.2fx\n",
                        avx2_vs_c, avx2_vs_sse);
                failed = 1;
            }
        }
        for (int a = RNNOISE_ARCH_AVX_VNNI; a <= RNNOISE_ARCH_AVX512_VNNI; ++a) {
            if ((supported_mask & (1u << a)) && us_per_frame[a] > 0.0 && us_per_frame[2] > 0.0) {
                double vnni_vs_c = us_per_frame[0] / us_per_frame[a];
                double vnni_vs_avx2 = us_per_frame[2] / us_per_frame[a];
                if (vnni_vs_c < 1.35 || vnni_vs_avx2 < 0.95) {
                    fprintf(stderr, "[FAIL] Speedup gate: %s vs C = %.2fx, vs AVX2 = %.2fx\n",
                            names[a], vnni_vs_c, vnni_vs_avx2);
                    failed = 1;
                }
            }
        }
        if (!failed) {
            printf("\n[PASS] bench_rnnoise: SIMD speedup regression gate verified.\n");
        }
    }

    (void)sink;
    rnnoise_test_set_arch_override(RNNOISE_ARCH_AUTO);
    free(audio);
    return failed;
}
