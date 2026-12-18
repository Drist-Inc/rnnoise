/* Layer 4b: RNNoise SIMD micro-benchmark (C vs SSE4.1 vs AVX2+FMA). */

#define _POSIX_C_SOURCE 200809L

#include "rnnoise.h"
#include "rnnoise_test_hooks.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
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

int main(void) {
    const int frame_size = rnnoise_get_frame_size();
    const int detected = rnnoise_test_get_detected_arch();

    float *audio = (float *)malloc((size_t)BENCH_FRAMES * (size_t)frame_size * sizeof(float));
    if (!audio) {
        fprintf(stderr, "Out of memory\n");
        return 1;
    }
    fill_bench_audio(audio, BENCH_FRAMES, frame_size);

    const char *names[3] = {"C (SSE2)", "SSE4.1", "AVX2+FMA"};
    double us_per_frame[3] = {0.0, 0.0, 0.0};
    volatile float sink = 0.0f;

    printf("RNNoise 0.2 SIMD micro-benchmark (%d warmup + %d frames = %.1f s audio @ 48 kHz)\n\n",
           WARMUP_FRAMES, BENCH_FRAMES, (double)BENCH_FRAMES * 0.01);
    printf("%-12s %12s %12s %12s %14s %18s\n",
           "Backend", "us/frame", "xRealtime", "% of 1 core", "Speedup vs C", "Speedup vs SSE4.1");
    printf("-------------------------------------------------------------------------------------\n");

    for (int arch = 0; arch <= detected && arch <= 2; ++arch) {
        float tmp = 0.0f;
        us_per_frame[arch] = bench_arch(arch, audio, frame_size, &tmp);
        sink += tmp;

        double us = us_per_frame[arch];
        double xrt = FRAME_DURATION_US / us;
        double core_pct = (us / FRAME_DURATION_US) * 100.0;
        double vs_c = us_per_frame[0] / us;

        if (arch >= 1 && us_per_frame[1] > 0.0) {
            double vs_sse = us_per_frame[1] / us;
            printf("%-12s %12.2f %11.1fx %11.2f%% %13.2fx %17.2fx\n",
                   names[arch], us, xrt, core_pct, vs_c, vs_sse);
        } else {
            printf("%-12s %12.2f %11.1fx %11.2f%% %13.2fx %18s\n",
                   names[arch], us, xrt, core_pct, vs_c, "n/a");
        }
    }

    (void)sink;
    rnnoise_test_set_arch_override(RNNOISE_ARCH_AUTO);
    free(audio);
    return 0;
}
