/* Layer 2: Differential numerical validator for RNNoise SIMD backends.
 *
 * Compares C (SSE2 baseline) vs SSE4.1 vs AVX2+FMA across 600 deterministic
 * 48 kHz frames spanning silence, impulses, multi-frequency sines, white noise,
 * speech-like harmonic signals + noise, abrupt bursts, and mid-stream state reset.
 */

#include "rnnoise.h"
#include "rnnoise_test_hooks.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NUM_FRAMES 600
#define RESET_FRAME 550
#define PI 3.14159265358979323846

typedef struct {
    double max_abs_diff;
    double rms_diff;
    double max_vad_diff;
    double snr_db;
} DiffMetrics;

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float rand_unit(uint32_t *state) {
    return ((float)(xorshift32(state) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
}

static void generate_corpus(float *frames, int num_frames, int frame_size) {
    uint32_t rng = 0xCAFEBABEu;
    for (int f = 0; f < num_frames; ++f) {
        float *buf = frames + (size_t)f * (size_t)frame_size;
        for (int i = 0; i < frame_size; ++i) {
            int n = f * frame_size + i;
            double t = (double)n / 48000.0;
            float s = 0.0f;

            if (f < 50) {
                /* Silence */
                s = 0.0f;
            } else if (f < 100) {
                /* Periodic impulses of varying amplitude */
                s = (i == (f % 64)) ? ((f % 2 == 0) ? 20000.0f : -12000.0f) : 0.0f;
            } else if (f < 150) {
                /* 100 Hz sine */
                s = (float)(12000.0 * sin(2.0 * PI * 100.0 * t));
            } else if (f < 200) {
                /* 440 Hz sine */
                s = (float)(12000.0 * sin(2.0 * PI * 440.0 * t));
            } else if (f < 250) {
                /* 3000 Hz sine */
                s = (float)(10000.0 * sin(2.0 * PI * 3000.0 * t));
            } else if (f < 300) {
                /* 12000 Hz sine */
                s = (float)(8000.0 * sin(2.0 * PI * 12000.0 * t));
            } else if (f < 400) {
                /* White noise */
                s = rand_unit(&rng) * 8000.0f;
            } else if (f < 500) {
                /* Speech-like modulated harmonic signal + background noise */
                double env = 0.5 + 0.5 * sin(2.0 * PI * 4.5 * t);
                double f0 = 150.0 + 30.0 * sin(2.0 * PI * 1.8 * t);
                double voice = 0.55 * sin(2.0 * PI * f0 * t)
                             + 0.30 * sin(2.0 * PI * 2.0 * f0 * t)
                             + 0.15 * sin(2.0 * PI * 3.0 * f0 * t)
                             + 0.10 * sin(2.0 * PI * 5.0 * f0 * t);
                s = (float)(env * 11000.0 * voice) + rand_unit(&rng) * 2200.0f;
            } else if (f < 550) {
                /* Abrupt transitions / bursts */
                if ((f % 10) < 3) {
                    s = (float)(16000.0 * sin(2.0 * PI * 620.0 * t)) + rand_unit(&rng) * 3500.0f;
                } else if ((f % 10) < 6) {
                    s = 0.0f;
                } else {
                    s = rand_unit(&rng) * 14000.0f;
                }
            } else {
                /* Post-reset speech + noise */
                double env = 0.6 + 0.4 * sin(2.0 * PI * 6.0 * t);
                double voice = 0.6 * sin(2.0 * PI * 185.0 * t)
                             + 0.3 * sin(2.0 * PI * 555.0 * t);
                s = (float)(env * 10000.0 * voice) + rand_unit(&rng) * 1800.0f;
            }
            buf[i] = s;
        }
    }
}

static int run_backend(int arch,
                       const char *name,
                       const float *in_frames,
                       float *out_frames,
                       float *out_vads,
                       int num_frames,
                       int frame_size) {
    rnnoise_test_set_arch_override(arch);
    DenoiseState *st = rnnoise_create(NULL);
    if (st == NULL) {
        fprintf(stderr, "[FAIL] rnnoise_create failed for %s\n", name);
        return 1;
    }

    for (int f = 0; f < num_frames; ++f) {
        if (f == RESET_FRAME) {
            if (rnnoise_init(st, NULL) != 0) {
                fprintf(stderr, "[FAIL] rnnoise_init reset failed for %s\n", name);
                rnnoise_destroy(st);
                return 1;
            }
        }
        const float *in_buf = in_frames + (size_t)f * (size_t)frame_size;
        float *out_buf = out_frames + (size_t)f * (size_t)frame_size;
        float vad = rnnoise_process_frame(st, out_buf, in_buf);
        if (!isfinite(vad) || vad < 0.0f || vad > 1.0f) {
            fprintf(stderr, "[FAIL] non-finite or out-of-range VAD=%f on %s frame %d\n",
                    vad, name, f);
            rnnoise_destroy(st);
            return 1;
        }
        out_vads[f] = vad;
        for (int i = 0; i < frame_size; ++i) {
            if (!isfinite(out_buf[i])) {
                fprintf(stderr, "[FAIL] non-finite sample on %s frame %d sample %d\n",
                        name, f, i);
                rnnoise_destroy(st);
                return 1;
            }
        }
    }

    rnnoise_destroy(st);
    return 0;
}

static DiffMetrics compare_outputs(const float *ref_out,
                                   const float *ref_vad,
                                   const float *cand_out,
                                   const float *cand_vad,
                                   int num_frames,
                                   int frame_size) {
    DiffMetrics m;
    m.max_abs_diff = 0.0;
    m.max_vad_diff = 0.0;

    double sum_sq_diff = 0.0;
    double sum_sq_ref = 0.0;
    const size_t total_samples = (size_t)num_frames * (size_t)frame_size;

    for (size_t i = 0; i < total_samples; ++i) {
        double r = (double)ref_out[i];
        double c = (double)cand_out[i];
        double d = fabs(r - c);
        if (d > m.max_abs_diff) {
            m.max_abs_diff = d;
        }
        sum_sq_diff += d * d;
        sum_sq_ref += r * r;
    }

    for (int f = 0; f < num_frames; ++f) {
        double vd = fabs((double)ref_vad[f] - (double)cand_vad[f]);
        if (vd > m.max_vad_diff) {
            m.max_vad_diff = vd;
        }
    }

    m.rms_diff = sqrt(sum_sq_diff / (double)total_samples);
    double rms_ref = sqrt(sum_sq_ref / (double)total_samples);
    if (m.rms_diff <= 1e-12) {
        m.snr_db = 200.0;
    } else {
        m.snr_db = 20.0 * log10(rms_ref / m.rms_diff);
    }
    return m;
}

int main(void) {
    const int frame_size = rnnoise_get_frame_size();
    const size_t total_samples = (size_t)NUM_FRAMES * (size_t)frame_size;
    const int detected = rnnoise_test_get_detected_arch();

    float *in_frames = (float *)malloc(total_samples * sizeof(float));
    float *out_c = (float *)malloc(total_samples * sizeof(float));
    float *out_sse = (float *)malloc(total_samples * sizeof(float));
    float *out_avx2 = (float *)malloc(total_samples * sizeof(float));
    float *vad_c = (float *)malloc(NUM_FRAMES * sizeof(float));
    float *vad_sse = (float *)malloc(NUM_FRAMES * sizeof(float));
    float *vad_avx2 = (float *)malloc(NUM_FRAMES * sizeof(float));

    if (!in_frames || !out_c || !out_sse || !out_avx2 || !vad_c || !vad_sse || !vad_avx2) {
        fprintf(stderr, "[FAIL] out of memory\n");
        return 1;
    }

    generate_corpus(in_frames, NUM_FRAMES, frame_size);

    if (run_backend(RNNOISE_ARCH_C, "c", in_frames, out_c, vad_c, NUM_FRAMES, frame_size) != 0) {
        return 1;
    }

    int failed = 0;

    /* Thresholds (float-S16 scale, full scale = 32768.0).
     *
     * SSE4.1 uses the same scalar vector_ps_to_epi8() rounding as the C/SSE2
     * baseline, so SSE4.1 vs C is bit-exact (SNR = 200 dB).
     *
     * AVX2+FMA uses vectorized _mm256_cvtps_epi32() (round-to-nearest-even +
     * FMA) in vector_ps_to_epi8() instead of floor(0.5 + 127*x) (round-half-up),
     * plus FMA contraction in activations and GEMV. Occasional 1-LSB int8
     * quantization tie-breaks propagate through the recurrent GRU state,
     * yielding ~52 dB signal-to-difference ratio (~5.3 LSB RMS out of 32768,
     * i.e. -76 dBFS) while catching any real SIMD lane/sign/matmul defect.
     */
    const double SSE_MAX_ABS_LIMIT = 1e-2;
    const double SSE_RMS_DIFF_LIMIT = 1e-3;
    const double SSE_MAX_VAD_LIMIT = 1e-5;
    const double SSE_MIN_SNR_DB = 120.0;

    const double AVX2_MAX_ABS_LIMIT = 150.0;   /* < 0.46% of S16 full scale */
    const double AVX2_RMS_DIFF_LIMIT = 10.0;   /* < 0.031% of S16 full scale (-70 dBFS) */
    const double AVX2_MAX_VAD_LIMIT = 0.03;    /* < 3% VAD probability delta */
    const double AVX2_MIN_SNR_DB = 45.0;       /* > 45 dB signal-to-difference ratio */

    if (detected >= RNNOISE_ARCH_SSE4_1) {
        if (run_backend(RNNOISE_ARCH_SSE4_1, "sse4_1", in_frames, out_sse, vad_sse,
                        NUM_FRAMES, frame_size) != 0) {
            return 1;
        }
        DiffMetrics m = compare_outputs(out_c, vad_c, out_sse, vad_sse, NUM_FRAMES, frame_size);
        printf("SSE4.1 vs C: max_abs_diff=%.6e (S16) rms_diff=%.6e max_vad_diff=%.6e SNR=%.2f dB\n",
               m.max_abs_diff, m.rms_diff, m.max_vad_diff, m.snr_db);
        if (m.max_abs_diff > SSE_MAX_ABS_LIMIT || m.rms_diff > SSE_RMS_DIFF_LIMIT ||
            m.max_vad_diff > SSE_MAX_VAD_LIMIT || m.snr_db < SSE_MIN_SNR_DB) {
            fprintf(stderr, "[FAIL] SSE4.1 vs C exceeded numerical tolerance!\n");
            failed = 1;
        }
    }

    if (detected >= RNNOISE_ARCH_AVX2) {
        if (run_backend(RNNOISE_ARCH_AVX2, "avx2", in_frames, out_avx2, vad_avx2,
                        NUM_FRAMES, frame_size) != 0) {
            return 1;
        }
        DiffMetrics m = compare_outputs(out_c, vad_c, out_avx2, vad_avx2, NUM_FRAMES, frame_size);
        printf("AVX2+FMA vs C: max_abs_diff=%.6e (S16) rms_diff=%.6e max_vad_diff=%.6e SNR=%.2f dB\n",
               m.max_abs_diff, m.rms_diff, m.max_vad_diff, m.snr_db);
        if (m.max_abs_diff > AVX2_MAX_ABS_LIMIT || m.rms_diff > AVX2_RMS_DIFF_LIMIT ||
            m.max_vad_diff > AVX2_MAX_VAD_LIMIT || m.snr_db < AVX2_MIN_SNR_DB) {
            fprintf(stderr, "[FAIL] AVX2+FMA vs C exceeded numerical tolerance!\n");
            failed = 1;
        }

        DiffMetrics m2 = compare_outputs(out_sse, vad_sse, out_avx2, vad_avx2, NUM_FRAMES, frame_size);
        printf("AVX2+FMA vs SSE4.1: max_abs_diff=%.6e (S16) rms_diff=%.6e max_vad_diff=%.6e SNR=%.2f dB\n",
               m2.max_abs_diff, m2.rms_diff, m2.max_vad_diff, m2.snr_db);
        if (m2.max_abs_diff > AVX2_MAX_ABS_LIMIT || m2.rms_diff > AVX2_RMS_DIFF_LIMIT ||
            m2.max_vad_diff > AVX2_MAX_VAD_LIMIT || m2.snr_db < AVX2_MIN_SNR_DB) {
            fprintf(stderr, "[FAIL] AVX2+FMA vs SSE4.1 exceeded numerical tolerance!\n");
            failed = 1;
        }
    }

    rnnoise_test_set_arch_override(RNNOISE_ARCH_AUTO);
    free(in_frames);
    free(out_c);
    free(out_sse);
    free(out_avx2);
    free(vad_c);
    free(vad_sse);
    free(vad_avx2);

    if (failed) {
        return 1;
    }

    printf("[PASS] test_diff_simd: %d frames validated across all available backends (0 NaN/Inf)\n",
           NUM_FRAMES);
    return 0;
}
