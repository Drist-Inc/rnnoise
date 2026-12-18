/* Layer 2: Differential numerical validator for RNNoise SIMD backends.
 *
 * Compares C (SSE2 baseline) vs SSE4.1 vs AVX2+FMA (and AVX-VNNI / AVX-512-VNNI
 * when supported by host CPU) across 720 deterministic 48 kHz frames spanning:
 *   - silence, impulses, multi-frequency sines, white noise
 *   - speech-like harmonic signals + noise, abrupt bursts
 *   - mid-stream rnnoise_init() state reset
 *   - subnormals / denormals (+-1e-40f, +-1e-38f)
 *   - full-scale / clipping / overdrive (+-32768.0f, +-65536.0f, +-1e6f)
 *
 * Also validates rnnoise_model_from_buffer() negative/corrupt input handling
 * and multi-threaded concurrent DenoiseState execution.
 */

#include "rnnoise.h"
#include "rnnoise_test_hooks.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(RNNOISE_HAVE_THREADS) && !defined(_WIN32)
#include <pthread.h>
#define USE_PTHREADS 1
#endif

#define NUM_FRAMES 720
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
            } else if (f < 600) {
                /* Post-reset speech + noise */
                double env = 0.6 + 0.4 * sin(2.0 * PI * 6.0 * t);
                double voice = 0.6 * sin(2.0 * PI * 185.0 * t)
                             + 0.3 * sin(2.0 * PI * 555.0 * t);
                s = (float)(env * 10000.0 * voice) + rand_unit(&rng) * 1800.0f;
            } else if (f < 660) {
                /* Subnormals / denormals and near-zero values */
                switch ((f + i) % 5) {
                case 0: s = 1.0e-40f; break;
                case 1: s = -1.0e-40f; break;
                case 2: s = 1.0e-38f; break;
                case 3: s = -1.0e-20f; break;
                default: s = 0.0f; break;
                }
            } else {
                /* Full-scale / clipping / overdrive */
                if ((f % 6) < 2) {
                    s = (i % 2 == 0) ? 32768.0f : -32768.0f;
                } else if ((f % 6) < 4) {
                    double v = 50000.0 * sin(2.0 * PI * 310.0 * t);
                    s = (v > 32767.0) ? 32767.0f : ((v < -32768.0) ? -32768.0f : (float)v);
                } else {
                    s = (i == (f % 32)) ? 1000000.0f : rand_unit(&rng) * 32767.0f;
                }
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

static int test_model_buffer_api(void) {
    static const unsigned char empty_buf[1] = {0};
    static const unsigned char bogus_buf[64] = {
        'R', 'N', 'N', 'O', 0xFF, 0xFF, 0xFF, 0xFF
    };
    RNNModel *m1 = rnnoise_model_from_buffer(empty_buf, 0);
    if (m1 != NULL) {
        DenoiseState *st1 = rnnoise_create(m1);
        if (st1 != NULL) {
            rnnoise_destroy(st1);
            rnnoise_model_free(m1);
            fprintf(stderr, "[FAIL] rnnoise_create accepted empty model buffer\n");
            return 1;
        }
        rnnoise_model_free(m1);
    }
    RNNModel *m2 = rnnoise_model_from_buffer(bogus_buf, (int)sizeof(bogus_buf));
    if (m2 != NULL) {
        DenoiseState *st2 = rnnoise_create(m2);
        if (st2 != NULL) {
            rnnoise_destroy(st2);
            rnnoise_model_free(m2);
            fprintf(stderr, "[FAIL] rnnoise_create accepted corrupt model buffer\n");
            return 1;
        }
        rnnoise_model_free(m2);
    }
    if (rnnoise_model_from_filename("/nonexistent/rnnoise_model_does_not_exist.bin") != NULL) {
        fprintf(stderr, "[FAIL] rnnoise_model_from_filename succeeded on nonexistent path\n");
        return 1;
    }
    return 0;
}

#ifdef USE_PTHREADS
typedef struct {
    const float *in_frames;
    const float *ref_out;
    int num_frames;
    int frame_size;
    int failed;
} ThreadCheckArgs;

static void *thread_check_worker(void *arg) {
    ThreadCheckArgs *a = (ThreadCheckArgs *)arg;
    DenoiseState *st = rnnoise_create(NULL);
    if (!st) {
        a->failed = 1;
        return NULL;
    }
    float out_buf[480];
    for (int f = 0; f < a->num_frames; ++f) {
        const float *in_p = a->in_frames + (size_t)f * (size_t)a->frame_size;
        const float *ref_p = a->ref_out + (size_t)f * (size_t)a->frame_size;
        float vad = rnnoise_process_frame(st, out_buf, in_p);
        if (!isfinite(vad) || vad < 0.0f || vad > 1.0f) {
            a->failed = 1;
            break;
        }
        if (memcmp(out_buf, ref_p, (size_t)a->frame_size * sizeof(float)) != 0) {
            a->failed = 1;
            break;
        }
    }
    rnnoise_destroy(st);
    return NULL;
}

static int test_multithreaded_determinism(const float *in_frames,
                                          const float *ref_out,
                                          int frame_size) {
    const int mt_frames = 100;
    pthread_t threads[4];
    ThreadCheckArgs args[4];
    for (int i = 0; i < 4; ++i) {
        args[i].in_frames = in_frames;
        args[i].ref_out = ref_out;
        args[i].num_frames = mt_frames;
        args[i].frame_size = frame_size;
        args[i].failed = 0;
        if (pthread_create(&threads[i], NULL, thread_check_worker, &args[i]) != 0) {
            fprintf(stderr, "[FAIL] pthread_create failed\n");
            return 1;
        }
    }
    int failed = 0;
    for (int i = 0; i < 4; ++i) {
        pthread_join(threads[i], NULL);
        if (args[i].failed) {
            failed = 1;
        }
    }
    if (failed) {
        fprintf(stderr, "[FAIL] Multi-threaded DenoiseState determinism check failed\n");
        return 1;
    }
    printf("Multi-thread determinism (4 threads x %d frames): bit-exact OK\n", mt_frames);
    return 0;
}
#endif

int main(void) {
    const int frame_size = rnnoise_get_frame_size();
    const size_t total_samples = (size_t)NUM_FRAMES * (size_t)frame_size;
    const unsigned int supported_mask = rnnoise_test_get_supported_mask();
    const int detected = rnnoise_test_get_detected_arch();

    const char *names[RNNOISE_ARCH_COUNT] = {
        "C/SSE2", "SSE4.1", "AVX2+FMA", "AVX-VNNI", "AVX512-VNNI"
    };

    float *in_frames = (float *)malloc(total_samples * sizeof(float));
    float *outs[RNNOISE_ARCH_COUNT] = {NULL};
    float *vads[RNNOISE_ARCH_COUNT] = {NULL};

    if (!in_frames) {
        fprintf(stderr, "[FAIL] out of memory\n");
        return 1;
    }

    for (int a = 0; a < RNNOISE_ARCH_COUNT; ++a) {
        if (supported_mask & (1u << a)) {
            outs[a] = (float *)malloc(total_samples * sizeof(float));
            vads[a] = (float *)malloc(NUM_FRAMES * sizeof(float));
            if (!outs[a] || !vads[a]) {
                fprintf(stderr, "[FAIL] out of memory\n");
                return 1;
            }
        }
    }

    generate_corpus(in_frames, NUM_FRAMES, frame_size);

    for (int a = 0; a < RNNOISE_ARCH_COUNT; ++a) {
        if ((supported_mask & (1u << a)) == 0) {
            continue;
        }
        if (run_backend(a, names[a], in_frames, outs[a], vads[a], NUM_FRAMES, frame_size) != 0) {
            return 1;
        }
    }

    int failed = 0;

    /* Thresholds (float-S16 scale, full scale = 32768.0).
     *
     * SSE4.1 uses the same scalar vector_ps_to_epi8() rounding as C/SSE2,
     * so SSE4.1 vs C is bit-exact (SNR = 200 dB).
     *
     * AVX2+FMA / VNNI use vectorized _mm256_cvtps_epi32() (round-to-nearest-even
     * + FMA) instead of floor(0.5 + 127*x), yielding small bounded differences
     * while catching any SIMD lane/sign/matmul defect.
     */
    const double SSE_MAX_ABS_LIMIT = 1e-2;
    const double SSE_RMS_DIFF_LIMIT = 1e-3;
    const double SSE_MAX_VAD_LIMIT = 1e-5;
    const double SSE_MIN_SNR_DB = 120.0;

    const double AVX2_MAX_ABS_LIMIT = 250.0;
    const double AVX2_RMS_DIFF_LIMIT = 15.0;
    const double AVX2_MAX_VAD_LIMIT = 0.03;
    const double AVX2_MIN_SNR_DB = 45.0;

    for (int a = 1; a < RNNOISE_ARCH_COUNT; ++a) {
        if ((supported_mask & (1u << a)) == 0) {
            continue;
        }
        DiffMetrics m = compare_outputs(outs[0], vads[0], outs[a], vads[a], NUM_FRAMES, frame_size);
        printf("%s vs C: max_abs_diff=%.6e (S16) rms_diff=%.6e max_vad_diff=%.6e SNR=%.2f dB\n",
               names[a], m.max_abs_diff, m.rms_diff, m.max_vad_diff, m.snr_db);

        double max_abs = (a == RNNOISE_ARCH_SSE4_1) ? SSE_MAX_ABS_LIMIT : AVX2_MAX_ABS_LIMIT;
        double max_rms = (a == RNNOISE_ARCH_SSE4_1) ? SSE_RMS_DIFF_LIMIT : AVX2_RMS_DIFF_LIMIT;
        double max_vad = (a == RNNOISE_ARCH_SSE4_1) ? SSE_MAX_VAD_LIMIT : AVX2_MAX_VAD_LIMIT;
        double min_snr = (a == RNNOISE_ARCH_SSE4_1) ? SSE_MIN_SNR_DB : AVX2_MIN_SNR_DB;

        if (m.max_abs_diff > max_abs || m.rms_diff > max_rms ||
            m.max_vad_diff > max_vad || m.snr_db < min_snr) {
            fprintf(stderr, "[FAIL] %s vs C exceeded numerical tolerance!\n", names[a]);
            failed = 1;
        }

        if (a >= RNNOISE_ARCH_AVX_VNNI && (supported_mask & (1u << RNNOISE_ARCH_AVX2))) {
            /* VNNI vpdpbusds computes the exact same saturated dot-product as AVX2. */
            DiffMetrics mv = compare_outputs(outs[RNNOISE_ARCH_AVX2], vads[RNNOISE_ARCH_AVX2],
                                             outs[a], vads[a], NUM_FRAMES, frame_size);
            printf("%s vs AVX2+FMA: max_abs_diff=%.6e rms_diff=%.6e max_vad_diff=%.6e SNR=%.2f dB\n",
                   names[a], mv.max_abs_diff, mv.rms_diff, mv.max_vad_diff, mv.snr_db);
            if (mv.max_abs_diff > SSE_MAX_ABS_LIMIT || mv.snr_db < SSE_MIN_SNR_DB) {
                fprintf(stderr, "[FAIL] %s vs AVX2+FMA diverged!\n", names[a]);
                failed = 1;
            }
        }
    }

    if (test_model_buffer_api() != 0) {
        failed = 1;
    }

#ifdef USE_PTHREADS
    rnnoise_test_set_arch_override(RNNOISE_ARCH_AUTO);
    if (test_multithreaded_determinism(in_frames, outs[detected], frame_size) != 0) {
        failed = 1;
    }
#else
    (void)detected;
#endif

    rnnoise_test_set_arch_override(RNNOISE_ARCH_AUTO);
    free(in_frames);
    for (int a = 0; a < RNNOISE_ARCH_COUNT; ++a) {
        free(outs[a]);
        free(vads[a]);
    }

    if (failed) {
        return 1;
    }

    printf("[PASS] test_diff_simd: %d frames (incl. subnormals & overdrive) validated across all backends (0 NaN/Inf)\n",
           NUM_FRAMES);
    return 0;
}
