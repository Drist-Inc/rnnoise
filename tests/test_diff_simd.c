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
 * Also validates rnnoise_model_from_buffer() / rnnoise_model_from_filename()
 * error handling and multi-threaded concurrent DenoiseState execution.
 */

#include "rnnoise.h"
#include "rnnoise_test_hooks.h"
#include "../src/kiss_fft.h"
#include "../src/pitch.h"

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
#define EXPECTED_FRAME_SIZE 480
#define PI 3.14159265358979323846

#ifdef RNNOISE_WRAP_HEAP
/* Only the single-threaded corpus runner arms these linker wrappers. */
static volatile int in_frame;
static volatile unsigned heap_calls;
#define WRAP_HEAP(type, name, args, call) \
    type __real_##name args; \
    type __wrap_##name args { \
        if (in_frame) ++heap_calls; \
        return __real_##name call; \
    }
WRAP_HEAP(void *, malloc, (size_t n), (n))
WRAP_HEAP(void *, calloc, (size_t n, size_t s), (n, s))
WRAP_HEAP(void *, realloc, (void *p, size_t n), (p, n))
WRAP_HEAP(void *, aligned_alloc, (size_t a, size_t n), (a, n))
WRAP_HEAP(int, posix_memalign, (void **p, size_t a, size_t n), (p, a, n))
void __real_free(void *p);
void __wrap_free(void *p) {
    if (in_frame) ++heap_calls;
    __real_free(p);
}
#endif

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

static int test_fft(void) {
    /* Copy the plan to exercise the generic butterfly loop as the reference. */
    kiss_fft_state generic = rnn_kfft;
    kiss_fft_cpx ref[2 * EXPECTED_FRAME_SIZE], actual[2 * EXPECTED_FRAME_SIZE];
    uint32_t rng = 0xBA5E1234u;
    if (generic.nfft != 2 * EXPECTED_FRAME_SIZE) {
        fprintf(stderr, "[FAIL] Unexpected FFT size %d\n", generic.nfft);
        return 1;
    }
    for (int i = 0; i < generic.nfft; ++i) {
        ref[i].r = rand_unit(&rng);
        ref[i].i = rand_unit(&rng);
    }
    memcpy(actual, ref, sizeof(ref));
    rnn_fft_impl(&generic, ref);
    rnn_fft_impl(&rnn_kfft, actual);
    if (memcmp(ref, actual, sizeof(ref)) != 0) {
        fprintf(stderr, "[FAIL] Fixed FFT differs from the generic plan\n");
        return 1;
    }
    return 0;
}

static int test_pitch_xcorr(void) {
    enum { length = 240, max_lags = 147 };
    const int lags[] = {5, 23, 24, 25, 29, 47, 48, 49, 95, 96, 97, max_lags};
    float x[length], y[length + max_lags - 1], actual[max_lags];
    uint32_t rng = 0x13572468u;
    const int arch = rnnoise_test_get_detected_arch();
    /* Products are exact with or without FMA, but the sums can round. */
    for (int i = 0; i < length; ++i) x[i] = (int)(rand_unit(&rng) * 4096);
    for (int i = 0; i < length + max_lags - 1; ++i) y[i] = (int)(rand_unit(&rng) * 4096);
    for (size_t n = 0; n < sizeof(lags) / sizeof(lags[0]); ++n) {
        rnn_pitch_xcorr(x, y, actual, length, lags[n], arch);
        for (int i = 0; i < lags[n]; ++i) {
            if (actual[i] != celt_inner_prod(x, y + i, length)) {
                fprintf(stderr, "[FAIL] Pitch correlation differs at lag %d of %d\n", i, lags[n]);
                return 1;
            }
        }
    }
    /* Fractional products expose FMA contraction. Use the library baseline
     * because the test executable may inherit different floating-point flags. */
    if (arch >= RNNOISE_ARCH_AVX2) {
        float ref[max_lags];
        for (int i = 0; i < length; ++i) x[i] = rand_unit(&rng);
        for (int i = 0; i < length + max_lags - 1; ++i) y[i] = rand_unit(&rng);
        rnn_pitch_xcorr(x, y, ref, length, max_lags, RNNOISE_ARCH_C);
        rnn_pitch_xcorr(x, y, actual, length, max_lags, arch);
        if (memcmp(ref, actual, sizeof(ref))) {
            fprintf(stderr, "[FAIL] AVX2 pitch correlation changed rounding\n");
            return 1;
        }
    }
    return 0;
}

static void generate_corpus(float *frames, int num_frames, int frame_size) {
    uint32_t rng = 0xCAFEBABEu;
    double voice_phase = 0.0;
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
                /* Speech-like modulated harmonic signal (integrated phase) + noise */
                double env = 0.5 + 0.5 * sin(2.0 * PI * 4.5 * t);
                double f0 = 150.0 + 30.0 * sin(2.0 * PI * 1.8 * t);
                voice_phase += 2.0 * PI * f0 / 48000.0;
                double voice = 0.55 * sin(voice_phase)
                             + 0.30 * sin(2.0 * voice_phase)
                             + 0.15 * sin(3.0 * voice_phase)
                             + 0.10 * sin(5.0 * voice_phase);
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
                case 3: s = -1.0e-38f; break;
                default: s = 0.0f; break;
                }
            } else {
                /* Full-scale / clipping / overdrive */
                if ((f % 6) < 2) {
                    s = (i % 2 == 0) ? 32768.0f : -32768.0f;
                } else if ((f % 6) < 4) {
                    s = (i % 2 == 0) ? 65536.0f : -65536.0f;
                } else {
                    s = (i == (f % 32))
                        ? ((f % 2 == 0) ? 1000000.0f : -1000000.0f)
                        : rand_unit(&rng) * 32767.0f;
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
#ifdef RNNOISE_WRAP_HEAP
        in_frame = 1;
#endif
        float vad = rnnoise_process_frame(st, out_buf, in_buf);
#ifdef RNNOISE_WRAP_HEAP
        in_frame = 0;
        if (heap_calls) {
            fprintf(stderr, "[FAIL] %u heap calls on %s frame %d\n", heap_calls, name, f);
            rnnoise_destroy(st);
            return 1;
        }
#endif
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

    /* Null / non-positive buffer arguments must be rejected at API boundary. */
    RNNModel *m0 = rnnoise_model_from_buffer(NULL, 64);
    if (m0 != NULL) {
        rnnoise_model_free(m0);
        fprintf(stderr, "[FAIL] rnnoise_model_from_buffer accepted NULL buffer\n");
        return 1;
    }
    RNNModel *m1 = rnnoise_model_from_buffer(empty_buf, 0);
    if (m1 != NULL) {
        rnnoise_model_free(m1);
        fprintf(stderr, "[FAIL] rnnoise_model_from_buffer accepted zero-length buffer\n");
        return 1;
    }
    RNNModel *m1n = rnnoise_model_from_buffer(empty_buf, -1);
    if (m1n != NULL) {
        rnnoise_model_free(m1n);
        fprintf(stderr, "[FAIL] rnnoise_model_from_buffer accepted negative-length buffer\n");
        return 1;
    }

    /* Corrupt buffer with wrong magic must be rejected cleanly by rnnoise_create(). */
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

    /* Valid DNNw magic with wrong type (int8 instead of int) on weights_idx
     * must also be rejected cleanly (verifies type & schema validation). */
    {
        unsigned char crafted[128];
        memset(crafted, 0, sizeof(crafted));
        memcpy(crafted, "DNNw", 4);
        /* version=0, type=3 (int8), size=16, block_size=64, name="gru1_input_weights_idx" */
        int32_t hdr[4] = {0, 3, 16, 64};
        memcpy(crafted + 4, hdr, sizeof(hdr));
        memcpy(crafted + 20, "gru1_input_weights_idx", 23);
        RNNModel *mc = rnnoise_model_from_buffer(crafted, (int)sizeof(crafted));
        if (mc != NULL) {
            DenoiseState *stc = rnnoise_create(mc);
            if (stc != NULL) {
                rnnoise_destroy(stc);
                rnnoise_model_free(mc);
                fprintf(stderr, "[FAIL] rnnoise_create accepted incomplete/mistyped DNNw blob\n");
                return 1;
            }
            rnnoise_model_free(mc);
        }
    }

    RNNModel *m3 = rnnoise_model_from_filename(NULL);
    if (m3 != NULL) {
        rnnoise_model_free(m3);
        fprintf(stderr, "[FAIL] rnnoise_model_from_filename accepted NULL path\n");
        return 1;
    }
    RNNModel *m4 = rnnoise_model_from_filename("/nonexistent/rnnoise_model_does_not_exist.bin");
    if (m4 != NULL) {
        rnnoise_model_free(m4);
        fprintf(stderr, "[FAIL] rnnoise_model_from_filename succeeded on nonexistent path\n");
        return 1;
    }
    return 0;
}

#ifdef USE_PTHREADS
typedef struct {
    const float *in_frames;
    const float *ref_out;
    const float *ref_vad;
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
    float out_buf[EXPECTED_FRAME_SIZE];
    for (int f = 0; f < a->num_frames; ++f) {
        const float *in_p = a->in_frames + (size_t)f * (size_t)a->frame_size;
        const float *ref_p = a->ref_out + (size_t)f * (size_t)a->frame_size;
        float vad = rnnoise_process_frame(st, out_buf, in_p);
        if (!isfinite(vad) || vad < 0.0f || vad > 1.0f) {
            a->failed = 1;
            break;
        }
        if (memcmp(&vad, &a->ref_vad[f], sizeof(float)) != 0 ||
            memcmp(out_buf, ref_p, (size_t)a->frame_size * sizeof(float)) != 0) {
            a->failed = 1;
            break;
        }
    }
    rnnoise_destroy(st);
    return NULL;
}

static int test_multithreaded_determinism(const float *in_frames,
                                          int frame_size) {
    /* Use active speech + noise + burst slice (frames 400..549) with a fresh
     * single-threaded reference so workers match exact output AND VAD. */
    const int mt_start = 400;
    const int mt_frames = 150;
    const float *mt_in = in_frames + (size_t)mt_start * (size_t)frame_size;

    float *mt_ref_out = (float *)malloc((size_t)mt_frames * (size_t)frame_size * sizeof(float));
    float *mt_ref_vad = (float *)malloc((size_t)mt_frames * sizeof(float));
    if (!mt_ref_out || !mt_ref_vad) {
        free(mt_ref_out);
        free(mt_ref_vad);
        fprintf(stderr, "[FAIL] out of memory in multithread test\n");
        return 1;
    }

    int failed = 0;
    DenoiseState *ref_st = rnnoise_create(NULL);
    if (!ref_st) {
        free(mt_ref_out);
        free(mt_ref_vad);
        fprintf(stderr, "[FAIL] rnnoise_create failed for multithread reference\n");
        return 1;
    }
    for (int f = 0; f < mt_frames; ++f) {
        mt_ref_vad[f] = rnnoise_process_frame(
            ref_st,
            mt_ref_out + (size_t)f * (size_t)frame_size,
            mt_in + (size_t)f * (size_t)frame_size);
    }
    rnnoise_destroy(ref_st);

    pthread_t threads[4];
    ThreadCheckArgs args[4];
    int created = 0;
    for (int i = 0; i < 4; ++i) {
        args[i].in_frames = mt_in;
        args[i].ref_out = mt_ref_out;
        args[i].ref_vad = mt_ref_vad;
        args[i].num_frames = mt_frames;
        args[i].frame_size = frame_size;
        args[i].failed = 0;
        if (pthread_create(&threads[i], NULL, thread_check_worker, &args[i]) != 0) {
            fprintf(stderr, "[FAIL] pthread_create failed at thread %d\n", i);
            failed = 1;
            break;
        }
        created++;
    }
    for (int i = 0; i < created; ++i) {
        if (pthread_join(threads[i], NULL) != 0) {
            fprintf(stderr, "[FAIL] pthread_join failed at thread %d\n", i);
            failed = 1;
        }
        if (args[i].failed) {
            failed = 1;
        }
    }

    free(mt_ref_out);
    free(mt_ref_vad);

    if (failed) {
        fprintf(stderr, "[FAIL] Multi-threaded DenoiseState determinism check failed\n");
        return 1;
    }
    printf("Multi-thread determinism (4 threads x %d active frames, audio + VAD): bit-exact OK\n",
           mt_frames);
    return 0;
}
#endif

int main(void) {
    const int frame_size = rnnoise_get_frame_size();
    if (frame_size != EXPECTED_FRAME_SIZE) {
        fprintf(stderr, "[FAIL] Expected frame size %d, got %d\n", EXPECTED_FRAME_SIZE, frame_size);
        return 1;
    }
    if (test_fft() != 0 || test_pitch_xcorr() != 0) return 1;

    const size_t total_samples = (size_t)NUM_FRAMES * (size_t)frame_size;
    const unsigned int supported_mask = rnnoise_test_get_supported_mask();

    const char *names[RNNOISE_ARCH_COUNT] = RNNOISE_ARCH_NAMES;

    float *in_frames = (float *)malloc(total_samples * sizeof(float));
    float *outs[RNNOISE_ARCH_COUNT] = {NULL};
    float *vads[RNNOISE_ARCH_COUNT] = {NULL};
    int failed = 0;

    if (!in_frames) {
        fprintf(stderr, "[FAIL] out of memory\n");
        failed = 1;
        goto cleanup;
    }

    for (int a = 0; a < RNNOISE_ARCH_COUNT; ++a) {
        if (supported_mask & (1u << a)) {
            outs[a] = (float *)malloc(total_samples * sizeof(float));
            vads[a] = (float *)malloc(NUM_FRAMES * sizeof(float));
            if (!outs[a] || !vads[a]) {
                fprintf(stderr, "[FAIL] out of memory\n");
                failed = 1;
                goto cleanup;
            }
        }
    }

    generate_corpus(in_frames, NUM_FRAMES, frame_size);

    for (int a = 0; a < RNNOISE_ARCH_COUNT; ++a) {
        if ((supported_mask & (1u << a)) == 0) {
            continue;
        }
        if (run_backend(a, names[a], in_frames, outs[a], vads[a], NUM_FRAMES, frame_size) != 0) {
            failed = 1;
            goto cleanup;
        }
    }

    /* Thresholds (float-S16 scale, full scale = 32768.0). */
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
        printf("%s vs %s: max_abs_diff=%.6e (S16) rms_diff=%.6e max_vad_diff=%.6e SNR=%.2f dB\n",
               names[a], names[0], m.max_abs_diff, m.rms_diff, m.max_vad_diff, m.snr_db);

#if defined(__aarch64__) || defined(_M_ARM64)
        if (memcmp(outs[0], outs[a], total_samples * sizeof(float)) ||
            memcmp(vads[0], vads[a], NUM_FRAMES * sizeof(float))) {
            fprintf(stderr, "[FAIL] NEON and dotprod audio or VAD differ\n");
            failed = 1;
        }
#endif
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
            /* Pinned model satisfies the same-sign pairwise int8 bound
             * max(max(0,w0)+max(0,w1), max(0,-w0)+max(0,-w1)) <= 129
             * (129 * 254 = 32766 < 32767), so VNNI vpdpbusds matches AVX2. */
            DiffMetrics mv = compare_outputs(outs[RNNOISE_ARCH_AVX2], vads[RNNOISE_ARCH_AVX2],
                                             outs[a], vads[a], NUM_FRAMES, frame_size);
            printf("%s vs AVX2+FMA: max_abs_diff=%.6e rms_diff=%.6e max_vad_diff=%.6e SNR=%.2f dB\n",
                   names[a], mv.max_abs_diff, mv.rms_diff, mv.max_vad_diff, mv.snr_db);
            if (mv.max_abs_diff > SSE_MAX_ABS_LIMIT || mv.rms_diff > SSE_RMS_DIFF_LIMIT ||
                mv.max_vad_diff > SSE_MAX_VAD_LIMIT || mv.snr_db < SSE_MIN_SNR_DB) {
                fprintf(stderr, "[FAIL] %s vs AVX2+FMA diverged!\n", names[a]);
                failed = 1;
            }
        }
    }

    if (test_model_buffer_api() != 0) {
        failed = 1;
    }

    /* Certify that 100% of compiled model weights satisfy the Z3 pmaddubsw/vpdpbusds
     * pairwise same-sign bound (<= 129), index alignment, and finiteness preconditions. */
    {
        DenoiseState *cert_st = rnnoise_create(NULL);
        int max_pair_sum = -1;
        size_t int8_pairs = 0;
        if (!cert_st ||
            rnnoise_test_certify_model_weights(cert_st, &max_pair_sum, &int8_pairs) != 0 ||
            int8_pairs == 0) {
            fprintf(stderr, "[FAIL] Model weight certificate failed (max_pair_sum=%d, pairs=%zu)\n",
                    max_pair_sum, int8_pairs);
            failed = 1;
        } else {
            printf("Model weight certificate: %zu int8 weight pairs verified, max_pair_sum=%d (<= 129 Z3 precondition)\n",
                   int8_pairs, max_pair_sum);
        }
        rnnoise_destroy(cert_st);
    }

#ifdef USE_PTHREADS
    rnnoise_test_set_arch_override(RNNOISE_ARCH_AUTO);
    if (test_multithreaded_determinism(in_frames, frame_size) != 0) {
        failed = 1;
    }
#endif

cleanup:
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
