/* Layer 4a: Runtime CPU detection (RTCD), cold-start thread safety,
 * and backend dispatch verification. */

#include "rnnoise.h"
#include "rnnoise_test_hooks.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef RNN_HAVE_DOTPROD
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

#if defined(RNNOISE_HAVE_THREADS) && !defined(_WIN32)
#include <pthread.h>
#define USE_PTHREADS 1
#endif

#ifdef USE_PTHREADS
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int arrived;
    int target;
    int failed;
} ColdStartGate;

static void *cold_start_worker(void *arg) {
    ColdStartGate *g = (ColdStartGate *)arg;
    pthread_mutex_lock(&g->mu);
    g->arrived++;
    if (g->arrived >= g->target) {
        pthread_cond_broadcast(&g->cv);
    } else {
        while (g->arrived < g->target) {
            pthread_cond_wait(&g->cv, &g->mu);
        }
    }
    pthread_mutex_unlock(&g->mu);

    DenoiseState *st = rnnoise_create(NULL);
    if (!st) {
        pthread_mutex_lock(&g->mu);
        g->failed = 1;
        pthread_mutex_unlock(&g->mu);
        return NULL;
    }
    rnnoise_destroy(st);
    return NULL;
}

static int test_cold_start_thread_safety(void) {
    ColdStartGate gate;
    pthread_t threads[4];
    int created = 0;

    pthread_mutex_init(&gate.mu, NULL);
    pthread_cond_init(&gate.cv, NULL);
    gate.arrived = 0;
    gate.target = 4;
    gate.failed = 0;

    for (int i = 0; i < 4; ++i) {
        if (pthread_create(&threads[i], NULL, cold_start_worker, &gate) != 0) {
            pthread_mutex_lock(&gate.mu);
            gate.target = created;
            gate.failed = 1;
            pthread_cond_broadcast(&gate.cv);
            pthread_mutex_unlock(&gate.mu);
            break;
        }
        created++;
    }

    int join_err = 0;
    for (int i = 0; i < created; ++i) {
        if (pthread_join(threads[i], NULL) != 0) {
            join_err = 1;
        }
    }

    pthread_cond_destroy(&gate.cv);
    pthread_mutex_destroy(&gate.mu);

    if (gate.failed || join_err || created != 4) {
        fprintf(stderr, "[FAIL] Cold-start concurrent rnnoise_create() failed\n");
        return 1;
    }
    return 0;
}
#endif

#if defined(__linux__) && (defined(__x86_64__) || defined(_M_X64))
static int cpuinfo_has_flag(const char *flag) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) {
        return -1;
    }
    char line[4096];
    int found = 0;
    size_t flen = strlen(flag);
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "flags", 5) == 0) {
            const char *p = strchr(line, ':');
            if (!p) {
                continue;
            }
            p++;
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
                    p++;
                }
                if (!*p) {
                    break;
                }
                const char *start = p;
                while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
                    p++;
                }
                size_t len = (size_t)(p - start);
                if (len == flen && memcmp(start, flag, flen) == 0) {
                    found = 1;
                    break;
                }
            }
            break;
        }
    }
    fclose(f);
    return found;
}
#endif

static const char *arch_name(int arch) {
    static const char *names[RNNOISE_ARCH_COUNT] = RNNOISE_ARCH_NAMES;
    return arch >= 0 && arch < RNNOISE_ARCH_COUNT && names[arch] ? names[arch] : "UNKNOWN";
}

int main(void) {
#ifdef USE_PTHREADS
    /* Run BEFORE any single-threaded RTCD call so TSan catches cold-start races. */
    if (test_cold_start_thread_safety() != 0) {
        return 1;
    }
#endif

    int frame_size = rnnoise_get_frame_size();
    if (frame_size != 480) {
        fprintf(stderr, "[FAIL] Expected frame size 480, got %d\n", frame_size);
        return 1;
    }

    rnnoise_test_set_arch_override(RNNOISE_ARCH_AUTO);
    int detected = rnnoise_test_get_detected_arch();
    unsigned int supported_mask = rnnoise_test_get_supported_mask();
    unsigned int compiled_mask = rnnoise_test_get_compiled_mask();
    int active = rnnoise_test_get_active_arch();
    printf("Detected RTCD arch: %d (%s), supported_mask=0x%x, compiled_mask=0x%x\n",
           detected, arch_name(detected), supported_mask, compiled_mask);

#ifdef RNN_HAVE_DOTPROD
    int dotprod = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
    if (compiled_mask != 3u || supported_mask != (dotprod ? 3u : 1u) || detected != dotprod) {
        fprintf(stderr, "[FAIL] ARM dispatch disagrees with HWCAP_ASIMDDP=%d\n", dotprod);
        return 1;
    }
#endif

    if (detected != active) {
        fprintf(stderr, "[FAIL] active arch (%d) != detected arch (%d) in AUTO mode\n",
                active, detected);
        return 1;
    }

    if ((supported_mask & (1u << detected)) == 0) {
        fprintf(stderr, "[FAIL] detected arch %d not present in supported_mask=0x%x\n",
                detected, supported_mask);
        return 1;
    }

    if ((supported_mask & ~compiled_mask) != 0) {
        fprintf(stderr, "[FAIL] supported_mask=0x%x contains uncompiled arch bits (compiled=0x%x)\n",
                supported_mask, compiled_mask);
        return 1;
    }

    /* Verify unsupported overrides are rejected (fall back to AUTO). */
    for (int arch = 0; arch < RNNOISE_ARCH_COUNT; ++arch) {
        if ((supported_mask & (1u << arch)) == 0) {
            rnnoise_test_set_arch_override(arch);
            if (rnnoise_test_get_active_arch() != detected) {
                fprintf(stderr, "[FAIL] Unsupported arch override %d was not rejected\n", arch);
                return 1;
            }
        }
    }
    rnnoise_test_set_arch_override(RNNOISE_ARCH_AUTO);

#if defined(__linux__) && (defined(__x86_64__) || defined(_M_X64))
    int has_ssse3 = cpuinfo_has_flag("ssse3");
    int has_sse41 = cpuinfo_has_flag("sse4_1");
    int has_avx2 = cpuinfo_has_flag("avx2");
    int has_fma = cpuinfo_has_flag("fma");
    int has_avx_vnni = cpuinfo_has_flag("avx_vnni");
    int has_avx512f = cpuinfo_has_flag("avx512f");
    int has_avx512vl = cpuinfo_has_flag("avx512vl");
    int has_avx512_vnni = cpuinfo_has_flag("avx512_vnni");

    if (has_sse41 >= 0) {
        unsigned int expected_mask = (1u << RNNOISE_ARCH_C);
        if (has_ssse3 == 1 && has_sse41 == 1) {
            expected_mask |= (1u << RNNOISE_ARCH_SSE4_1);
            if (has_avx2 == 1 && has_fma == 1) {
                expected_mask |= (1u << RNNOISE_ARCH_AVX2);
                if (has_avx_vnni == 1 && (compiled_mask & (1u << RNNOISE_ARCH_AVX_VNNI))) {
                    expected_mask |= (1u << RNNOISE_ARCH_AVX_VNNI);
                }
                if (has_avx512f == 1 && has_avx512vl == 1 && has_avx512_vnni == 1 &&
                    (compiled_mask & (1u << RNNOISE_ARCH_AVX512_VNNI))) {
                    expected_mask |= (1u << RNNOISE_ARCH_AVX512_VNNI);
                }
            }
        }
        int expected_best = 0;
        for (int a = RNNOISE_ARCH_COUNT - 1; a >= 0; --a) {
            if (expected_mask & (1u << a)) {
                expected_best = a;
                break;
            }
        }
        if (supported_mask != expected_mask || detected != expected_best) {
            fprintf(stderr,
                    "[FAIL] RTCD mask=0x%x detected=%d (%s) != /proc/cpuinfo expected mask=0x%x best=%d (%s)\n",
                    supported_mask, detected, arch_name(detected),
                    expected_mask, expected_best, arch_name(expected_best));
            return 1;
        }
    }
#endif

    float in_buf[480];
    float out_buf[480];
    for (int i = 0; i < 480; ++i) {
        in_buf[i] = (float)(8000.0 * sin(2.0 * 3.14159265358979323846 * 300.0 * (double)i / 48000.0));
    }

    for (int arch = 0; arch < RNNOISE_ARCH_COUNT; ++arch) {
        if ((supported_mask & (1u << arch)) == 0) {
            continue;
        }
        rnnoise_test_set_arch_override(arch);
        if (rnnoise_test_get_active_arch() != arch) {
            fprintf(stderr, "[FAIL] Arch override %d did not take effect\n", arch);
            return 1;
        }
        DenoiseState *st = rnnoise_create(NULL);
        if (!st) {
            fprintf(stderr, "[FAIL] rnnoise_create failed for arch %d\n", arch);
            return 1;
        }
        float vad = -1.0f;
        for (int f = 0; f < 20; ++f) {
            vad = rnnoise_process_frame(st, out_buf, in_buf);
            if (!isfinite(vad) || vad < 0.0f || vad > 1.0f) {
                fprintf(stderr, "[FAIL] Invalid VAD=%f for arch %d frame %d\n", vad, arch, f);
                rnnoise_destroy(st);
                return 1;
            }
        }
        printf("  arch=%d (%s): last VAD=%.6f OK\n", arch, arch_name(arch), vad);
        rnnoise_destroy(st);
    }

    rnnoise_test_set_arch_override(RNNOISE_ARCH_AUTO);
    if (rnnoise_test_get_active_arch() != detected) {
        fprintf(stderr, "[FAIL] Restoring AUTO mode failed\n");
        return 1;
    }

#ifdef USE_PTHREADS
    printf("[PASS] test_rtcd: cold-start thread safety, RTCD mask, and overrides verified.\n");
#else
    printf("[PASS] test_rtcd: RTCD mask and overrides verified (threads disabled).\n");
#endif
    return 0;
}
