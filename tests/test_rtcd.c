/* Layer 4a: Runtime CPU detection (RTCD) and backend dispatch verification. */

#include "rnnoise.h"
#include "rnnoise_test_hooks.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
                while (*p == ' ' || *p == '\t') {
                    p++;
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
    switch (arch) {
    case RNNOISE_ARCH_C:
        return "C/SSE2";
    case RNNOISE_ARCH_SSE4_1:
        return "SSE4.1";
    case RNNOISE_ARCH_AVX2:
        return "AVX2+FMA";
    default:
        return "UNKNOWN";
    }
}

int main(void) {
    int frame_size = rnnoise_get_frame_size();
    if (frame_size != 480) {
        fprintf(stderr, "[FAIL] Expected frame size 480, got %d\n", frame_size);
        return 1;
    }

    rnnoise_test_set_arch_override(RNNOISE_ARCH_AUTO);
    int detected = rnnoise_test_get_detected_arch();
    int active = rnnoise_test_get_active_arch();
    printf("Detected RTCD arch: %d (%s)\n", detected, arch_name(detected));

    if (detected != active) {
        fprintf(stderr, "[FAIL] active arch (%d) != detected arch (%d) in AUTO mode\n",
                active, detected);
        return 1;
    }

#if defined(__linux__) && (defined(__x86_64__) || defined(_M_X64))
    int has_avx2 = cpuinfo_has_flag("avx2");
    int has_fma = cpuinfo_has_flag("fma");
    int has_sse41 = cpuinfo_has_flag("sse4_1");
    int expected = 0;
    if (has_sse41 == 1) {
        expected = 1;
        if (has_avx2 == 1 && has_fma == 1) {
            expected = 2;
        }
    }
    if (has_sse41 >= 0 && detected != expected) {
        fprintf(stderr, "[FAIL] RTCD detected=%d (%s) but /proc/cpuinfo expects %d (%s)\n",
                detected, arch_name(detected), expected, arch_name(expected));
        return 1;
    }
#endif

    float in_buf[480];
    float out_buf[480];
    for (int i = 0; i < 480; ++i) {
        in_buf[i] = (float)(8000.0 * sin(2.0 * 3.14159265358979323846 * 300.0 * (double)i / 48000.0));
    }

    for (int arch = 0; arch <= detected; ++arch) {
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

    printf("[PASS] test_rtcd: RTCD detection and backend overrides verified.\n");
    return 0;
}
