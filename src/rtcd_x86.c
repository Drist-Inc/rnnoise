/* Runtime CPU detection and SIMD dispatch for RNNoise on x86_64.
 *
 * Arch indices match OPUS_ARCHMASK (3) in src/cpu_support.h:
 *   0: baseline (SSE2 on x86_64)
 *   1: SSE4.1
 *   2: AVX2 + FMA (with OSXSAVE + XCR0 XMM/YMM verification)
 *   3: safe fallback to baseline
 */

#include "nnet.h"
#include "rnnoise.h"

#ifdef RNN_ENABLE_X86_RTCD

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif

static void rnn_cpuid_count(unsigned int leaf,
                            unsigned int subleaf,
                            unsigned int info[4]) {
#ifdef _MSC_VER
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, (int)leaf, (int)subleaf);
    info[0] = (unsigned int)regs[0];
    info[1] = (unsigned int)regs[1];
    info[2] = (unsigned int)regs[2];
    info[3] = (unsigned int)regs[3];
#else
    if (!__get_cpuid_count(leaf, subleaf, &info[0], &info[1], &info[2], &info[3])) {
        info[0] = 0;
        info[1] = 0;
        info[2] = 0;
        info[3] = 0;
    }
#endif
}

static unsigned long long rnn_xgetbv0(void) {
#ifdef _MSC_VER
    return _xgetbv(0);
#else
    unsigned int eax = 0;
    unsigned int edx = 0;
    /* Emit xgetbv directly so this TU compiles without -mxsave. */
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0"
                         : "=a"(eax), "=d"(edx)
                         : "c"(0));
    return ((unsigned long long)edx << 32) | (unsigned long long)eax;
#endif
}

static int rnn_detect_x86_arch(void) {
    unsigned int info[4] = {0, 0, 0, 0};
    unsigned int max_leaf = 0;
    unsigned int ecx1 = 0;
    int has_sse41 = 0;
    int has_fma = 0;
    int has_osxsave = 0;
    int has_avx = 0;

    rnn_cpuid_count(0, 0, info);
    max_leaf = info[0];
    if (max_leaf < 1) {
        return 0;
    }

    rnn_cpuid_count(1, 0, info);
    ecx1 = info[2];

    has_sse41 = (ecx1 & (1u << 19)) != 0;
    if (!has_sse41) {
        return 0;
    }

    has_fma = (ecx1 & (1u << 12)) != 0;
    has_osxsave = (ecx1 & (1u << 27)) != 0;
    has_avx = (ecx1 & (1u << 28)) != 0;

    if (has_fma && has_osxsave && has_avx && max_leaf >= 7) {
        /* Verify OS saves both XMM (bit 1) and YMM (bit 2) register state. */
        if ((rnn_xgetbv0() & 0x6ULL) == 0x6ULL) {
            rnn_cpuid_count(7, 0, info);
            if ((info[1] & (1u << 5)) != 0) {
                return 2;
            }
        }
    }

    return 1;
}

#ifdef RNNOISE_ENABLE_TEST_HOOKS
static volatile int g_rnnoise_arch_override = -1;

RNNOISE_EXPORT void rnnoise_test_set_arch_override(int arch) {
    if (arch >= 0 && arch <= 2) {
        g_rnnoise_arch_override = arch;
    } else {
        g_rnnoise_arch_override = -1;
    }
}

RNNOISE_EXPORT int rnnoise_test_get_detected_arch(void) {
    return rnn_detect_x86_arch();
}

RNNOISE_EXPORT int rnnoise_test_get_active_arch(void) {
    return rnn_select_arch();
}
#endif

int rnn_select_arch(void) {
#ifdef RNNOISE_ENABLE_TEST_HOOKS
    int override_arch = g_rnnoise_arch_override;
    if (override_arch >= 0) {
        return override_arch;
    }
#endif
    return rnn_detect_x86_arch();
}

void (*const RNN_COMPUTE_LINEAR_IMPL[OPUS_ARCHMASK + 1])(
    const LinearLayer *, float *, const float *) = {
    compute_linear_c,
    compute_linear_sse4_1,
    compute_linear_avx2,
    compute_linear_c,
};

void (*const RNN_COMPUTE_ACTIVATION_IMPL[OPUS_ARCHMASK + 1])(
    float *, const float *, int, int) = {
    compute_activation_c,
    compute_activation_sse4_1,
    compute_activation_avx2,
    compute_activation_c,
};

void (*const RNN_COMPUTE_CONV2D_IMPL[OPUS_ARCHMASK + 1])(
    const Conv2dLayer *, float *, float *, const float *, int, int, int) = {
    compute_conv2d_c,
    compute_conv2d_sse4_1,
    compute_conv2d_avx2,
    compute_conv2d_c,
};

#endif /* RNN_ENABLE_X86_RTCD */
