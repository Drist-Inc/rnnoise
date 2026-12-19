/* Runtime CPU detection and SIMD dispatch for RNNoise on x86_64.
 *
 * Arch indices match OPUS_ARCHMASK (7) in src/cpu_support.h:
 *   0: baseline (SSE2 on x86_64)
 *   1: SSSE3 + SSE4.1
 *   2: AVX2 + FMA (with OSXSAVE + XCR0[2:1] == 0x6 verification)
 *   3: AVX2 + FMA + AVX-VNNI (VEX vpdpbusds, CPUID(7,1).EAX[4])
 *   4: AVX2 + FMA + AVX-512-VNNI (EVEX+VL vpdpbusds, XCR0[7:5,2:1] == 0xE6)
 *   5..7: safe fallback to baseline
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

#ifdef RNNOISE_ENABLE_TEST_HOOKS
static unsigned int rnn_compiled_x86_mask(void) {
    unsigned int mask = (1u << 0) | (1u << 1) | (1u << 2);
#ifdef RNN_HAVE_AVX_VNNI
    mask |= (1u << 3);
#endif
#ifdef RNN_HAVE_AVX512_VNNI
    mask |= (1u << 4);
#endif
    return mask;
}
#endif

/* Pure, lock-free CPU feature probe with zero mutable shared state
 * (called only during rnnoise_init(), never on the per-frame hot path). */
static unsigned int rnn_detect_x86_mask(void) {
    unsigned int mask = (1u << 0); /* SSE2 baseline always available on x86_64 */
    unsigned int info[4] = {0, 0, 0, 0};
    unsigned int max_leaf = 0;
    unsigned int ecx1 = 0;
    int has_ssse3 = 0;
    int has_sse41 = 0;
    int has_fma = 0;
    int has_osxsave = 0;
    int has_avx = 0;

    rnn_cpuid_count(0, 0, info);
    max_leaf = info[0];
    if (max_leaf < 1) {
        return mask;
    }

    rnn_cpuid_count(1, 0, info);
    ecx1 = info[2];

    /* nnet_sse4_1.c uses both SSSE3 (pmaddubsw) and SSE4.1 instructions. */
    has_ssse3 = (ecx1 & (1u << 9)) != 0;
    has_sse41 = (ecx1 & (1u << 19)) != 0;
    if (!has_ssse3 || !has_sse41) {
        return mask;
    }
    mask |= (1u << 1);

    has_fma = (ecx1 & (1u << 12)) != 0;
    has_osxsave = (ecx1 & (1u << 27)) != 0;
    has_avx = (ecx1 & (1u << 28)) != 0;

    if (has_fma && has_osxsave && has_avx && max_leaf >= 7) {
        unsigned long long xcr0 = rnn_xgetbv0();
        /* Verify OS saves both XMM (bit 1) and YMM (bit 2) register state. */
        if ((xcr0 & 0x6ULL) == 0x6ULL) {
            unsigned int leaf7[4] = {0, 0, 0, 0};
            rnn_cpuid_count(7, 0, leaf7);
            if ((leaf7[1] & (1u << 5)) != 0) {
                mask |= (1u << 2);

#ifdef RNN_HAVE_AVX_VNNI
                /* CPUID(EAX=7, ECX=1).EAX[4]: AVX-VNNI (VEX-encoded). */
                if (leaf7[0] >= 1) {
                    unsigned int leaf7_1[4] = {0, 0, 0, 0};
                    rnn_cpuid_count(7, 1, leaf7_1);
                    if ((leaf7_1[0] & (1u << 4)) != 0) {
                        mask |= (1u << 3);
                    }
                }
#endif

#ifdef RNN_HAVE_AVX512_VNNI
                /* Verify OS saves OPMASK (bit 5), ZMM_Hi256 (bit 6), Hi16_ZMM (bit 7). */
                if ((xcr0 & 0xE6ULL) == 0xE6ULL) {
                    int has_avx512f = (leaf7[1] & (1u << 16)) != 0;
                    int has_avx512vl = (leaf7[1] & (1u << 31)) != 0;
                    int has_avx512_vnni = (leaf7[2] & (1u << 11)) != 0;
                    if (has_avx512f && has_avx512vl && has_avx512_vnni) {
                        mask |= (1u << 4);
                    }
                }
#endif
            }
        }
    }

    return mask;
}

static int rnn_best_arch_from_mask(unsigned int mask) {
    if (mask & (1u << 4)) {
        return 4;
    }
    if (mask & (1u << 3)) {
        return 3;
    }
    if (mask & (1u << 2)) {
        return 2;
    }
    if (mask & (1u << 1)) {
        return 1;
    }
    return 0;
}

static int rnn_detect_x86_arch(void) {
    return rnn_best_arch_from_mask(rnn_detect_x86_mask());
}

#ifdef RNNOISE_ENABLE_TEST_HOOKS
#if defined(_MSC_VER)
static volatile long g_rnnoise_arch_override = -1;
#else
static int g_rnnoise_arch_override = -1;
#endif

static int rnn_load_override(void) {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&g_rnnoise_arch_override, __ATOMIC_RELAXED);
#elif defined(_MSC_VER)
    return (int)_InterlockedCompareExchange(&g_rnnoise_arch_override, 0, 0);
#else
    return g_rnnoise_arch_override;
#endif
}

static void rnn_store_override(int val) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&g_rnnoise_arch_override, val, __ATOMIC_RELAXED);
#elif defined(_MSC_VER)
    _InterlockedExchange(&g_rnnoise_arch_override, (long)val);
#else
    g_rnnoise_arch_override = val;
#endif
}

RNNOISE_EXPORT void rnnoise_test_set_arch_override(int arch) {
    if (arch >= 0 && arch <= 4 && (rnn_detect_x86_mask() & (1u << arch)) != 0) {
        rnn_store_override(arch);
    } else {
        rnn_store_override(-1);
    }
}

RNNOISE_EXPORT int rnnoise_test_get_detected_arch(void) {
    return rnn_detect_x86_arch();
}

RNNOISE_EXPORT unsigned int rnnoise_test_get_supported_mask(void) {
    return rnn_detect_x86_mask();
}

RNNOISE_EXPORT unsigned int rnnoise_test_get_compiled_mask(void) {
    return rnn_compiled_x86_mask();
}

RNNOISE_EXPORT int rnnoise_test_get_active_arch(void) {
    return rnn_select_arch();
}
#endif

int rnn_select_arch(void) {
#ifdef RNNOISE_ENABLE_TEST_HOOKS
    int override_arch = rnn_load_override();
    if (override_arch >= 0) {
        return override_arch;
    }
#endif
    return rnn_detect_x86_arch();
}

#ifdef RNN_HAVE_AVX_VNNI
#define RNN_LINEAR_AVX_VNNI     compute_linear_avx_vnni
#define RNN_ACTIVATION_AVX_VNNI compute_activation_avx_vnni
#define RNN_CONV2D_AVX_VNNI     compute_conv2d_avx_vnni
#else
#define RNN_LINEAR_AVX_VNNI     compute_linear_avx2
#define RNN_ACTIVATION_AVX_VNNI compute_activation_avx2
#define RNN_CONV2D_AVX_VNNI     compute_conv2d_avx2
#endif

#ifdef RNN_HAVE_AVX512_VNNI
#define RNN_LINEAR_AVX512_VNNI     compute_linear_avx512_vnni
#define RNN_ACTIVATION_AVX512_VNNI compute_activation_avx512_vnni
#define RNN_CONV2D_AVX512_VNNI     compute_conv2d_avx512_vnni
#else
#define RNN_LINEAR_AVX512_VNNI     compute_linear_avx2
#define RNN_ACTIVATION_AVX512_VNNI compute_activation_avx2
#define RNN_CONV2D_AVX512_VNNI     compute_conv2d_avx2
#endif

void (*const RNN_COMPUTE_LINEAR_IMPL[OPUS_ARCHMASK + 1])(
    const LinearLayer *, float *, const float *) = {
    compute_linear_c,
    compute_linear_sse4_1,
    compute_linear_avx2,
    RNN_LINEAR_AVX_VNNI,
    RNN_LINEAR_AVX512_VNNI,
    compute_linear_c,
    compute_linear_c,
    compute_linear_c,
};

void (*const RNN_COMPUTE_ACTIVATION_IMPL[OPUS_ARCHMASK + 1])(
    float *, const float *, int, int) = {
    compute_activation_c,
    compute_activation_sse4_1,
    compute_activation_avx2,
    RNN_ACTIVATION_AVX_VNNI,
    RNN_ACTIVATION_AVX512_VNNI,
    compute_activation_c,
    compute_activation_c,
    compute_activation_c,
};

void (*const RNN_COMPUTE_CONV2D_IMPL[OPUS_ARCHMASK + 1])(
    const Conv2dLayer *, float *, float *, const float *, int, int, int) = {
    compute_conv2d_c,
    compute_conv2d_sse4_1,
    compute_conv2d_avx2,
    RNN_CONV2D_AVX_VNNI,
    RNN_CONV2D_AVX512_VNNI,
    compute_conv2d_c,
    compute_conv2d_c,
    compute_conv2d_c,
};

#endif /* RNN_ENABLE_X86_RTCD */
