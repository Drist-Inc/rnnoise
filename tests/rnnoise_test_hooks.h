#ifndef RNNOISE_TEST_HOOKS_H
#define RNNOISE_TEST_HOOKS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RNNOISE_ARCH_AUTO        (-1)
#define RNNOISE_ARCH_C           0
#define RNNOISE_ARCH_SSE4_1      1
#define RNNOISE_ARCH_AVX2        2
#define RNNOISE_ARCH_AVX_VNNI    3
#define RNNOISE_ARCH_AVX512_VNNI 4
#define RNNOISE_ARCH_COUNT       5

#if defined(__APPLE__) && defined(__ARM_FEATURE_DOTPROD)
#define RNNOISE_ARCH_NAMES { "NEON+dotprod" }
#elif defined(__aarch64__) || defined(_M_ARM64)
#define RNNOISE_ARCH_NAMES { "NEON", "NEON+dotprod" }
#else
#define RNNOISE_ARCH_NAMES { "C/SSE2", "SSE4.1", "AVX2+FMA", "AVX-VNNI", "AVX512-VNNI" }
#endif

void rnnoise_test_set_arch_override(int arch);
int rnnoise_test_get_detected_arch(void);
unsigned int rnnoise_test_get_supported_mask(void);
unsigned int rnnoise_test_get_compiled_mask(void);
int rnnoise_test_get_active_arch(void);
int rnnoise_test_certify_model_weights(const DenoiseState *st,
                                       int *max_pair_sum_out,
                                       size_t *int8_pairs_checked_out);
int rnnoise_test_check_model_alignment(const DenoiseState *st,
                                       size_t *arrays_checked_out,
                                       size_t *unaligned_out);
void rnnoise_test_compute_linear_ex(int arch,
                                    const float *float_weights,
                                    const signed char *weights,
                                    const int *weights_idx,
                                    const float *scale,
                                    const float *bias,
                                    int nb_inputs,
                                    int nb_outputs,
                                    float *out,
                                    const float *in);

#ifdef __cplusplus
}
#endif

#endif /* RNNOISE_TEST_HOOKS_H */
