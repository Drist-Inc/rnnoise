#ifndef RNNOISE_TEST_HOOKS_H
#define RNNOISE_TEST_HOOKS_H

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

void rnnoise_test_set_arch_override(int arch);
int rnnoise_test_get_detected_arch(void);
unsigned int rnnoise_test_get_supported_mask(void);
unsigned int rnnoise_test_get_compiled_mask(void);
int rnnoise_test_get_active_arch(void);

#ifdef __cplusplus
}
#endif

#endif /* RNNOISE_TEST_HOOKS_H */
