/* Fallback test hook stubs for architectures without x86 RTCD (e.g. ARM64 NEON). */

#include "rnnoise.h"

#ifdef RNNOISE_ENABLE_TEST_HOOKS
RNNOISE_EXPORT void rnnoise_test_set_arch_override(int arch) {
    (void)arch;
}

RNNOISE_EXPORT int rnnoise_test_get_detected_arch(void) {
    return 0;
}

RNNOISE_EXPORT unsigned int rnnoise_test_get_supported_mask(void) {
    return 1u;
}

RNNOISE_EXPORT unsigned int rnnoise_test_get_compiled_mask(void) {
    return 1u;
}

RNNOISE_EXPORT int rnnoise_test_get_active_arch(void) {
    return 0;
}
#endif
