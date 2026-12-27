#include "rnnoise.h"
#include "cpu_support.h"

#ifdef RNN_HAVE_DOTPROD
#include <sys/auxv.h>
#include <asm/hwcap.h>

#ifdef RNNOISE_ENABLE_TEST_HOOKS
static int force_neon;
#endif

static int has_dotprod(void) {
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
}

int rnn_select_arch(void) {
#ifdef RNNOISE_ENABLE_TEST_HOOKS
    if (__atomic_load_n(&force_neon, __ATOMIC_RELAXED)) return 0;
#endif
    return has_dotprod();
}
#endif

#ifdef RNNOISE_ENABLE_TEST_HOOKS
RNNOISE_EXPORT void rnnoise_test_set_arch_override(int arch) {
#ifdef RNN_HAVE_DOTPROD
    __atomic_store_n(&force_neon, arch == 0, __ATOMIC_RELAXED);
#else
    (void)arch;
#endif
}

RNNOISE_EXPORT int rnnoise_test_get_detected_arch(void) {
#ifdef RNN_HAVE_DOTPROD
    return has_dotprod();
#else
    return 0;
#endif
}

RNNOISE_EXPORT unsigned int rnnoise_test_get_supported_mask(void) {
    return 1u | (1u << rnnoise_test_get_detected_arch());
}

RNNOISE_EXPORT unsigned int rnnoise_test_get_compiled_mask(void) {
#ifdef RNN_HAVE_DOTPROD
    return 3u;
#else
    return 1u;
#endif
}

RNNOISE_EXPORT int rnnoise_test_get_active_arch(void) {
    return rnn_select_arch();
}
#endif
