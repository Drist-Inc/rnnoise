#include "rnnoise_data.h"

/* The generated file uses static only for its weight tables. Align each
 * declaration because the compiler can place the one-float VAD bias first. */
#define static static RNN_ALIGN64
#include "rnnoise_data.c"
#undef static
