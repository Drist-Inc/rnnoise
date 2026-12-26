/* Wrapper TU to guarantee 64-byte cache-line alignment for all static const
 * model weight arrays in rnnoise_data.c across GCC, Clang, and MSVC.
 *
 * All large weight/scale/bias/index arrays in rnnoise_data.c have sizes that
 * are multiples of 64 bytes, so aligning the .rodata section to 64 bytes via
 * a leading 64-byte-aligned anchor places every weight table at addr % 64 == 0,
 * eliminating 64-byte cache-line split loads in AVX2 / AVX-512 kernels.
 */

#if defined(_MSC_VER)
__declspec(align(64)) static const unsigned char rnn_rodata_align64[64] = {0};
#elif defined(__GNUC__) || defined(__clang__)
static const unsigned char rnn_rodata_align64[64] __attribute__((aligned(64), used)) = {0};
#endif

#include "rnnoise_data.c"
