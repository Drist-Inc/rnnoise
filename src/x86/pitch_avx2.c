#include <immintrin.h>
#include "pitch.h"

/* Keep six independent sums in flight without changing the order within a lag. */
int rnn_pitch_xcorr_avx2(const float *x, const float *y, float *xcorr, int len, int max_pitch)
{
   int i = 0;
   for (; i <= max_pitch - 48; i += 48) {
      __m256 sums[6] = {0};
      for (int j = 0; j < len; ++j) {
         __m256 v = _mm256_broadcast_ss(x + j);
         for (int k = 0; k < 6; ++k)
            sums[k] = _mm256_add_ps(sums[k], _mm256_mul_ps(v, _mm256_loadu_ps(y + i + j + 8*k)));
      }
      for (int k = 0; k < 6; ++k)
         _mm256_storeu_ps(xcorr + i + 8*k, sums[k]);
   }
   return i;
}
