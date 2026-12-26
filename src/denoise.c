/* Copyright (c) 2024 Jean-Marc Valin
 * Copyright (c) 2018 Gregor Richards
 * Copyright (c) 2017 Mozilla */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR
   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <limits.h>
#include "kiss_fft.h"
#include "common.h"
#include "denoise.h"
#include <math.h>
#include "rnnoise.h"
#include "pitch.h"
#include "arch.h"
#include "rnn.h"
#include "cpu_support.h"

#define SQUARE(x) ((x)*(x))


#ifndef TRAINING
#define TRAINING 0
#endif


/* ERB bandwidths going in reverse from 20 kHz and then replacing the 700 and 800
   with just 750 because having 32 bands is convenient for the DNN. 
   B(1)=400;
   for k=2:35
     B(k) = B(k-1) - max(2, round(24.7*(4.37*B(k-1)/20+1)/50));
   end
   printf("%d, ", B(end:-1:1));
   printf("\n")
*/
const int eband20ms[NB_BANDS+2] = {
/*0 100 200 300 400 500 600 750 900 1.1 1.2 1.4 1.6 1.8 2.1 2.4 2.7 3.0 3.4 3.9 4.4 4.9  5.5  6.2  7.0  7.9  8.8  9.9 11.2 12.6 14.1 15.9 17.8 20.0*/
  0, 2,  4,  6,  8,  10, 12, 15, 18, 21, 24, 28, 32, 36, 41, 47, 53, 60, 68, 77, 87, 98, 110, 124, 140, 157, 176, 198, 223, 251, 282, 317, 356, 400};


struct DenoiseState {
  RNNoise model;
#if !TRAINING
  int arch;
#endif
  float analysis_mem[FRAME_SIZE];
  int memid;
  float synthesis_mem[FRAME_SIZE];
  float pitch_buf[PITCH_BUF_SIZE];
  float pitch_enh_buf[PITCH_BUF_SIZE];
  float last_gain;
  int last_period;
  float mem_hp_x[2];
  float lastg[NB_BANDS];
  RNNState rnn;
  kiss_fft_cpx delayed_X[FREQ_SIZE];
  kiss_fft_cpx delayed_P[FREQ_SIZE];
  float delayed_Ex[NB_BANDS], delayed_Ep[NB_BANDS];
  float delayed_Exp[NB_BANDS];

};

static void compute_band_energy(float *bandE, const kiss_fft_cpx *X) {
  int i;
  float sum[NB_BANDS+2] = {0};
  for (i=0;i<NB_BANDS+1;i++)
  {
    int j;
    int band_size;
    band_size = eband20ms[i+1]-eband20ms[i];
    for (j=0;j<band_size;j++) {
      float tmp;
      float frac = (float)j/band_size;
      tmp = SQUARE(X[eband20ms[i] + j].r);
      tmp += SQUARE(X[eband20ms[i] + j].i);
      sum[i] += (1-frac)*tmp;
      sum[i+1] += frac*tmp;
    }
  }
  sum[1] = (sum[0]+sum[1])*2/3;
  sum[NB_BANDS] = (sum[NB_BANDS]+sum[NB_BANDS+1])*2/3;
  for (i=0;i<NB_BANDS;i++)
  {
    bandE[i] = sum[i+1];
  }
}

static void compute_band_corr(float *bandE, const kiss_fft_cpx *X, const kiss_fft_cpx *P) {
  int i;
  float sum[NB_BANDS+2] = {0};
  for (i=0;i<NB_BANDS+1;i++)
  {
    int j;
    int band_size;
    band_size = eband20ms[i+1]-eband20ms[i];
    for (j=0;j<band_size;j++) {
      float tmp;
      float frac = (float)j/band_size;
      tmp = X[eband20ms[i] + j].r * P[eband20ms[i] + j].r;
      tmp += X[eband20ms[i] + j].i * P[eband20ms[i] + j].i;
      sum[i] += (1-frac)*tmp;
      sum[i+1] += frac*tmp;
    }
  }
  sum[1] = (sum[0]+sum[1])*2/3;
  sum[NB_BANDS] = (sum[NB_BANDS]+sum[NB_BANDS+1])*2/3;
  for (i=0;i<NB_BANDS;i++)
  {
    bandE[i] = sum[i+1];
  }
}

static void compute_band_energies_and_corr(float *Ex, float *Ep, float *Exp,
                                           const kiss_fft_cpx *X, const kiss_fft_cpx *P) {
  int i;
  float sumX[NB_BANDS+2] = {0};
  float sumP[NB_BANDS+2] = {0};
  float sumXP[NB_BANDS+2] = {0};
  for (i=0;i<NB_BANDS+1;i++)
  {
    int j;
    int start = eband20ms[i];
    int band_size = eband20ms[i+1]-start;
    float inv_size = 1.f / (float)band_size;
    float sx0 = 0, sx1 = 0, sp0 = 0, sp1 = 0, sxp0 = 0, sxp1 = 0;
    for (j=0;j<band_size;j++) {
      float frac = (float)j * inv_size;
      float one_m_frac = 1.f - frac;
      float xr = X[start + j].r, xi = X[start + j].i;
      float pr = P[start + j].r, pi = P[start + j].i;
      float tx = xr*xr + xi*xi;
      float tp = pr*pr + pi*pi;
      float txp = xr*pr + xi*pi;
      sx0 += one_m_frac * tx;
      sx1 += frac * tx;
      sp0 += one_m_frac * tp;
      sp1 += frac * tp;
      sxp0 += one_m_frac * txp;
      sxp1 += frac * txp;
    }
    sumX[i] += sx0; sumX[i+1] += sx1;
    sumP[i] += sp0; sumP[i+1] += sp1;
    sumXP[i] += sxp0; sumXP[i+1] += sxp1;
  }
  sumX[1] = (sumX[0]+sumX[1])*(2.f/3.f);
  sumX[NB_BANDS] = (sumX[NB_BANDS]+sumX[NB_BANDS+1])*(2.f/3.f);
  sumP[1] = (sumP[0]+sumP[1])*(2.f/3.f);
  sumP[NB_BANDS] = (sumP[NB_BANDS]+sumP[NB_BANDS+1])*(2.f/3.f);
  sumXP[1] = (sumXP[0]+sumXP[1])*(2.f/3.f);
  sumXP[NB_BANDS] = (sumXP[NB_BANDS]+sumXP[NB_BANDS+1])*(2.f/3.f);
  for (i=0;i<NB_BANDS;i++)
  {
    Ex[i] = sumX[i+1];
    Ep[i] = sumP[i+1];
    Exp[i] = sumXP[i+1];
  }
}

static void interp_band_gain(float *g, const float *bandE) {
  int i,j;
  RNN_CLEAR(g, FREQ_SIZE);
  for (i=1;i<NB_BANDS;i++)
  {
    int start = eband20ms[i];
    int band_size = eband20ms[i+1]-start;
    float inv_size = 1.f / (float)band_size;
    float b0 = bandE[i-1];
    float db = bandE[i] - b0;
    for (j=0;j<band_size;j++) {
      g[start + j] = b0 + ((float)j * inv_size) * db;
    }
  }
  for (j=0;j<eband20ms[1];j++) g[j] = bandE[0];
  for (j=eband20ms[NB_BANDS];j<eband20ms[NB_BANDS+1];j++) g[j] = bandE[NB_BANDS-1];
}

extern const float rnn_dct_table[];
extern const float rnn_half_window[];

static void dct(float *out, const float *in) {
  int i, j;
  /* sqrt(2.0 / 22.0) */
  const float scale = 0.30151134457776363f;
  float sum[NB_BANDS] = {0};
  for (j=0;j<NB_BANDS;j++) {
    float xj = in[j];
    const float *row = &rnn_dct_table[j*NB_BANDS];
    for (i=0;i<NB_BANDS;i++) {
      sum[i] += xj * row[i];
    }
  }
  for (i=0;i<NB_BANDS;i++) {
    out[i] = sum[i] * scale;
  }
}

#if 0
static void idct(float *out, const float *in) {
  int i;
  for (i=0;i<NB_BANDS;i++) {
    int j;
    float sum = 0;
    for (j=0;j<NB_BANDS;j++) {
      sum += in[j] * rnn_dct_table[i*NB_BANDS + j];
    }
    out[i] = sum*sqrt(2./22);
  }
}
#endif

static void forward_transform(kiss_fft_cpx *out, const float *in) {
  int i;
  kiss_fft_cpx x[WINDOW_SIZE];
  kiss_fft_cpx y[WINDOW_SIZE];
  for (i=0;i<WINDOW_SIZE;i++) {
    x[i].r = in[i];
    x[i].i = 0;
  }
  rnn_fft(&rnn_kfft, x, y, 0);
  for (i=0;i<FREQ_SIZE;i++) {
    out[i] = y[i];
  }
}

static void forward_transform_pair(kiss_fft_cpx *X, kiss_fft_cpx *P,
                                   const float *x_in, const float *p_in) {
  int i;
  kiss_fft_cpx z[WINDOW_SIZE];
  kiss_fft_cpx y[WINDOW_SIZE];
  for (i=0;i<WINDOW_SIZE;i++) {
    z[i].r = x_in[i];
    z[i].i = p_in[i];
  }
  rnn_fft(&rnn_kfft, z, y, 0);
  /* Two real-input DFTs from one complex DFT: Z[k] = X[k] + j*P[k]. */
  X[0].r = y[0].r;
  X[0].i = 0;
  P[0].r = y[0].i;
  P[0].i = 0;
  for (i=1;i<FREQ_SIZE-1;i++) {
    float yr = y[i].r;
    float yi = y[i].i;
    float cr = y[WINDOW_SIZE - i].r;
    float ci = y[WINDOW_SIZE - i].i;
    X[i].r = 0.5f * (yr + cr);
    X[i].i = 0.5f * (yi - ci);
    P[i].r = 0.5f * (yi + ci);
    P[i].i = 0.5f * (cr - yr);
  }
  X[FREQ_SIZE-1].r = y[FREQ_SIZE-1].r;
  X[FREQ_SIZE-1].i = 0;
  P[FREQ_SIZE-1].r = y[FREQ_SIZE-1].i;
  P[FREQ_SIZE-1].i = 0;
}

static void inverse_transform(float *out, const kiss_fft_cpx *in) {
  int i;
  kiss_fft_cpx x[WINDOW_SIZE];
  kiss_fft_cpx y[WINDOW_SIZE];
  for (i=0;i<FREQ_SIZE;i++) {
    x[i] = in[i];
  }
  for (;i<WINDOW_SIZE;i++) {
    x[i].r = x[WINDOW_SIZE - i].r;
    x[i].i = -x[WINDOW_SIZE - i].i;
  }
  rnn_fft(&rnn_kfft, x, y, 0);
  /* output in reverse order for IFFT. */
  out[0] = WINDOW_SIZE*y[0].r;
  for (i=1;i<WINDOW_SIZE;i++) {
    out[i] = WINDOW_SIZE*y[WINDOW_SIZE - i].r;
  }
}

static void apply_window(float *x) {
  int i;
  for (i=0;i<FRAME_SIZE;i++) {
    x[i] *= rnn_half_window[i];
    x[WINDOW_SIZE - 1 - i] *= rnn_half_window[i];
  }
}

struct RNNModel {
  /* Set either blob or const_blob. */
  const void *const_blob;
  void *blob;
  int blob_len;
  FILE *file;
};

RNNModel *rnnoise_model_from_buffer(const void *ptr, int len) {
  RNNModel *model;
  if (ptr == NULL || len <= 0) return NULL;
  model = malloc(sizeof(*model));
  if (model == NULL) return NULL;
  model->file = NULL;
  model->blob = NULL;
  model->const_blob = ptr;
  model->blob_len = len;
  return model;
}

RNNModel *rnnoise_model_from_filename(const char *filename) {
  RNNModel *model;
  FILE *f;
  if (filename == NULL) return NULL;
  f = fopen(filename, "rb");
  if (f == NULL) return NULL;
  model = rnnoise_model_from_file(f);
  fclose(f);
  return model;
}

RNNModel *rnnoise_model_from_file(FILE *f) {
  RNNModel *model;
  long blob_len;
  if (f == NULL) return NULL;
  if (fseek(f, 0, SEEK_END) != 0) return NULL;
  blob_len = ftell(f);
  if (blob_len <= 0 || blob_len > INT_MAX) return NULL;
  if (fseek(f, 0, SEEK_SET) != 0) return NULL;

  model = malloc(sizeof(*model));
  if (model == NULL) return NULL;
  model->file = NULL;
  model->blob_len = (int)blob_len;
  model->const_blob = NULL;
  model->blob = malloc((size_t)model->blob_len);
  if (model->blob == NULL || fread(model->blob, (size_t)model->blob_len, 1, f) != 1)
  {
    rnnoise_model_free(model);
    return NULL;
  }
  return model;
}

void rnnoise_model_free(RNNModel *model) {
  if (model == NULL) return;
  if (model->file != NULL) fclose(model->file);
  if (model->blob != NULL) free(model->blob);
  free(model);
}

int rnnoise_get_size(void) {
  return sizeof(DenoiseState);
}

int rnnoise_get_frame_size(void) {
  return FRAME_SIZE;
}

int rnnoise_init(DenoiseState *st, RNNModel *model) {
  if (st == NULL) return -1;
  memset(st, 0, sizeof(*st));
#if !TRAINING
  if (model != NULL) {
    WeightArray *list = NULL;
    int ret = 1;
    parse_weights(&list, model->blob ? model->blob : model->const_blob, model->blob_len);
    if (list != NULL) {
      ret = init_rnnoise(&st->model, list);
      opus_free(list);
    }
    if (ret != 0) return -1;
  }
#ifndef USE_WEIGHTS_FILE
  else {
    int ret = init_rnnoise(&st->model, rnnoise_arrays);
    if (ret != 0) return -1;
  }
#endif
  st->arch = rnn_select_arch();
#else
  (void)model;
#endif
  return 0;
}

DenoiseState *rnnoise_create(RNNModel *model) {
  int ret;
  DenoiseState *st;
  st = malloc(rnnoise_get_size());
  if (st == NULL) return NULL;
  ret = rnnoise_init(st, model);
  if (ret != 0) {
    free(st);
    return NULL;
  }
  return st;
}

void rnnoise_destroy(DenoiseState *st) {
  free(st);
}

#if defined(RNNOISE_ENABLE_TEST_HOOKS) && !TRAINING
static int rnnoise_certify_linear_layer(const LinearLayer *layer,
                                        int *max_pair_sum,
                                        size_t *int8_pairs_checked) {
  int i;
  size_t elem_count = 0;
  if (layer->nb_inputs <= 0 || layer->nb_inputs > 2048 ||
      layer->nb_outputs <= 0 || layer->nb_outputs > 8192) {
    return 1;
  }
  if (layer->bias != NULL) {
    for (i = 0; i < layer->nb_outputs; ++i) {
      if (!isfinite(layer->bias[i])) return 1;
    }
  }
  if (layer->subias != NULL) {
    for (i = 0; i < layer->nb_outputs; ++i) {
      if (!isfinite(layer->subias[i])) return 1;
    }
  }
  if (layer->scale != NULL) {
    for (i = 0; i < layer->nb_outputs; ++i) {
      if (!isfinite(layer->scale[i])) return 1;
    }
  }
  if (layer->diag != NULL) {
    for (i = 0; i < layer->nb_outputs; ++i) {
      if (!isfinite(layer->diag[i])) return 1;
    }
  }
  if (layer->weights_idx != NULL) {
    const int *idx = layer->weights_idx;
    size_t total_blocks = 0;
    if ((layer->nb_outputs % 8) != 0 || layer->nb_inputs < 4) return 1;
    for (i = 0; i < layer->nb_outputs; i += 8) {
      int nb_blocks = *idx++;
      int b;
      if (nb_blocks < 0) return 1;
      for (b = 0; b < nb_blocks; ++b) {
        int pos = *idx++;
        if (pos < 0 || pos > layer->nb_inputs - 4 || (pos & 3) != 0) return 1;
      }
      total_blocks += (size_t)nb_blocks;
    }
    elem_count = total_blocks * 32u;
  } else {
    elem_count = (size_t)layer->nb_inputs * (size_t)layer->nb_outputs;
  }
  if (layer->weights != NULL) {
    size_t k;
    if ((elem_count & 1u) != 0) return 1;
    for (k = 0; k < elem_count; k += 2) {
      int w0 = (int)layer->weights[k];
      int w1 = (int)layer->weights[k + 1];
      int pos_sum = (w0 > 0 ? w0 : 0) + (w1 > 0 ? w1 : 0);
      int neg_sum = (w0 < 0 ? -w0 : 0) + (w1 < 0 ? -w1 : 0);
      int pair_sum = (pos_sum > neg_sum) ? pos_sum : neg_sum;
      if (pair_sum > *max_pair_sum) *max_pair_sum = pair_sum;
      if (pair_sum > 129) return 1;
      (*int8_pairs_checked)++;
    }
  }
  if (layer->float_weights != NULL) {
    size_t k;
    for (k = 0; k < elem_count; ++k) {
      if (!isfinite(layer->float_weights[k])) return 1;
    }
  }
  return 0;
}

RNNOISE_EXPORT int rnnoise_test_certify_model_weights(const DenoiseState *st,
                                                      int *max_pair_sum_out,
                                                      size_t *int8_pairs_checked_out) {
  const LinearLayer *layers[10];
  int max_pair_sum = 0;
  size_t int8_pairs_checked = 0;
  int i;
  if (st == NULL) return 1;
  layers[0] = &st->model.conv1;
  layers[1] = &st->model.conv2;
  layers[2] = &st->model.gru1_input;
  layers[3] = &st->model.gru1_recurrent;
  layers[4] = &st->model.gru2_input;
  layers[5] = &st->model.gru2_recurrent;
  layers[6] = &st->model.gru3_input;
  layers[7] = &st->model.gru3_recurrent;
  layers[8] = &st->model.dense_out;
  layers[9] = &st->model.vad_dense;
  for (i = 0; i < 10; ++i) {
    if (rnnoise_certify_linear_layer(layers[i], &max_pair_sum, &int8_pairs_checked) != 0) {
      return 1;
    }
  }
  if (max_pair_sum_out != NULL) *max_pair_sum_out = max_pair_sum;
  if (int8_pairs_checked_out != NULL) *int8_pairs_checked_out = int8_pairs_checked;
  return 0;
}

static void rnnoise_check_ptr_align64(const void *ptr,
                                      size_t *checked,
                                      size_t *unaligned) {
  if (ptr == NULL) return;
  (*checked)++;
  if (((uintptr_t)ptr & 63u) != 0u) {
    (*unaligned)++;
  }
}

RNNOISE_EXPORT int rnnoise_test_check_model_alignment(const DenoiseState *st,
                                                      size_t *arrays_checked_out,
                                                      size_t *unaligned_out) {
  const LinearLayer *layers[10];
  size_t checked = 0;
  size_t unaligned = 0;
  int i;
  if (st == NULL) return 1;
  layers[0] = &st->model.conv1;
  layers[1] = &st->model.conv2;
  layers[2] = &st->model.gru1_input;
  layers[3] = &st->model.gru1_recurrent;
  layers[4] = &st->model.gru2_input;
  layers[5] = &st->model.gru2_recurrent;
  layers[6] = &st->model.gru3_input;
  layers[7] = &st->model.gru3_recurrent;
  layers[8] = &st->model.dense_out;
  layers[9] = &st->model.vad_dense;
  for (i = 0; i < 10; ++i) {
    rnnoise_check_ptr_align64(layers[i]->weights, &checked, &unaligned);
    rnnoise_check_ptr_align64(layers[i]->float_weights, &checked, &unaligned);
    rnnoise_check_ptr_align64(layers[i]->scale, &checked, &unaligned);
    rnnoise_check_ptr_align64(layers[i]->subias, &checked, &unaligned);
    rnnoise_check_ptr_align64(layers[i]->diag, &checked, &unaligned);
    rnnoise_check_ptr_align64(layers[i]->weights_idx, &checked, &unaligned);
    if (layers[i]->nb_outputs >= 16) {
      rnnoise_check_ptr_align64(layers[i]->bias, &checked, &unaligned);
    }
  }
  if (arrays_checked_out != NULL) *arrays_checked_out = checked;
  if (unaligned_out != NULL) *unaligned_out = unaligned;
  return (unaligned == 0u) ? 0 : 1;
}

RNNOISE_EXPORT void rnnoise_test_compute_linear_ex(int arch,
                                                   const float *float_weights,
                                                   const signed char *weights,
                                                   const int *weights_idx,
                                                   const float *scale,
                                                   const float *bias,
                                                   int nb_inputs,
                                                   int nb_outputs,
                                                   float *out,
                                                   const float *in) {
  LinearLayer layer;
  layer.bias = bias;
  layer.subias = bias;
  layer.weights = (const opus_int8 *)weights;
  layer.float_weights = float_weights;
  layer.weights_idx = weights_idx;
  layer.diag = NULL;
  layer.scale = scale;
  layer.nb_inputs = nb_inputs;
  layer.nb_outputs = nb_outputs;
  compute_linear(&layer, out, in, arch);
}
#endif

#if TRAINING
extern int lowpass;
extern int band_lp;
#endif

void rnn_frame_analysis(DenoiseState *st, kiss_fft_cpx *X, float *Ex, const float *in) {
  int i;
  float x[WINDOW_SIZE];
  RNN_COPY(x, st->analysis_mem, FRAME_SIZE);
  for (i=0;i<FRAME_SIZE;i++) x[FRAME_SIZE + i] = in[i];
  RNN_COPY(st->analysis_mem, in, FRAME_SIZE);
  apply_window(x);
  forward_transform(X, x);
#if TRAINING
  for (i=lowpass;i<FREQ_SIZE;i++)
    X[i].r = X[i].i = 0;
#endif
  compute_band_energy(Ex, X);
}

int rnn_compute_frame_features(DenoiseState *st, kiss_fft_cpx *X, kiss_fft_cpx *P,
                                  float *Ex, float *Ep, float *Exp, float *features, const float *in) {
  int i;
  float E = 0;
  float Ly[NB_BANDS];
  float x[WINDOW_SIZE];
  float p[WINDOW_SIZE];
  float pitch_buf[PITCH_BUF_SIZE>>1];
  int pitch_index;
  float gain;
  float *(pre[1]);
  float follow, logMax;
  RNN_COPY(x, st->analysis_mem, FRAME_SIZE);
  RNN_COPY(&x[FRAME_SIZE], in, FRAME_SIZE);
  RNN_COPY(st->analysis_mem, in, FRAME_SIZE);
  apply_window(x);
  RNN_MOVE(st->pitch_buf, &st->pitch_buf[FRAME_SIZE], PITCH_BUF_SIZE-FRAME_SIZE);
  RNN_COPY(&st->pitch_buf[PITCH_BUF_SIZE-FRAME_SIZE], in, FRAME_SIZE);
  pre[0] = &st->pitch_buf[0];
  rnn_pitch_downsample(pre, pitch_buf, PITCH_BUF_SIZE, 1);
  rnn_pitch_search(pitch_buf+(PITCH_MAX_PERIOD>>1), pitch_buf, PITCH_FRAME_SIZE,
               PITCH_MAX_PERIOD-3*PITCH_MIN_PERIOD, &pitch_index);
  pitch_index = PITCH_MAX_PERIOD-pitch_index;

  gain = rnn_remove_doubling(pitch_buf, PITCH_MAX_PERIOD, PITCH_MIN_PERIOD,
          PITCH_FRAME_SIZE, &pitch_index, st->last_period, st->last_gain);
  st->last_period = pitch_index;
  st->last_gain = gain;
  for (i=0;i<WINDOW_SIZE;i++)
    p[i] = st->pitch_buf[PITCH_BUF_SIZE-WINDOW_SIZE-pitch_index+i];
  apply_window(p);
  forward_transform_pair(X, P, x, p);
#if TRAINING
  for (i=lowpass;i<FREQ_SIZE;i++)
    X[i].r = X[i].i = 0;
#endif
  compute_band_energies_and_corr(Ex, Ep, Exp, X, P);
  for (i=0;i<NB_BANDS;i++) Exp[i] = (float)(Exp[i]/sqrt(.001+(double)Ex[i]*(double)Ep[i]));
  dct(&features[NB_BANDS], Exp);
  features[2*NB_BANDS] = .01*(pitch_index-300);
  logMax = -2;
  follow = -2;
  for (i=0;i<NB_BANDS;i++) {
    Ly[i] = log10(1e-2+Ex[i]);
    Ly[i] = MAX16(logMax-7, MAX16(follow-1.5, Ly[i]));
    logMax = MAX16(logMax, Ly[i]);
    follow = MAX16(follow-1.5, Ly[i]);
    E += Ex[i];
  }
  if (!TRAINING && E < 0.04) {
    /* If there's no audio, avoid messing up the state. */
    RNN_CLEAR(features, NB_FEATURES);
    return 1;
  }
  dct(features, Ly);
  features[0] -= 12;
  features[1] -= 4;
  return TRAINING && E < 0.1;
}

static void frame_synthesis(DenoiseState *st, float *out, const kiss_fft_cpx *y) {
  float x[WINDOW_SIZE];
  int i;
  inverse_transform(x, y);
  apply_window(x);
  for (i=0;i<FRAME_SIZE;i++) out[i] = x[i] + st->synthesis_mem[i];
  RNN_COPY(st->synthesis_mem, &x[FRAME_SIZE], FRAME_SIZE);
}

void rnn_biquad(float *y, float mem[2], const float *x, const float *b, const float *a, int N) {
  int i;
  for (i=0;i<N;i++) {
    float xi, yi;
    xi = x[i];
    yi = x[i] + mem[0];
    mem[0] = mem[1] + (b[0]*(double)xi - a[0]*(double)yi);
    mem[1] = (b[1]*(double)xi - a[1]*(double)yi);
    y[i] = yi;
  }
}

void rnn_pitch_filter(kiss_fft_cpx *X, const kiss_fft_cpx *P, const float *Ex, const float *Ep,
                  const float *Exp, const float *g) {
  int i;
  float r[NB_BANDS];
  float rf[FREQ_SIZE] = {0};
  float newE[NB_BANDS];
  float norm[NB_BANDS];
  float normf[FREQ_SIZE]={0};
  for (i=0;i<NB_BANDS;i++) {
#if 0
    if (Exp[i]>g[i]) r[i] = 1;
    else r[i] = Exp[i]*(1-g[i])/(.001 + g[i]*(1-Exp[i]));
    r[i] = MIN16(1, MAX16(0, r[i]));
#else
    if (Exp[i]>g[i]) r[i] = 1;
    else r[i] = SQUARE(Exp[i])*(1-SQUARE(g[i]))/(.001 + SQUARE(g[i])*(1-SQUARE(Exp[i])));
    r[i] = sqrt(MIN16(1, MAX16(0, r[i])));
#endif
    r[i] *= sqrt(Ex[i]/(1e-8+Ep[i]));
  }
  interp_band_gain(rf, r);
  for (i=0;i<FREQ_SIZE;i++) {
    X[i].r += rf[i]*P[i].r;
    X[i].i += rf[i]*P[i].i;
  }
  compute_band_energy(newE, X);
  for (i=0;i<NB_BANDS;i++) {
    norm[i] = sqrt(Ex[i]/(1e-8+newE[i]));
  }
  interp_band_gain(normf, norm);
  for (i=0;i<FREQ_SIZE;i++) {
    X[i].r *= normf[i];
    X[i].i *= normf[i];
  }
}

float rnnoise_process_frame(DenoiseState *st, float *out, const float *in) {
  int i;
  kiss_fft_cpx X[FREQ_SIZE];
  kiss_fft_cpx P[FREQ_SIZE];
  float x[FRAME_SIZE];
  float Ex[NB_BANDS], Ep[NB_BANDS];
  float Exp[NB_BANDS];
  float features[NB_FEATURES];
  float g[NB_BANDS];
  float gf[FREQ_SIZE]={1};
  float vad_prob = 0;
  int silence;
  static const float a_hp[2] = {-1.99599, 0.99600};
  static const float b_hp[2] = {-2, 1};
  rnn_biquad(x, st->mem_hp_x, in, b_hp, a_hp, FRAME_SIZE);
  silence = rnn_compute_frame_features(st, X, P, Ex, Ep, Exp, features, x);

  if (!silence) {
#if !TRAINING
    compute_rnn(&st->model, &st->rnn, g, &vad_prob, features, st->arch);
#endif
    rnn_pitch_filter(st->delayed_X, st->delayed_P, st->delayed_Ex, st->delayed_Ep, st->delayed_Exp, g);
    for (i=0;i<NB_BANDS;i++) {
      float alpha = .6f;
      /* Cap the decay at 0.6 per frame, corresponding to an RT60 of 135 ms.
         That avoids unnaturally quick attenuation. */
      g[i] = MAX16(g[i], alpha*st->lastg[i]);
      /* Compensate for energy change across frame when computing the threshold gain.
         Avoids leaking noise when energy increases (e.g. transient noise). */
      st->lastg[i] = MIN16(1.f, g[i]*(st->delayed_Ex[i]+1e-3)/(Ex[i]+1e-3));
    }
    interp_band_gain(gf, g);
#if 1
    for (i=0;i<FREQ_SIZE;i++) {
      st->delayed_X[i].r *= gf[i];
      st->delayed_X[i].i *= gf[i];
    }
#endif
  }
  frame_synthesis(st, out, st->delayed_X);

  RNN_COPY(st->delayed_X, X, FREQ_SIZE);
  RNN_COPY(st->delayed_P, P, FREQ_SIZE);
  RNN_COPY(st->delayed_Ex, Ex, NB_BANDS);
  RNN_COPY(st->delayed_Ep, Ep, NB_BANDS);
  RNN_COPY(st->delayed_Exp, Exp, NB_BANDS);
  return vad_prob;
}

