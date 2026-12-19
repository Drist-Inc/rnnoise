/* Copyright (c) 2023 Amazon */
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

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include "nnet.h"

#define SPARSE_BLOCK_SIZE 32

static int mul_size_checked(size_t a, size_t b, size_t *out) {
  if (a != 0 && b > SIZE_MAX / a) return 0;
  *out = a * b;
  return 1;
}

static int parse_record(const void **data, int *len, WeightArray *array) {
  WeightHead h;
  const unsigned char *base;
  const unsigned char *payload;
  if (*len < WEIGHT_BLOCK_SIZE) return -1;
  base = (const unsigned char *)(*data);
  memcpy(&h, base, sizeof(h));
  if (memcmp(h.head, "DNNw", 4) != 0) return -1;
  if (h.version != WEIGHT_BLOB_VERSION) return -1;
  if (h.type < WEIGHT_TYPE_float || h.type > WEIGHT_TYPE_int8) return -1;
  if (h.size <= 0) return -1;
  if (h.block_size < h.size) return -1;
  if (h.block_size > *len - WEIGHT_BLOCK_SIZE) return -1;
  if (h.name[sizeof(h.name)-1] != 0) return -1;
  payload = base + WEIGHT_BLOCK_SIZE;
  if ((h.type == WEIGHT_TYPE_float || h.type == WEIGHT_TYPE_int) &&
      (((uintptr_t)payload & 3u) != 0)) {
    return -1;
  }
  array->name = (const char *)(base + offsetof(WeightHead, name));
  array->type = h.type;
  array->size = h.size;
  array->data = payload;

  *data = (const void *)(payload + h.block_size);
  *len -= h.block_size + WEIGHT_BLOCK_SIZE;
  return array->size;
}

int parse_weights(WeightArray **list, const void *data, int len)
{
  int nb_arrays=0;
  int capacity=20;
  if (data == NULL || len <= 0) {
    *list = NULL;
    return -1;
  }
  *list = calloc((size_t)capacity, sizeof(WeightArray));
  if (*list == NULL) return -1;
  while (len > 0) {
    int ret;
    WeightArray array = {NULL, 0, 0, 0};
    ret = parse_record(&data, &len, &array);
    if (ret > 0) {
      if (nb_arrays+1 >= capacity) {
        /* Make sure there's room for the ending NULL element too. */
        int new_capacity = capacity*3/2;
        WeightArray *tmp;
        if (new_capacity <= capacity) {
          free(*list);
          *list = NULL;
          return -1;
        }
        tmp = realloc(*list, (size_t)new_capacity*sizeof(WeightArray));
        if (tmp == NULL) {
          free(*list);
          *list = NULL;
          return -1;
        }
        *list = tmp;
        capacity = new_capacity;
      }
      (*list)[nb_arrays++] = array;
    } else {
      free(*list);
      *list = NULL;
      return -1;
    }
  }
  memset(&(*list)[nb_arrays], 0, sizeof(WeightArray));
  return nb_arrays;
}

static int weight_type_matches(int actual, int expected) {
  if (expected == WEIGHT_TYPE_int8) {
    return actual == WEIGHT_TYPE_int8 || actual == WEIGHT_TYPE_qweight;
  }
  return actual == expected;
}

static const WeightArray *find_array_entry(const WeightArray *arrays, const char *name) {
  while (arrays->name && strcmp(arrays->name, name) != 0) arrays++;
  return arrays;
}

static const void *find_array_check(const WeightArray *arrays, const char *name, int expected_type, size_t size) {
  const WeightArray *a;
  if (name == NULL || size > (size_t)INT_MAX) return NULL;
  a = find_array_entry(arrays, name);
  if (a->name == NULL || a->data == NULL) return NULL;
  if (!weight_type_matches(a->type, expected_type)) return NULL;
  if ((expected_type == WEIGHT_TYPE_float || expected_type == WEIGHT_TYPE_int) &&
      (((uintptr_t)a->data & 3u) != 0)) {
    return NULL;
  }
  if ((size_t)a->size == size) return a->data;
  return NULL;
}

static const void *opt_array_check(const WeightArray *arrays, const char *name, int expected_type, size_t size, int *error) {
  const WeightArray *a;
  *error = 0;
  if (name == NULL) return NULL;
  if (size > (size_t)INT_MAX) {
    *error = 1;
    return NULL;
  }
  a = find_array_entry(arrays, name);
  if (a->name == NULL) return NULL;
  if (a->data == NULL || !weight_type_matches(a->type, expected_type) || (size_t)a->size != size) {
    *error = 1;
    return NULL;
  }
  if ((expected_type == WEIGHT_TYPE_float || expected_type == WEIGHT_TYPE_int) &&
      (((uintptr_t)a->data & 3u) != 0)) {
    *error = 1;
    return NULL;
  }
  return a->data;
}

static const void *find_idx_check(const WeightArray *arrays, const char *name, int nb_in, int nb_out, int *total_blocks, int *is_dense_sequential) {
  int remain;
  const int *idx;
  const WeightArray *a;
  int dense_ok;
  int expected_blocks;
  *total_blocks = 0;
  if (is_dense_sequential != NULL) *is_dense_sequential = 0;
  if (name == NULL) return NULL;
  a = find_array_entry(arrays, name);
  if (a == NULL || a->name == NULL || a->data == NULL) return NULL;
  if (a->type != WEIGHT_TYPE_int) return NULL;
  if ((((uintptr_t)a->data) & 3u) != 0) return NULL;
  if (a->size <= 0 || (a->size % (int)sizeof(int)) != 0) return NULL;
  if (nb_in < 4 || nb_out <= 0 || (nb_out % 8) != 0) return NULL;
  dense_ok = ((nb_in & 0x3) == 0);
  expected_blocks = nb_in / 4;
  idx = (const int *)a->data;
  remain = a->size / (int)sizeof(int);
  while (remain > 0) {
    int nb_blocks;
    int i;
    if (nb_out < 8) return NULL;
    nb_blocks = *idx++;
    if (nb_blocks < 0 || nb_blocks > remain - 1) return NULL;
    if (nb_blocks != expected_blocks) dense_ok = 0;
    for (i=0;i<nb_blocks;i++) {
      int pos = *idx++;
      if (pos < 0 || pos > nb_in - 4 || (pos & 0x3)) return NULL;
      if (dense_ok && pos != i * 4) dense_ok = 0;
    }
    if (*total_blocks > (INT_MAX / SPARSE_BLOCK_SIZE) - nb_blocks) return NULL;
    nb_out -= 8;
    remain -= nb_blocks + 1;
    *total_blocks += nb_blocks;
  }
  if (nb_out != 0) return NULL;
  if (is_dense_sequential != NULL) *is_dense_sequential = dense_ok;
  return a->data;
}

int linear_init(LinearLayer *layer, const WeightArray *arrays,
  const char *bias,
  const char *subias,
  const char *weights,
  const char *float_weights,
  const char *weights_idx,
  const char *diag,
  const char *scale,
  int nb_inputs,
  int nb_outputs)
{
  int err;
  size_t sz;
  if (nb_inputs <= 0 || nb_outputs <= 0) return 1;
  layer->bias = NULL;
  layer->subias = NULL;
  layer->weights = NULL;
  layer->float_weights = NULL;
  layer->weights_idx = NULL;
  layer->diag = NULL;
  layer->scale = NULL;
  if (bias != NULL) {
    if (!mul_size_checked((size_t)nb_outputs, sizeof(layer->bias[0]), &sz)) return 1;
    if ((layer->bias = find_array_check(arrays, bias, WEIGHT_TYPE_float, sz)) == NULL) return 1;
  }
  if (subias != NULL) {
    if (!mul_size_checked((size_t)nb_outputs, sizeof(layer->subias[0]), &sz)) return 1;
    if ((layer->subias = find_array_check(arrays, subias, WEIGHT_TYPE_float, sz)) == NULL) return 1;
  }
  if (weights_idx != NULL) {
    int total_blocks;
    int is_dense_sequential = 0;
    size_t elem_count;
    if ((layer->weights_idx = find_idx_check(arrays, weights_idx, nb_inputs, nb_outputs, &total_blocks, &is_dense_sequential)) == NULL) return 1;
    if (!mul_size_checked((size_t)SPARSE_BLOCK_SIZE, (size_t)total_blocks, &elem_count)) return 1;
    if (weights != NULL) {
      if (!mul_size_checked(elem_count, sizeof(layer->weights[0]), &sz)) return 1;
      if ((layer->weights = find_array_check(arrays, weights, WEIGHT_TYPE_int8, sz)) == NULL) return 1;
    }
    if (float_weights != NULL) {
      if (!mul_size_checked(elem_count, sizeof(layer->float_weights[0]), &sz)) return 1;
      layer->float_weights = opt_array_check(arrays, float_weights, WEIGHT_TYPE_float, sz, &err);
      if (err) return 1;
    }
    /* Dense int8 cgemv8x4() uses the exact same 8x4 tiled weight layout as
     * sparse_cgemv8x4(), so fully populated sequential int8 matrices can skip
     * index indirection and dispatch to the faster dense kernel bit-exactly.
     * Float sparse_sgemv8x4 uses 8x4 tiles while dense sgemv is column-major,
     * so float_weights must keep weights_idx intact. */
    if (is_dense_sequential && layer->float_weights == NULL && layer->weights != NULL) {
      layer->weights_idx = NULL;
    }
  } else {
    size_t elem_count;
    if (!mul_size_checked((size_t)nb_inputs, (size_t)nb_outputs, &elem_count)) return 1;
    if (weights != NULL) {
      if (!mul_size_checked(elem_count, sizeof(layer->weights[0]), &sz)) return 1;
      if ((layer->weights = find_array_check(arrays, weights, WEIGHT_TYPE_int8, sz)) == NULL) return 1;
    }
    if (float_weights != NULL) {
      if (!mul_size_checked(elem_count, sizeof(layer->float_weights[0]), &sz)) return 1;
      layer->float_weights = opt_array_check(arrays, float_weights, WEIGHT_TYPE_float, sz, &err);
      if (err) return 1;
    }
  }
  /* Require at least one usable weight representation when weights were requested. */
  if ((weights != NULL || float_weights != NULL) &&
      layer->weights == NULL && layer->float_weights == NULL) {
    return 1;
  }
  if (diag != NULL) {
    if (!mul_size_checked((size_t)nb_outputs, sizeof(layer->diag[0]), &sz)) return 1;
    if ((layer->diag = find_array_check(arrays, diag, WEIGHT_TYPE_float, sz)) == NULL) return 1;
  }
  if (weights != NULL) {
    if (scale == NULL) return 1;
    if (!mul_size_checked((size_t)nb_outputs, sizeof(layer->scale[0]), &sz)) return 1;
    if ((layer->scale = find_array_check(arrays, scale, WEIGHT_TYPE_float, sz)) == NULL) return 1;
  }
  layer->nb_inputs = nb_inputs;
  layer->nb_outputs = nb_outputs;
  return 0;
}

int conv2d_init(Conv2dLayer *layer, const WeightArray *arrays,
  const char *bias,
  const char *float_weights,
  int in_channels,
  int out_channels,
  int ktime,
  int kheight)
{
  int err;
  size_t sz, sz2;
  if (in_channels <= 0 || out_channels <= 0 || ktime <= 0 || kheight <= 0) return 1;
  layer->bias = NULL;
  layer->float_weights = NULL;
  if (bias != NULL) {
    if (!mul_size_checked((size_t)out_channels, sizeof(layer->bias[0]), &sz)) return 1;
    if ((layer->bias = find_array_check(arrays, bias, WEIGHT_TYPE_float, sz)) == NULL) return 1;
  }
  if (float_weights != NULL) {
    if (!mul_size_checked((size_t)in_channels, (size_t)out_channels, &sz)) return 1;
    if (!mul_size_checked(sz, (size_t)ktime, &sz2)) return 1;
    if (!mul_size_checked(sz2, (size_t)kheight, &sz)) return 1;
    if (!mul_size_checked(sz, sizeof(layer->float_weights[0]), &sz2)) return 1;
    layer->float_weights = opt_array_check(arrays, float_weights, WEIGHT_TYPE_float, sz2, &err);
    if (err || layer->float_weights == NULL) return 1;
  }
  layer->in_channels = in_channels;
  layer->out_channels = out_channels;
  layer->ktime = ktime;
  layer->kheight = kheight;
  return 0;
}
