/* Layer 1: Guard-page memory safety harness for RNNoise SIMD backends.
 *
 * Places 480-float input and output buffers flush against PROT_NONE guard pages
 * (both right-aligned before a trailing guard page and left-aligned after a
 * leading guard page) plus unaligned byte offsets (+0, +4, +8, +12, +16, +28)
 * and in-place operation. Any 1-byte over-read or over-write triggers SIGSEGV.
 */

#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "rnnoise.h"
#include "rnnoise_test_hooks.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

#define NUM_FRAMES 120

typedef struct {
    unsigned char *base;
    size_t total_size;
    size_t page_size;
    unsigned char *rw_start;
    unsigned char *rw_end;
} GuardedRegion;

static GuardedRegion alloc_guarded_region(size_t min_bytes) {
    GuardedRegion r;
    long ps = sysconf(_SC_PAGESIZE);
    size_t page_size = (ps > 0) ? (size_t)ps : 4096u;
    size_t data_pages = (min_bytes + page_size - 1u) / page_size;
    size_t total_pages = data_pages + 2u;
    size_t total_size = total_pages * page_size;

    void *ptr = mmap(NULL, total_size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        perror("mmap");
        exit(1);
    }

    unsigned char *base = (unsigned char *)ptr;
    if (mprotect(base, page_size, PROT_NONE) != 0) {
        perror("mprotect(leading)");
        exit(1);
    }
    if (mprotect(base + (data_pages + 1u) * page_size, page_size, PROT_NONE) != 0) {
        perror("mprotect(trailing)");
        exit(1);
    }

    r.base = base;
    r.total_size = total_size;
    r.page_size = page_size;
    r.rw_start = base + page_size;
    r.rw_end = base + (data_pages + 1u) * page_size;
    return r;
}

static void free_guarded_region(GuardedRegion *r) {
    if (r->base != NULL) {
        munmap(r->base, r->total_size);
        r->base = NULL;
    }
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void fill_frame(float *buf, int frame_size, int frame_idx, uint32_t *rng) {
    for (int i = 0; i < frame_size; ++i) {
        double t = (double)(frame_idx * frame_size + i) / 48000.0;
        double speech = 4000.0 * sin(2.0 * 3.14159265358979323846 * 220.0 * t)
                      + 2000.0 * sin(2.0 * 3.14159265358979323846 * 880.0 * t);
        float noise = ((float)(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 1500.0f;
        buf[i] = (float)speech + noise;
    }
}

static int run_layout(int arch,
                      const char *arch_name,
                      const char *layout_name,
                      float *in_buf,
                      float *out_buf,
                      int frame_size) {
    rnnoise_test_set_arch_override(arch);
    DenoiseState *st = rnnoise_create(NULL);
    if (st == NULL) {
        fprintf(stderr, "[FAIL] rnnoise_create failed for %s (%s)\n", arch_name, layout_name);
        return 1;
    }

    uint32_t rng = 0x13579BDFu ^ (uint32_t)(arch * 97 + 17);
    for (int f = 0; f < NUM_FRAMES; ++f) {
        fill_frame(in_buf, frame_size, f, &rng);
        float vad = rnnoise_process_frame(st, out_buf, in_buf);
        if (!isfinite(vad) || vad < 0.0f || vad > 1.0f) {
            fprintf(stderr, "[FAIL] invalid VAD=%f for %s (%s) frame=%d\n",
                    vad, arch_name, layout_name, f);
            rnnoise_destroy(st);
            return 1;
        }
        for (int i = 0; i < frame_size; ++i) {
            if (!isfinite(out_buf[i])) {
                fprintf(stderr, "[FAIL] non-finite output for %s (%s) frame=%d sample=%d\n",
                        arch_name, layout_name, f, i);
                rnnoise_destroy(st);
                return 1;
            }
        }
    }

    rnnoise_destroy(st);
    return 0;
}

int main(void) {
    const int frame_size = rnnoise_get_frame_size();
    const size_t frame_bytes = (size_t)frame_size * sizeof(float);
    const int detected = rnnoise_test_get_detected_arch();

    const int arches[3] = {RNNOISE_ARCH_C, RNNOISE_ARCH_SSE4_1, RNNOISE_ARCH_AVX2};
    const char *names[3] = {"c", "sse4_1", "avx2"};
    const size_t offsets[6] = {0u, 4u, 8u, 12u, 16u, 28u};

    GuardedRegion in_reg = alloc_guarded_region(frame_bytes + 64u);
    GuardedRegion out_reg = alloc_guarded_region(frame_bytes + 64u);

    int total_layouts = 0;
    for (int a = 0; a < 3; ++a) {
        if (arches[a] > detected) {
            continue;
        }

        /* 1. Right-aligned (flush against trailing PROT_NONE guard page). */
        float *in_right = (float *)(in_reg.rw_end - frame_bytes);
        float *out_right = (float *)(out_reg.rw_end - frame_bytes);
        if (run_layout(arches[a], names[a], "right-aligned", in_right, out_right, frame_size) != 0) {
            return 1;
        }
        total_layouts++;

        /* 2. Left-aligned + unaligned offsets (+0, +4, +8, +12, +16, +28 bytes). */
        for (size_t k = 0; k < 6; ++k) {
            char label[64];
            snprintf(label, sizeof(label), "left+%zuB", offsets[k]);
            float *in_ptr = (float *)(in_reg.rw_start + offsets[k]);
            float *out_ptr = (float *)(out_reg.rw_start + offsets[k]);
            if (run_layout(arches[a], names[a], label, in_ptr, out_ptr, frame_size) != 0) {
                return 1;
            }
            total_layouts++;
        }

        /* 3. Cross-aligned: input right-aligned, output left+4B. */
        if (run_layout(arches[a], names[a], "in-right/out-left+4B",
                       in_right, (float *)(out_reg.rw_start + 4u), frame_size) != 0) {
            return 1;
        }
        total_layouts++;

        /* 4. In-place right-aligned and left-aligned. */
        if (run_layout(arches[a], names[a], "inplace-right", in_right, in_right, frame_size) != 0) {
            return 1;
        }
        total_layouts++;

        if (run_layout(arches[a], names[a], "inplace-left",
                       (float *)in_reg.rw_start, (float *)in_reg.rw_start, frame_size) != 0) {
            return 1;
        }
        total_layouts++;
    }

    rnnoise_test_set_arch_override(RNNOISE_ARCH_AUTO);
    free_guarded_region(&in_reg);
    free_guarded_region(&out_reg);

    printf("[PASS] test_guard_pages: %d layouts x %d frames (0 SIGSEGV, 0 NaN/Inf)\n",
           total_layouts, NUM_FRAMES);
    return 0;
}
