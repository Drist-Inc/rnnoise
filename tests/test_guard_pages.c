/* Layer 1: Guard-page memory safety harness for RNNoise SIMD backends.
 *
 * Places 480-float input and output buffers flush against PROT_NONE guard pages
 * (right-aligned before trailing guard page, left-aligned after leading guard
 * page, unaligned offsets +0/+4/+8/+12/+16/+28, cross-aligned, in-place) AND
 * places DenoiseState itself flush against leading and trailing PROT_NONE guard
 * pages via rnnoise_get_size() + rnnoise_init(). Any 1-byte over-read or
 * over-write triggers immediate SIGSEGV.
 */

#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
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

static int run_layout_with_state(int arch,
                                 const char *arch_name,
                                 const char *layout_name,
                                 DenoiseState *external_state,
                                 float *in_buf,
                                 float *out_buf,
                                 int frame_size) {
    rnnoise_test_set_arch_override(arch);
    DenoiseState *st = external_state;
    if (st != NULL) {
        if (rnnoise_init(st, NULL) != 0) {
            fprintf(stderr, "[FAIL] rnnoise_init failed for %s (%s)\n", arch_name, layout_name);
            return 1;
        }
    } else {
        st = rnnoise_create(NULL);
        if (st == NULL) {
            fprintf(stderr, "[FAIL] rnnoise_create failed for %s (%s)\n", arch_name, layout_name);
            return 1;
        }
    }

    uint32_t rng = 0x13579BDFu ^ (uint32_t)(arch * 97 + 17);
    for (int f = 0; f < NUM_FRAMES; ++f) {
        fill_frame(in_buf, frame_size, f, &rng);
        float vad = rnnoise_process_frame(st, out_buf, in_buf);
        if (!isfinite(vad) || vad < 0.0f || vad > 1.0f) {
            fprintf(stderr, "[FAIL] invalid VAD=%f for %s (%s) frame=%d\n",
                    vad, arch_name, layout_name, f);
            if (external_state == NULL) {
                rnnoise_destroy(st);
            }
            return 1;
        }
        for (int i = 0; i < frame_size; ++i) {
            if (!isfinite(out_buf[i])) {
                fprintf(stderr, "[FAIL] non-finite output for %s (%s) frame=%d sample=%d\n",
                        arch_name, layout_name, f, i);
                if (external_state == NULL) {
                    rnnoise_destroy(st);
                }
                return 1;
            }
        }
    }

    if (external_state == NULL) {
        rnnoise_destroy(st);
    }
    return 0;
}

int main(void) {
    const int frame_size = rnnoise_get_frame_size();
    const size_t frame_bytes = (size_t)frame_size * sizeof(float);
    const size_t state_size = (size_t)rnnoise_get_size();
    const unsigned int supported_mask = rnnoise_test_get_supported_mask();

    const char *names[RNNOISE_ARCH_COUNT] = {
        "c", "sse4_1", "avx2", "avx_vnni", "avx512_vnni"
    };
    const size_t offsets[6] = {0u, 4u, 8u, 12u, 16u, 28u};

    GuardedRegion in_reg = alloc_guarded_region(frame_bytes + 64u);
    GuardedRegion out_reg = alloc_guarded_region(frame_bytes + 64u);
    GuardedRegion st_reg = alloc_guarded_region(state_size + 64u);

    /* Align right-aligned DenoiseState down to 16-byte boundary for strict
     * alignment (still within 0..15 bytes of trailing PROT_NONE guard page). */
    size_t st_right_off = (size_t)(st_reg.rw_end - st_reg.rw_start) - state_size;
    st_right_off &= ~(size_t)15u;
    DenoiseState *st_right = (DenoiseState *)(st_reg.rw_start + st_right_off);
    DenoiseState *st_left = (DenoiseState *)(st_reg.rw_start);

    int total_layouts = 0;
    for (int arch = 0; arch < RNNOISE_ARCH_COUNT; ++arch) {
        if ((supported_mask & (1u << arch)) == 0) {
            continue;
        }

        /* 1. Right-aligned I/O buffers (flush against trailing PROT_NONE page). */
        float *in_right = (float *)(in_reg.rw_end - frame_bytes);
        float *out_right = (float *)(out_reg.rw_end - frame_bytes);
        if (run_layout_with_state(arch, names[arch], "right-aligned", NULL,
                                  in_right, out_right, frame_size) != 0) {
            return 1;
        }
        total_layouts++;

        /* 2. Left-aligned + unaligned offsets (+0, +4, +8, +12, +16, +28 bytes). */
        for (size_t k = 0; k < 6; ++k) {
            char label[64];
            snprintf(label, sizeof(label), "left+%zuB", offsets[k]);
            float *in_ptr = (float *)(in_reg.rw_start + offsets[k]);
            float *out_ptr = (float *)(out_reg.rw_start + offsets[k]);
            if (run_layout_with_state(arch, names[arch], label, NULL,
                                      in_ptr, out_ptr, frame_size) != 0) {
                return 1;
            }
            total_layouts++;
        }

        /* 3. Cross-aligned: input right-aligned, output left+4B. */
        if (run_layout_with_state(arch, names[arch], "in-right/out-left+4B", NULL,
                                  in_right, (float *)(out_reg.rw_start + 4u), frame_size) != 0) {
            return 1;
        }
        total_layouts++;

        /* 4. In-place right-aligned and left-aligned. */
        if (run_layout_with_state(arch, names[arch], "inplace-right", NULL,
                                  in_right, in_right, frame_size) != 0) {
            return 1;
        }
        total_layouts++;

        if (run_layout_with_state(arch, names[arch], "inplace-left", NULL,
                                  (float *)in_reg.rw_start, (float *)in_reg.rw_start, frame_size) != 0) {
            return 1;
        }
        total_layouts++;

        /* 5. Guard-paged DenoiseState (right-aligned and left-aligned). */
        if (run_layout_with_state(arch, names[arch], "state-right/io-right", st_right,
                                  in_right, out_right, frame_size) != 0) {
            return 1;
        }
        total_layouts++;

        if (run_layout_with_state(arch, names[arch], "state-left/io-left", st_left,
                                  (float *)in_reg.rw_start, (float *)out_reg.rw_start, frame_size) != 0) {
            return 1;
        }
        total_layouts++;
    }

    rnnoise_test_set_arch_override(RNNOISE_ARCH_AUTO);
    free_guarded_region(&st_reg);
    free_guarded_region(&in_reg);
    free_guarded_region(&out_reg);

    printf("[PASS] test_guard_pages: %d layouts (incl. DenoiseState guard pages) x %d frames (0 SIGSEGV, 0 NaN/Inf)\n",
           total_layouts, NUM_FRAMES);
    return 0;
}
