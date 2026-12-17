#ifndef DS4_QWEN_REFIT_H
#define DS4_QWEN_REFIT_H

#include <stdbool.h>
#include <stdint.h>
#include "ds4_gpu.h"

/* Qwen4-35B trunk only. Matrices are gate, up, down, in that order. */
enum {
    REFIT_LAYERS = 40, REFIT_EXPERTS = 256, REFIT_SLOTS = 8,
    REFIT_EMBD = 2048, REFIT_FF = 512, REFIT_CHANNELS = REFIT_EMBD + REFIT_FF,
    REFIT_WEIGHTS = REFIT_EMBD * REFIT_FF,
    REFIT_SAMPLES = 8, REFIT_MAX_HOT = 32, REFIT_RANK = 2,
    REFIT_INDEX = REFIT_EXPERTS + REFIT_MAX_HOT,
    REFIT_FACTORS = 2 * REFIT_RANK * REFIT_EMBD,
    REFIT_BLOCKS = REFIT_WEIGHTS / 256,
    REFIT_Q_BYTES = REFIT_BLOCKS * 144, /* largest supported matrix, Q4_K */
    REFIT_IQ2_BYTES = REFIT_BLOCKS * 66,
    REFIT_Q2K_BYTES = REFIT_BLOCKS * 84,
    REFIT_B_BYTES = REFIT_WEIGHTS * 2
};

typedef struct {
    uint64_t bf16[3], quant[3];
} ds4_refit_layer;

typedef struct ds4_refit ds4_refit;
ds4_refit *ds4_refit_create(int fd, const ds4_refit_layer *layers, bool iq2);
bool ds4_refit_start(ds4_refit *r, const void *map, uint64_t size);
bool ds4_refit_observe(ds4_refit *r, uint32_t layer, uint32_t tokens,
                       const ds4_gpu_tensor *x, const ds4_gpu_tensor *mid,
                       const ds4_gpu_tensor *selected, const ds4_gpu_tensor *lists,
                       const ds4_gpu_tensor *counts, uint32_t capacity);
/* Override hot routed slots before the normal weighted reduction. */
bool ds4_refit_apply(ds4_refit *r, uint32_t layer, uint32_t tokens,
                     const ds4_gpu_tensor *x, ds4_gpu_tensor *mid, ds4_gpu_tensor *part,
                     const ds4_gpu_tensor *selected, const ds4_gpu_tensor *lists,
                     const ds4_gpu_tensor *counts, uint32_t capacity);
/* Only after a successful end_commands, before encoding the next forward. */
void ds4_refit_boundary(ds4_refit *r, uint32_t tokens);
void ds4_refit_destroy(ds4_refit *r);
#endif
