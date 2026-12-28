#ifndef DS4_GLM54_H
#define DS4_GLM54_H

#include <stdbool.h>
#include <stdint.h>

enum { GLM54_VOCAB = 154880, GLM54_LAYERS = 78, GLM54_EXPERTS = 256 };

/* A projection's optional scale has the same row count as its codes. */
typedef struct { uint32_t shard; uint64_t offset; } glm54_span;
typedef struct { glm54_span w, scale; } glm54_matrix;
typedef struct { glm54_matrix gate, up, down; } glm54_ffn;
typedef struct {
    glm54_span input_norm, post_norm, q_norm, kv_norm;
    glm54_matrix qa, qb, kva, kvb, out;
    glm54_matrix idx_q, idx_k;
    glm54_span idx_norm, idx_bias, idx_weights;
    glm54_span router, correction;
    glm54_ffn shared, expert[GLM54_EXPERTS];
    uint32_t owner;
} glm54_layer;
typedef struct {
    glm54_span embedding, norm, output, gate[2], bias[2];
    glm54_layer layer[GLM54_LAYERS];
} glm54_weights;

#ifdef __OBJC__
#import <Metal/Metal.h>
NSArray<id<MTLBuffer>> *glm54_load(id<MTLDevice> device, const char *root, glm54_weights *weights);
#endif

bool glm54_open(const char *root, uint32_t capacity);
const float *glm54_step(uint32_t token, bool logits);
void glm54_close(void);

#endif
