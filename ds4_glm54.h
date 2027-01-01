#ifndef DS4_GLM54_H
#define DS4_GLM54_H

#include "ds4.h"

enum { GLM54_VOCAB = 154880, GLM54_LAYERS = 78, GLM54_EXPERTS = 256, GLM54_BATCH = 8 };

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
    glm54_span enorm, hnorm, eh, draft_norm;
    glm54_layer layer[GLM54_LAYERS + 1];
} glm54_weights;

#ifdef __OBJC__
#import <Metal/Metal.h>
NSArray<id<MTLBuffer>> *glm54_load(id<MTLDevice> device, const char *root, glm54_weights *weights, bool mtp);
#endif

bool glm54_open(const char *root, uint32_t capacity, bool mtp);
void glm54_reset(void);
void glm54_forget_prompt(void);
uint32_t glm54_prompt_position(void);
bool glm54_restore_prompt(uint32_t pos, float *logits);
const float *glm54_step(uint32_t token, bool logits);
int glm54_greedy(const float *logits);
/* A nonzero save count checkpoints the text prefix through that row of this batch. */
bool glm54_prefill(const int *ids, uint32_t count, const ds4_vision_span *images, uint32_t n_images,
                   uint32_t save, const float **logits);
int glm54_verify(int first, int *second, const float **logits);
bool glm54_encode_image(const char *root, const void *bytes, size_t size, ds4_vision_embedding *out,
                        char *err, size_t errlen);
void glm54_close(void);

#endif
