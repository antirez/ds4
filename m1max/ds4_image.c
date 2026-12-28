#include "cut.h"
#include "ds4_image.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int ds4_image_decode_memory(
        ds4_image *out,
        const uint8_t *encoded,
        size_t encoded_len,
        char *error,
        size_t error_cap) { CUT(240); }

int ds4_image_decode_file(
        ds4_image *out,
        const char *path,
        char *error,
        size_t error_cap) { CUT(287); }

void ds4_image_free(ds4_image *image) { CUT(327); }

int ds4_image_preprocess_glm53(
        ds4_image_patches *out,
        const ds4_image *image,
        uint32_t min_image_tokens,
        uint32_t max_image_tokens,
        char *error,
        size_t error_cap) { CUT(497); }

void ds4_image_patches_free(ds4_image_patches *patches) { CUT(613); }

int ds4_image_preprocess_deepseek4(
        ds4_deepseek4_image_patches *out, const ds4_image *image,
        char *error, size_t error_cap) { CUT(828); }

int ds4_image_preprocess_deepseek41(
        ds4_deepseek4_image_patches *out, const ds4_image *image,
        char *error, size_t error_cap) { CUT(834); }

int ds4_deepseek41_image_layout_build(
        ds4_deepseek4_image_layout *out, uint32_t height, uint32_t width,
        char *error, size_t error_cap) { CUT(840); }

int ds4_deepseek4_image_layout_build(
        ds4_deepseek4_image_layout *out,
        uint32_t grid_height,
        uint32_t grid_width,
        uint32_t start_pos,
        char *error,
        size_t error_cap) { CUT(876); }

void ds4_deepseek4_image_patches_free(ds4_deepseek4_image_patches *patches) { CUT(963); }

void ds4_deepseek4_image_layout_free(ds4_deepseek4_image_layout *layout) { CUT(969); }

int ds4_deepseek4_next_image_span(
        const int *tokens,
        uint32_t   token_count,
        uint32_t   vocab_size,
        uint32_t  *cursor,
        uint32_t  *block_start,
        uint32_t  *image_start,
        uint32_t  *image_end) { CUT(983); }

int ds4_deepseek4_prefill_chunk(
        const int *tokens,
        uint32_t   token_count,
        uint32_t   vocab_size,
        uint32_t   pos0,
        uint32_t   cap,
        uint32_t  *chunk) { CUT(1029); }

int ds4_deepseek4_attention_bounds(
        const int *tokens,
        uint32_t   token_count,
        uint32_t   vocab_size,
        uint32_t   pos0,
        uint32_t   n_raw,
        uint32_t   window,
        uint32_t  *bounds) { CUT(1064); }
