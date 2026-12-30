#include "ds4_image.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_layout(
        uint32_t height,
        uint32_t width,
        uint32_t start,
        const uint8_t *types,
        uint32_t type_count,
        const uint32_t *perm,
        uint32_t perm_count) {
    char error[160] = {0};
    ds4_deepseek4_image_layout layout = {0};
    if (!ds4_deepseek4_image_layout_build(
            &layout, height, width, start, error, sizeof(error))) {
        fprintf(stderr, "layout failed: %s\n", error);
        return 0;
    }
    int ok = layout.token_count == type_count &&
             layout.image_count == perm_count &&
             memcmp(layout.types, types, type_count) == 0 &&
             memcmp(layout.perm, perm,
                    (size_t)perm_count * sizeof(*perm)) == 0;
    if (!ok) fprintf(stderr, "layout differs for %ux%u at %u\n",
                     height, width, start);
    ds4_deepseek4_image_layout_free(&layout);
    return ok;
}

static int check_span_parser(void) {
    const int vocab = 100;
    const int tokens[] = {
        7,
        vocab + DS4_DEEPSEEK4_IMAGE_PAD,
        vocab + DS4_DEEPSEEK4_IMAGE_PAD,
        vocab + DS4_DEEPSEEK4_IMAGE_START,
        vocab + DS4_DEEPSEEK4_IMAGE,
        vocab + DS4_DEEPSEEK4_IMAGE_NEWLINE,
        vocab + DS4_DEEPSEEK4_IMAGE_END,
        8,
        vocab + DS4_DEEPSEEK4_IMAGE_START,
        vocab + DS4_DEEPSEEK4_IMAGE_PAD,
        vocab + DS4_DEEPSEEK4_IMAGE_END,
        9,
    };
    uint32_t cursor = 0, block = 0, start = 0, end = 0;
    int found = ds4_deepseek4_next_image_span(
            tokens, sizeof(tokens) / sizeof(tokens[0]), vocab,
            &cursor, &block, &start, &end);
    if (found != 1 || block != 1 || start != 3 || end != 6 || cursor != 7)
        return 0;
    found = ds4_deepseek4_next_image_span(
            tokens, sizeof(tokens) / sizeof(tokens[0]), vocab,
            &cursor, &block, &start, &end);
    if (found != 1 || block != 8 || start != 8 || end != 10 || cursor != 11)
        return 0;
    if (ds4_deepseek4_next_image_span(
            tokens, sizeof(tokens) / sizeof(tokens[0]), vocab,
            &cursor, &block, &start, &end) != 0) return 0;

    static const int malformed[][4] = {
        {100 + DS4_DEEPSEEK4_IMAGE_PAD, 4, 5, 6},
        {100 + DS4_DEEPSEEK4_IMAGE_START, 4,
         100 + DS4_DEEPSEEK4_IMAGE_END, 6},
        {100 + DS4_DEEPSEEK4_IMAGE_START,
         100 + DS4_DEEPSEEK4_IMAGE_START,
         100 + DS4_DEEPSEEK4_IMAGE_END, 6},
        {100 + DS4_DEEPSEEK4_IMAGE_START,
         100 + DS4_DEEPSEEK4_IMAGE, 6, 7},
        {100 + DS4_DEEPSEEK4_IMAGE_START,
         100 + DS4_DEEPSEEK4_IMAGE_END + 1, 6, 7},
    };
    for (size_t i = 0; i < sizeof(malformed) / sizeof(malformed[0]); i++) {
        cursor = 0;
        if (ds4_deepseek4_next_image_span(
                malformed[i], 4, vocab, &cursor,
                &block, &start, &end) != -1) return 0;
    }

    uint32_t chunk = 0;
    if (!ds4_deepseek4_prefill_chunk(
            tokens, sizeof(tokens) / sizeof(tokens[0]), vocab,
            0, 5, &chunk) || chunk != 1) return 0;
    if (!ds4_deepseek4_prefill_chunk(
            tokens, sizeof(tokens) / sizeof(tokens[0]), vocab,
            1, 6, &chunk) || chunk != 6) return 0;
    if (ds4_deepseek4_prefill_chunk(
            tokens, sizeof(tokens) / sizeof(tokens[0]), vocab,
            1, 5, &chunk)) return 0;
    if (ds4_deepseek4_prefill_chunk(
            tokens, sizeof(tokens) / sizeof(tokens[0]), vocab,
            4, 8, &chunk)) return 0;
    return 1;
}

static int check_attention_bounds(void) {
    const int vocab = 100;
    const int tokens[] = {
        7,
        vocab + DS4_DEEPSEEK4_IMAGE_PAD,
        vocab + DS4_DEEPSEEK4_IMAGE_START,
        vocab + DS4_DEEPSEEK4_IMAGE,
        vocab + DS4_DEEPSEEK4_IMAGE,
        vocab + DS4_DEEPSEEK4_IMAGE,
        vocab + DS4_DEEPSEEK4_IMAGE,
        vocab + DS4_DEEPSEEK4_IMAGE,
        vocab + DS4_DEEPSEEK4_IMAGE_END,
        8,
    };
    uint32_t bounds[sizeof(tokens) / sizeof(tokens[0]) * 2u];
    if (!ds4_deepseek4_attention_bounds(
            tokens, sizeof(tokens) / sizeof(tokens[0]), vocab,
            10u, 20u, 4u, bounds)) return 0;
    static const uint32_t expected[][2] = {
        {7, 10}, {8, 11}, {9, 18}, {10, 18}, {11, 18},
        {12, 18}, {12, 18}, {12, 18}, {12, 18}, {16, 19},
    };
    return memcmp(bounds, expected, sizeof(expected)) == 0;
}

/* A flat image must stay flat: the resampler normalizes by the tap sum, so
 * every content pixel keeps the source color exactly, whatever the scale or
 * the edge clamping, and only the gray canvas padding differs. This pins the
 * tap weights and the content placement inside the padded canvas. */
static int check_uniform_resample(uint32_t width, uint32_t height, uint8_t color) {
    ds4_image image = {.width = width, .height = height};
    image.rgb = malloc((size_t)width * height * 3u);
    if (!image.rgb) return 0;
    memset(image.rgb, color, (size_t)width * height * 3u);

    char error[160] = {0};
    ds4_deepseek4_image_patches patches = {0};
    if (!ds4_image_preprocess_deepseek4(&patches, &image, error, sizeof(error))) {
        fprintf(stderr, "uniform preprocess failed: %s\n", error);
        free(image.rgb);
        return 0;
    }
    const float content = (float)color / 127.5f - 1.0f;
    const float padding = 127.0f / 127.5f - 1.0f;
    const size_t values = (size_t)patches.patch_count * 3u * 14u * 14u;
    size_t content_values = 0;
    int ok = 1;
    for (size_t i = 0; ok && i < values; i++) {
        float value = patches.patches[i];
        if (fabsf(value - content) <= 1e-6f) content_values++;
        else if (fabsf(value - padding) > 1e-6f) ok = 0;
    }
    if (ok) {
        ok = content_values ==
             (size_t)patches.content_width * patches.content_height * 3u;
    }
    if (!ok) {
        fprintf(stderr, "uniform %ux%u resample lost the flat content area\n",
                width, height);
    }
    ds4_deepseek4_image_patches_free(&patches);
    free(image.rgb);
    return ok;
}

static int check_v41_grid(uint32_t w, uint32_t h) {
    ds4_image image = {.width = w, .height = h, .rgb = calloc((size_t)w*h, 3)};
    ds4_deepseek4_image_patches patches = {0};
    uint32_t cols, rows;
    char err[160];
    int ok = image.rgb &&
        ds4_deepseek41_image_grid(&image, &cols, &rows, err, sizeof(err)) &&
        ds4_image_preprocess_deepseek41(&patches, &image, err, sizeof(err)) &&
        cols == patches.llm_grid_width && rows == patches.llm_grid_height;
    ds4_deepseek4_image_patches_free(&patches);
    free(image.rgb);
    return ok;
}

static double ref_cubic_catmull_rom(double x) {
    const double a = -0.5;
    x = fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    return 0.0;
}

static void ref_resize_rgb_bicubic_2d(
        const uint8_t *src,
        uint32_t src_width,
        uint32_t src_height,
        float *dst,
        uint32_t dst_width,
        uint32_t dst_height,
        uint32_t dst_stride) {
    const double scale_x = (double)src_width / dst_width;
    const double scale_y = (double)src_height / dst_height;
    const double filter_x = scale_x >= 1.0 ? 1.0 / scale_x : 1.0;
    const double filter_y = scale_y >= 1.0 ? 1.0 / scale_y : 1.0;
    const double support_x = scale_x >= 1.0 ? 2.0 * scale_x : 2.0;
    const double support_y = scale_y >= 1.0 ? 2.0 * scale_y : 2.0;

    for (uint32_t dy = 0; dy < dst_height; dy++) {
        const double center_y = scale_y * ((double)dy + 0.5);
        int y0 = (int)(center_y - support_y + 0.5);
        int y1 = (int)(center_y + support_y + 0.5);
        if (y0 < 0) y0 = 0;
        if (y1 > (int)src_height) y1 = (int)src_height;
        for (uint32_t dx = 0; dx < dst_width; dx++) {
            const double center_x = scale_x * ((double)dx + 0.5);
            int x0 = (int)(center_x - support_x + 0.5);
            int x1 = (int)(center_x + support_x + 0.5);
            if (x0 < 0) x0 = 0;
            if (x1 > (int)src_width) x1 = (int)src_width;
            double sum[3] = {0.0, 0.0, 0.0};
            double weight_sum = 0.0;
            for (int iy = y0; iy < y1; iy++) {
                const double wy = ref_cubic_catmull_rom(
                        ((double)iy + 0.5 - center_y) * filter_y);
                for (int ix = x0; ix < x1; ix++) {
                    const double wx = ref_cubic_catmull_rom(
                            ((double)ix + 0.5 - center_x) * filter_x);
                    const double weight = wx * wy;
                    const uint8_t *pixel = src +
                        ((size_t)iy * src_width + (uint32_t)ix) * 3u;
                    sum[0] += pixel[0] * weight;
                    sum[1] += pixel[1] * weight;
                    sum[2] += pixel[2] * weight;
                    weight_sum += weight;
                }
            }
            float *out = dst + ((size_t)dy * dst_stride + dx) * 3u;
            for (unsigned c = 0; c < 3; c++) {
                double value = round(sum[c] / weight_sum);
                if (value < 0.0) value = 0.0;
                if (value > 255.0) value = 255.0;
                out[c] = (float)value;
            }
        }
    }
}

static uint8_t *make_test_pattern(uint32_t width, uint32_t height) {
    uint8_t *rgb = malloc((size_t)width * height * 3u);
    if (!rgb) return NULL;
    uint32_t state = 0x2468ace1u ^ (width * 2654435761u) ^ (height * 2246822519u);
    for (uint32_t y = 0; y < height; y++) {
        for (uint32_t x = 0; x < width; x++) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            uint8_t *pixel = rgb + ((size_t)y * width + x) * 3u;
            pixel[0] = (uint8_t)((x * 13u + y * 3u + (state & 31u)) & 255u);
            pixel[1] = (uint8_t)((x * 5u + y * 17u + ((state >> 8) & 31u)) & 255u);
            pixel[2] = (uint8_t)((x * 7u + y * 11u + ((state >> 16) & 31u)) & 255u);
        }
    }
    return rgb;
}

static int check_bicubic_parity_deepseek(uint32_t width, uint32_t height, int v41) {
    ds4_image image = {.width = width, .height = height};
    image.rgb = make_test_pattern(width, height);
    if (!image.rgb) return 0;

    char error[160] = {0};
    ds4_deepseek4_image_patches patches = {0};
    int ok = v41
        ? ds4_image_preprocess_deepseek41(&patches, &image, error, sizeof(error))
        : ds4_image_preprocess_deepseek4(&patches, &image, error, sizeof(error));
    if (!ok) {
        fprintf(stderr, "parity deepseek preprocess failed for %ux%u: %s\n",
                width, height, error);
        free(image.rgb);
        return 0;
    }

    const size_t canvas_values =
        (size_t)patches.padded_width * patches.padded_height * 3u;
    float *canvas = malloc(canvas_values * sizeof(*canvas));
    if (!canvas) {
        ds4_deepseek4_image_patches_free(&patches);
        free(image.rgb);
        return 0;
    }
    for (size_t i = 0; i < canvas_values; i++) canvas[i] = 127.0f;
    const int force_resize = !v41 && (uint64_t)width >= (uint64_t)height * 8u;
    const uint32_t offset_x = force_resize ? 0u
        : (uint32_t)lrint((patches.padded_width - patches.content_width) * 0.5);
    const uint32_t offset_y = force_resize ? 0u
        : (uint32_t)lrint((patches.padded_height - patches.content_height) * 0.5);
    ref_resize_rgb_bicubic_2d(
            image.rgb, width, height,
            canvas + ((size_t)offset_y * patches.padded_width + offset_x) * 3u,
            patches.content_width, patches.content_height, patches.padded_width);
    for (size_t i = 0; i < canvas_values; i++) {
        canvas[i] = canvas[i] / 127.5f - 1.0f;
    }

    const float max_step = 1.0f / 127.5f + 1e-5f;
    size_t index = 0, diffs = 0;
    for (uint32_t py = 0; ok && py < patches.grid_height; py++) {
        for (uint32_t px = 0; ok && px < patches.grid_width; px++) {
            for (uint32_t c = 0; ok && c < 3u; c++) {
                for (uint32_t y = 0; ok && y < 14u; y++) {
                    for (uint32_t x = 0; ok && x < 14u; x++) {
                        const float ref = canvas[((size_t)(py * 14u + y) *
                            patches.padded_width + px * 14u + x) * 3u + c];
                        const float got = patches.patches[index++];
                        const float diff = fabsf(got - ref);
                        if (diff > max_step) {
                            fprintf(stderr, "deepseek%s %ux%u mismatch: got=%f ref=%f\n",
                                    v41 ? "41" : "4", width, height, got, ref);
                            ok = 0;
                        } else if (diff > 1e-6f) {
                            diffs++;
                        }
                    }
                }
            }
        }
    }
    if (ok && diffs * 1000u > index + 1000u) {
        fprintf(stderr, "deepseek%s %ux%u too many tie diffs: %zu/%zu\n",
                v41 ? "41" : "4", width, height, diffs, index);
        ok = 0;
    }
    free(canvas);
    ds4_deepseek4_image_patches_free(&patches);
    free(image.rgb);
    return ok;
}

static int check_bicubic_parity_qwen4(
        uint32_t width, uint32_t height, uint32_t max_tokens) {
    ds4_image image = {.width = width, .height = height};
    image.rgb = make_test_pattern(width, height);
    if (!image.rgb) return 0;

    char error[160] = {0};
    ds4_image_patches patches = {0};
    if (!ds4_image_preprocess_qwen4(&patches, &image, 16u, max_tokens, error, sizeof(error))) {
        fprintf(stderr, "parity qwen4 preprocess failed for %ux%u: %s\n",
                width, height, error);
        free(image.rgb);
        return 0;
    }

    const size_t canvas_values =
        (size_t)patches.padded_width * patches.padded_height * 3u;
    float *canvas = malloc(canvas_values * sizeof(*canvas));
    if (!canvas) {
        ds4_image_patches_free(&patches);
        free(image.rgb);
        return 0;
    }
    ref_resize_rgb_bicubic_2d(
            image.rgb, width, height, canvas,
            patches.content_width, patches.content_height, patches.padded_width);
    for (size_t i = 0; i < canvas_values; i++) {
        canvas[i] = (canvas[i] / 255.0f - 0.5f) / 0.5f;
    }

    const float max_step = 2.0f / 255.0f + 1e-5f;
    int ok = 1;
    size_t index = 0, diffs = 0;
    for (uint32_t by = 0; ok && by < patches.grid_height / 2u; by++) {
        for (uint32_t bx = 0; ok && bx < patches.grid_width / 2u; bx++) {
            for (uint32_t my = 0; ok && my < 2u; my++) {
                for (uint32_t mx = 0; ok && mx < 2u; mx++) {
                    const uint32_t py = by * 2u + my, px = bx * 2u + mx;
                    for (uint32_t c = 0; ok && c < 3u; c++) {
                        for (uint32_t y = 0; ok && y < 16u; y++) {
                            for (uint32_t x = 0; ok && x < 16u; x++) {
                                const float ref = canvas[((size_t)(py * 16u + y) *
                                    patches.padded_width + px * 16u + x) * 3u + c];
                                const float got = patches.patches[index++];
                                const float diff = fabsf(got - ref);
                                if (diff > max_step) {
                                    fprintf(stderr, "qwen4 %ux%u mismatch: got=%f ref=%f\n",
                                            width, height, got, ref);
                                    ok = 0;
                                } else if (diff > 1e-6f) {
                                    diffs++;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (ok && diffs * 1000u > index + 1000u) {
        fprintf(stderr, "qwen4 %ux%u too many tie diffs: %zu/%zu\n",
                width, height, diffs, index);
        ok = 0;
    }
    free(canvas);
    ds4_image_patches_free(&patches);
    free(image.rgb);
    return ok;
}

static int check_bicubic_parity_glm53(uint32_t width, uint32_t height) {
    static const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    static const float stddev[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    ds4_image image = {.width = width, .height = height};
    image.rgb = make_test_pattern(width, height);
    if (!image.rgb) return 0;

    char error[160] = {0};
    ds4_image_patches patches = {0};
    if (!ds4_image_preprocess_glm53(&patches, &image, 16u, 256u, error, sizeof(error))) {
        fprintf(stderr, "parity glm53 preprocess failed for %ux%u: %s\n",
                width, height, error);
        free(image.rgb);
        return 0;
    }

    const size_t canvas_values =
        (size_t)patches.padded_width * patches.padded_height * 3u;
    float *canvas = calloc(canvas_values, sizeof(*canvas));
    if (!canvas) {
        ds4_image_patches_free(&patches);
        free(image.rgb);
        return 0;
    }
    ref_resize_rgb_bicubic_2d(
            image.rgb, width, height, canvas,
            patches.content_width, patches.content_height, patches.padded_width);
    for (uint32_t y = 0; y < patches.padded_height; y++) {
        for (uint32_t x = 0; x < patches.padded_width; x++) {
            float *pixel = canvas + ((size_t)y * patches.padded_width + x) * 3u;
            for (unsigned c = 0; c < 3; c++) {
                float value = (x < patches.content_width && y < patches.content_height)
                    ? pixel[c] : 0.0f;
                pixel[c] = (value / 255.0f - mean[c]) / stddev[c];
            }
        }
    }

    const float max_step = 1.0f / (255.0f * 0.261f) + 1e-4f;
    int ok = 1;
    size_t index = 0, diffs = 0;
    for (uint32_t by = 0; ok && by < patches.grid_height / 2u; by++) {
        for (uint32_t bx = 0; ok && bx < patches.grid_width / 2u; bx++) {
            for (uint32_t my = 0; ok && my < 2u; my++) {
                for (uint32_t mx = 0; ok && mx < 2u; mx++) {
                    const uint32_t py = by * 2u + my, px = bx * 2u + mx;
                    for (uint32_t c = 0; ok && c < 3u; c++) {
                        for (uint32_t t = 0; ok && t < 2u; t++) {
                            (void)t;
                            for (uint32_t y = 0; ok && y < 14u; y++) {
                                for (uint32_t x = 0; ok && x < 14u; x++) {
                                    const float ref = canvas[((size_t)(py * 14u + y) *
                                        patches.padded_width + px * 14u + x) * 3u + c];
                                    const float got = patches.patches[index++];
                                    const float diff = fabsf(got - ref);
                                    if (diff > max_step) {
                                        fprintf(stderr, "glm53 %ux%u mismatch: got=%f ref=%f\n",
                                                width, height, got, ref);
                                        ok = 0;
                                    } else if (diff > 1e-5f) {
                                        diffs++;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (ok && diffs * 1000u > index + 1000u) {
        fprintf(stderr, "glm53 %ux%u too many tie diffs: %zu/%zu\n",
                width, height, diffs, index);
        ok = 0;
    }
    free(canvas);
    ds4_image_patches_free(&patches);
    free(image.rgb);
    return ok;
}

int main(void) {
    if (!check_v41_grid(37, 19) || !check_v41_grid(640, 480) ||
        !check_v41_grid(1920, 1440) || !check_v41_grid(1350, 1920)) return 1;
    static const uint8_t types_a[] = {
        1, 1, 1, 0, 2, 2, 2, 2, 2, 2, 3, 3, 4,
    };
    static const uint32_t perm_a[] = {0, 3, 1, 4, 2, 5};
    static const uint8_t types_b[] = {
        1, 1, 0, 2, 2, 2, 2, 3, 3, 2, 1, 2, 1, 3, 1, 4,
    };
    static const uint32_t perm_b[] = {0, 2, 1, 3, 4, 5};
    static const uint8_t types_c[] = {0, 2, 1, 3, 1, 4};
    static const uint32_t perm_c[] = {0};
    if (!check_layout(2, 3, 0, types_a, sizeof(types_a),
                      perm_a, sizeof(perm_a) / sizeof(perm_a[0])) ||
        !check_layout(3, 2, 5, types_b, sizeof(types_b),
                      perm_b, sizeof(perm_b) / sizeof(perm_b[0])) ||
        !check_layout(1, 1, 3, types_c, sizeof(types_c),
                      perm_c, sizeof(perm_c) / sizeof(perm_c[0])) ||
        !check_span_parser() ||
        !check_attention_bounds() ||
        !check_uniform_resample(613, 409, 200) ||
        !check_uniform_resample(90, 70, 31) ||
        !check_uniform_resample(1900, 137, 96) ||
        !check_uniform_resample(1, 1, 42) ||
        !check_uniform_resample(1, 19, 173) ||
        !check_uniform_resample(19, 1, 211) ||
        !check_uniform_resample(1280, 720, 128) ||
        !check_bicubic_parity_deepseek(1, 1, 0) ||
        !check_bicubic_parity_deepseek(1, 19, 0) ||
        !check_bicubic_parity_deepseek(19, 1, 0) ||
        !check_bicubic_parity_deepseek(17, 9, 0) ||
        !check_bicubic_parity_deepseek(64, 48, 0) ||
        !check_bicubic_parity_deepseek(613, 409, 0) ||
        !check_bicubic_parity_deepseek(1280, 720, 0) ||
        !check_bicubic_parity_deepseek(1900, 137, 0) ||
        !check_bicubic_parity_deepseek(9, 401, 0) ||
        !check_bicubic_parity_deepseek(960, 540, 1) ||
        !check_bicubic_parity_qwen4(640, 480, 256u) ||
        !check_bicubic_parity_qwen4(960, 720, 64u) ||
        !check_bicubic_parity_qwen4(48, 96, 256u) ||
        !check_bicubic_parity_glm53(800, 500) ||
        !check_bicubic_parity_glm53(35, 21)) {
        return 1;
    }

    ds4_image image = {
        .width = 17,
        .height = 9,
    };
    image.rgb = malloc((size_t)image.width * image.height * 3u);
    if (!image.rgb) return 1;
    for (uint32_t y = 0; y < image.height; y++) {
        for (uint32_t x = 0; x < image.width; x++) {
            uint8_t *pixel = image.rgb + ((size_t)y * image.width + x) * 3u;
            pixel[0] = (uint8_t)(x * 13u + y * 3u);
            pixel[1] = (uint8_t)(x * 5u + y * 17u);
            pixel[2] = (uint8_t)(x * 7u + y * 11u);
        }
    }
    char error[160] = {0};
    ds4_deepseek4_image_patches patches = {0};
    if (!ds4_image_preprocess_deepseek4(
            &patches, &image, error, sizeof(error))) {
        fprintf(stderr, "preprocess failed: %s\n", error);
        free(image.rgb);
        return 1;
    }
    int ok = patches.padded_width == 532u &&
             patches.padded_height == 280u &&
             patches.content_width == 529u &&
             patches.content_height == 280u &&
             patches.grid_width == 38u &&
             patches.grid_height == 20u &&
             patches.llm_grid_width == 13u &&
             patches.llm_grid_height == 7u &&
             patches.patch_count == 760u;
    const size_t values = (size_t)patches.patch_count * 588u;
    for (size_t i = 0; ok && i < values; i++) {
        ok = isfinite(patches.patches[i]) &&
             patches.patches[i] >= -1.00001f &&
             patches.patches[i] <= 1.00001f;
    }
    if (!ok) fprintf(stderr, "DeepSeek preprocessing dimensions or values differ\n");
    ds4_deepseek4_image_patches_free(&patches);
    free(image.rgb);
    return ok ? 0 : 1;
}
