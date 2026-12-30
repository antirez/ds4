#include "ds4_image.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JPEG_IMPLEMENTATION
#define PNG_IMPLEMENTATION
#include "third_party/iris/jpeg.h"
#include "third_party/iris/png.h"

typedef struct {
    uint32_t state[8];
    uint64_t bytes;
    uint8_t block[64];
    size_t used;
} ds4_sha256;

static const uint32_t ds4_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

static uint32_t ds4_rotr32(uint32_t value, unsigned bits) {
    return (value >> bits) | (value << (32u - bits));
}

static void ds4_sha256_block(ds4_sha256 *sha, const uint8_t block[64]) {
    uint32_t w[64];
    for (unsigned i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (unsigned i = 16; i < 64; i++) {
        uint32_t s0 = ds4_rotr32(w[i - 15], 7) ^ ds4_rotr32(w[i - 15], 18) ^
                      (w[i - 15] >> 3);
        uint32_t s1 = ds4_rotr32(w[i - 2], 17) ^ ds4_rotr32(w[i - 2], 19) ^
                      (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = sha->state[0], b = sha->state[1];
    uint32_t c = sha->state[2], d = sha->state[3];
    uint32_t e = sha->state[4], f = sha->state[5];
    uint32_t g = sha->state[6], h = sha->state[7];
    for (unsigned i = 0; i < 64; i++) {
        uint32_t s1 = ds4_rotr32(e, 6) ^ ds4_rotr32(e, 11) ^ ds4_rotr32(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + s1 + ch + ds4_sha256_k[i] + w[i];
        uint32_t s0 = ds4_rotr32(a, 2) ^ ds4_rotr32(a, 13) ^ ds4_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    sha->state[0] += a; sha->state[1] += b;
    sha->state[2] += c; sha->state[3] += d;
    sha->state[4] += e; sha->state[5] += f;
    sha->state[6] += g; sha->state[7] += h;
}

static void ds4_sha256_init(ds4_sha256 *sha) {
    static const uint32_t initial[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    memcpy(sha->state, initial, sizeof(initial));
    sha->bytes = 0;
    sha->used = 0;
}

static void ds4_sha256_update(ds4_sha256 *sha, const void *data, size_t len) {
    const uint8_t *p = data;
    sha->bytes += len;
    while (len) {
        size_t take = 64 - sha->used;
        if (take > len) take = len;
        memcpy(sha->block + sha->used, p, take);
        sha->used += take;
        p += take;
        len -= take;
        if (sha->used == 64) {
            ds4_sha256_block(sha, sha->block);
            sha->used = 0;
        }
    }
}

static void ds4_sha256_final(ds4_sha256 *sha, uint8_t out[32]) {
    uint64_t bits = sha->bytes * 8u;
    sha->block[sha->used++] = 0x80;
    if (sha->used > 56) {
        memset(sha->block + sha->used, 0, 64 - sha->used);
        ds4_sha256_block(sha, sha->block);
        sha->used = 0;
    }
    memset(sha->block + sha->used, 0, 56 - sha->used);
    for (unsigned i = 0; i < 8; i++) {
        sha->block[63 - i] = (uint8_t)(bits >> (i * 8));
    }
    ds4_sha256_block(sha, sha->block);
    for (unsigned i = 0; i < 8; i++) {
        out[i * 4] = (uint8_t)(sha->state[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(sha->state[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(sha->state[i] >> 8);
        out[i * 4 + 3] = (uint8_t)sha->state[i];
    }
}

static void ds4_image_error(char *error, size_t cap, const char *message) {
    if (!error || cap == 0) return;
    snprintf(error, cap, "%s", message);
}

static uint16_t ds4_exif_u16(const uint8_t *p, int little) {
    return little ? (uint16_t)(p[0] | (p[1] << 8))
                  : (uint16_t)((p[0] << 8) | p[1]);
}

static uint32_t ds4_exif_u32(const uint8_t *p, int little) {
    if (little) {
        return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
               ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    }
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static int ds4_jpeg_orientation(const uint8_t *data, size_t len) {
    size_t pos = 2;
    while (pos + 4 <= len && data[pos] == 0xff) {
        uint8_t marker = data[pos + 1];
        pos += 2;
        if (marker == 0xd8 || (marker >= 0xd0 && marker <= 0xd9)) continue;
        if (pos + 2 > len) break;
        size_t segment = ((size_t)data[pos] << 8) | data[pos + 1];
        if (segment < 2 || segment > len - pos) break;
        if (marker == 0xe1 && segment >= 14 &&
            memcmp(data + pos + 2, "Exif\0\0", 6) == 0) {
            const uint8_t *tiff = data + pos + 8;
            size_t tiff_len = segment - 8;
            if (tiff_len < 8) break;
            int little = tiff[0] == 'I' && tiff[1] == 'I';
            int big = tiff[0] == 'M' && tiff[1] == 'M';
            if ((!little && !big) || ds4_exif_u16(tiff + 2, little) != 42) break;
            uint32_t ifd = ds4_exif_u32(tiff + 4, little);
            if (ifd > tiff_len || tiff_len - ifd < 2) break;
            uint16_t count = ds4_exif_u16(tiff + ifd, little);
            size_t entries = (size_t)count * 12;
            if (entries > tiff_len - ifd - 2) break;
            for (uint16_t i = 0; i < count; i++) {
                const uint8_t *entry = tiff + ifd + 2 + (size_t)i * 12;
                if (ds4_exif_u16(entry, little) == 0x0112 &&
                    ds4_exif_u16(entry + 2, little) == 3 &&
                    ds4_exif_u32(entry + 4, little) == 1) {
                    int orientation = ds4_exif_u16(entry + 8, little);
                    return orientation >= 1 && orientation <= 8 ? orientation : 1;
                }
            }
        }
        if (marker == 0xda) break;
        pos += segment;
    }
    return 1;
}

static int ds4_oriented_rgb(
        ds4_image *out,
        const uint8_t *pixels,
        uint32_t width,
        uint32_t height,
        uint32_t channels,
        int orientation) {
    uint32_t out_width = orientation >= 5 ? height : width;
    uint32_t out_height = orientation >= 5 ? width : height;
    size_t bytes = (size_t)out_width * out_height * 3;
    uint8_t *rgb = malloc(bytes);
    if (!rgb) return 0;

    for (uint32_t y = 0; y < height; y++) {
        for (uint32_t x = 0; x < width; x++) {
            uint32_t ox = x, oy = y;
            switch (orientation) {
                case 2: ox = width - 1 - x; break;
                case 3: ox = width - 1 - x; oy = height - 1 - y; break;
                case 4: oy = height - 1 - y; break;
                case 5: ox = y; oy = x; break;
                case 6: ox = height - 1 - y; oy = x; break;
                case 7: ox = height - 1 - y; oy = width - 1 - x; break;
                case 8: ox = y; oy = width - 1 - x; break;
                default: break;
            }
            const uint8_t *src = pixels + ((size_t)y * width + x) * channels;
            uint8_t *dst = rgb + ((size_t)oy * out_width + ox) * 3;
            if (channels < 3) {
                dst[0] = dst[1] = dst[2] = src[0];
            } else {
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
            }
        }
    }

    out->width = out_width;
    out->height = out_height;
    out->rgb = rgb;
    ds4_sha256 sha;
    ds4_sha256_init(&sha);
    ds4_sha256_update(&sha, &out_width, sizeof(out_width));
    ds4_sha256_update(&sha, &out_height, sizeof(out_height));
    ds4_sha256_update(&sha, rgb, bytes);
    ds4_sha256_final(&sha, out->fingerprint);
    return 1;
}

int ds4_image_decode_memory(
        ds4_image *out,
        const uint8_t *encoded,
        size_t encoded_len,
        char *error,
        size_t error_cap) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!encoded || encoded_len == 0 || encoded_len > DS4_IMAGE_MAX_ENCODED_BYTES) {
        ds4_image_error(error, error_cap, "image is empty or exceeds the 64 MiB encoded limit");
        return 0;
    }

    if (encoded_len >= 8 &&
        memcmp(encoded, "\x89PNG\r\n\x1a\n", 8) == 0) {
        png_image *decoded = png_load_mem(encoded, encoded_len);
        if (!decoded) {
            ds4_image_error(error, error_cap, "invalid or unsupported PNG image");
            return 0;
        }
        int ok = ds4_oriented_rgb(out, decoded->data,
                                  (uint32_t)decoded->width,
                                  (uint32_t)decoded->height,
                                  (uint32_t)decoded->channels, 1);
        png_free(decoded);
        if (!ok) ds4_image_error(error, error_cap, "unable to allocate decoded PNG pixels");
        return ok;
    }
    if (encoded_len >= 2 && encoded[0] == 0xff && encoded[1] == 0xd8) {
        jpeg_image *decoded = jpeg_load_mem(encoded, encoded_len);
        if (!decoded) {
            ds4_image_error(error, error_cap, "invalid or unsupported JPEG image");
            return 0;
        }
        int orientation = ds4_jpeg_orientation(encoded, encoded_len);
        int ok = ds4_oriented_rgb(out, decoded->data,
                                  (uint32_t)decoded->width,
                                  (uint32_t)decoded->height,
                                  (uint32_t)decoded->channels, orientation);
        jpeg_free(decoded);
        if (!ok) ds4_image_error(error, error_cap, "unable to allocate decoded JPEG pixels");
        return ok;
    }

    ds4_image_error(error, error_cap, "image must be JPEG or PNG");
    return 0;
}

int ds4_image_read_file(const char *path, uint8_t **bytes, size_t *size,
                        char *error, size_t error_cap) {
    if (!bytes || !size || !path || !path[0]) {
        ds4_image_error(error, error_cap, "image path is empty");
        return 0;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        if (error && error_cap) snprintf(error, error_cap, "%s: %s", path, strerror(errno));
        return 0;
    }
    if (fseek(fp, 0, SEEK_END) != 0) goto io_error;
    long end = ftell(fp);
    if (end <= 0 || (unsigned long)end > DS4_IMAGE_MAX_ENCODED_BYTES) {
        fclose(fp);
        ds4_image_error(error, error_cap, "image is empty or exceeds the 64 MiB encoded limit");
        return 0;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) goto io_error;
    size_t len = (size_t)end;
    uint8_t *data = malloc(len);
    if (!data) {
        fclose(fp);
        ds4_image_error(error, error_cap, "unable to allocate encoded image buffer");
        return 0;
    }
    if (fread(data, 1, len, fp) != len) {
        free(data);
        goto io_error;
    }
    fclose(fp);
    *bytes = data;
    *size = len;
    return 1;

io_error:
    if (error && error_cap) snprintf(error, error_cap, "%s: %s", path, strerror(errno));
    fclose(fp);
    return 0;
}

int ds4_image_decode_file(
        ds4_image *out,
        const char *path,
        char *error,
        size_t error_cap) {
    uint8_t *data;
    size_t len;
    if (!ds4_image_read_file(path, &data, &len, error, error_cap)) return 0;
    int ok = ds4_image_decode_memory(out, data, len, error, error_cap);
    free(data);
    return ok;
}

void ds4_image_free(ds4_image *image) {
    if (!image) return;
    free(image->rgb);
    memset(image, 0, sizeof(*image));
}

static uint32_t ds4_align_u32(uint32_t value, uint32_t factor) {
    return (value + factor - 1) / factor * factor;
}

static int ds4_glm53_smart_resize(
        uint32_t height,
        uint32_t width,
        uint32_t min_tokens,
        uint32_t max_tokens,
        uint32_t *target_height,
        uint32_t *target_width) {
    const uint32_t temporal = 2, factor = 28;
    uint64_t pixels_per_token = (uint64_t)temporal * factor * factor;
    uint64_t min_pixels = (uint64_t)min_tokens * pixels_per_token;
    uint64_t max_pixels = (uint64_t)max_tokens * pixels_per_token;
    uint32_t aligned_height = ds4_align_u32(height, factor);
    uint32_t aligned_width = ds4_align_u32(width, factor);
    uint64_t budget = (uint64_t)temporal * aligned_height * aligned_width;

    if (budget < min_pixels) {
        double scale = sqrt((double)min_pixels /
                            ((double)temporal * height * width));
        aligned_height = ds4_align_u32((uint32_t)ceil(height * scale), factor);
        aligned_width = ds4_align_u32((uint32_t)ceil(width * scale), factor);
        budget = (uint64_t)temporal * aligned_height * aligned_width;
    }
    if (budget > max_pixels) {
        if (max_pixels < (uint64_t)temporal * factor * factor) return 0;
        uint32_t low = 1, high = height;
        aligned_height = aligned_width = factor;
        while (low <= high) {
            uint32_t content_height = low + (high - low) / 2;
            uint32_t content_width = (uint32_t)floor(
                    (double)width * content_height / height);
            if (content_width < 1) content_width = 1;
            uint32_t candidate_height = ds4_align_u32(content_height, factor);
            uint32_t candidate_width = ds4_align_u32(content_width, factor);
            uint64_t candidate = (uint64_t)temporal * candidate_height * candidate_width;
            if (candidate <= max_pixels) {
                aligned_height = candidate_height;
                aligned_width = candidate_width;
                low = content_height + 1;
            } else {
                high = content_height - 1;
            }
        }
    }
    *target_height = aligned_height;
    *target_width = aligned_width;
    return 1;
}

static double ds4_cubic(double x, double a) {
    x = fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    return 0.0;
}

typedef struct {
    int *t0;
    int *t1;
    size_t *off;
    double *weights;
    int max_taps;
} ds4_bicubic_axis;

static void ds4_bicubic_axis_free(ds4_bicubic_axis *axis) {
    free(axis->t0);
    free(axis->t1);
    free(axis->off);
    free(axis->weights);
    memset(axis, 0, sizeof(*axis));
}

static int ds4_bicubic_axis_build(
        ds4_bicubic_axis *axis,
        uint32_t src_len,
        uint32_t dst_len) {
    memset(axis, 0, sizeof(*axis));
    axis->t0 = malloc((size_t)dst_len * sizeof(*axis->t0));
    axis->t1 = malloc((size_t)dst_len * sizeof(*axis->t1));
    axis->off = malloc((size_t)dst_len * sizeof(*axis->off));
    if (!axis->t0 || !axis->t1 || !axis->off) {
        ds4_bicubic_axis_free(axis);
        return 0;
    }

    const double scale = (double)src_len / dst_len;
    const double filter = scale >= 1.0 ? 1.0 / scale : 1.0;
    const double support = scale >= 1.0 ? 2.0 * scale : 2.0;
    size_t total_taps = 0;
    int max_taps = 0;

    for (uint32_t d = 0; d < dst_len; d++) {
        const double center = scale * ((double)d + 0.5);
        int i0 = (int)(center - support + 0.5);
        int i1 = (int)(center + support + 0.5);
        if (i0 < 0) i0 = 0;
        if (i1 > (int)src_len) i1 = (int)src_len;
        const int count = i1 > i0 ? i1 - i0 : 0;
        axis->t0[d] = i0;
        axis->t1[d] = i1;
        axis->off[d] = total_taps;
        total_taps += (size_t)count;
        if (count > max_taps) max_taps = count;
    }

    axis->max_taps = max_taps;
    axis->weights = malloc((total_taps > 0 ? total_taps : 1u) * sizeof(*axis->weights));
    if (!axis->weights) {
        ds4_bicubic_axis_free(axis);
        return 0;
    }

    for (uint32_t d = 0; d < dst_len; d++) {
        const double center = scale * ((double)d + 0.5);
        const int i0 = axis->t0[d];
        const int count = axis->t1[d] - i0;
        double *w = axis->weights + axis->off[d];
        double wsum = 0.0;
        for (int k = 0; k < count; k++) {
            const double wk = ds4_cubic(((double)(i0 + k) + 0.5 - center) * filter, -0.5);
            w[k] = wk;
            wsum += wk;
        }
        if (wsum != 0.0) {
            const double inv_wsum = 1.0 / wsum;
            for (int k = 0; k < count; k++) w[k] *= inv_wsum;
        } else {
            for (int k = 0; k < count; k++) w[k] = 0.0;
        }
    }
    return 1;
}

static void ds4_bicubic_horiz_row(
        const uint8_t *restrict src_row,
        uint32_t src_width,
        double *restrict src_r,
        double *restrict src_g,
        double *restrict src_b,
        double *restrict hrow,
        uint32_t dst_width,
        const ds4_bicubic_axis *ax_x) {
    /* Deinterleave one RGB source row into unit-stride double channels once so
     * the horizontal tap dot products vectorize cleanly across all channels. */
    for (uint32_t x = 0; x < src_width; x++) {
        src_r[x] = (double)src_row[(size_t)x * 3u + 0u];
        src_g[x] = (double)src_row[(size_t)x * 3u + 1u];
        src_b[x] = (double)src_row[(size_t)x * 3u + 2u];
    }
    for (uint32_t dx = 0; dx < dst_width; dx++) {
        const int x0 = ax_x->t0[dx];
        const int count = ax_x->t1[dx] - x0;
        const double *w = ax_x->weights + ax_x->off[dx];
        const double *r = src_r + x0;
        const double *g = src_g + x0;
        const double *b = src_b + x0;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (int k = 0; k < count; k++) {
            const double wk = w[k];
            s0 += r[k] * wk;
            s1 += g[k] * wk;
            s2 += b[k] * wk;
        }
        double *out = hrow + (size_t)dx * 3u;
        out[0] = s0;
        out[1] = s1;
        out[2] = s2;
    }
}

static void ds4_bicubic_vert_scale(
        double *restrict acc,
        const double *restrict hrow,
        size_t count,
        double wy) {
    for (size_t i = 0; i < count; i++) acc[i] = hrow[i] * wy;
}

static void ds4_bicubic_vert_axpy(
        double *restrict acc,
        const double *restrict hrow,
        size_t count,
        double wy) {
    for (size_t i = 0; i < count; i++) acc[i] += hrow[i] * wy;
}

static void ds4_bicubic_finalize_row(
        const double *restrict acc,
        float *restrict dst_row,
        size_t count) {
    for (size_t i = 0; i < count; i++) {
        double value = round(acc[i]);
        if (value < 0.0) value = 0.0;
        if (value > 255.0) value = 255.0;
        dst_row[i] = (float)value;
    }
}

typedef struct {
    const uint8_t *src;
    float *dst;
    uint32_t src_width, src_height, dst_width, dst_height, dst_stride;
    uint32_t first_y, end_y;
    const ds4_bicubic_axis *ax_x;
    const ds4_bicubic_axis *ax_y;
} ds4_resize_rows;

static void ds4_resize_bicubic_rows_2d(const ds4_resize_rows *rows) {
    const uint8_t *src = rows->src;
    float *dst = rows->dst;
    const uint32_t src_width = rows->src_width, src_height = rows->src_height;
    const uint32_t dst_width = rows->dst_width, dst_height = rows->dst_height;
    const uint32_t dst_stride = rows->dst_stride;
    double scale_x = (double)src_width / dst_width;
    double scale_y = (double)src_height / dst_height;
    double filter_x = scale_x >= 1.0 ? 1.0 / scale_x : 1.0;
    double filter_y = scale_y >= 1.0 ? 1.0 / scale_y : 1.0;
    double support_x = scale_x >= 1.0 ? 2.0 * scale_x : 2.0;
    double support_y = scale_y >= 1.0 ? 2.0 * scale_y : 2.0;

    for (uint32_t dy = rows->first_y; dy < rows->end_y; dy++) {
        double center_y = scale_y * ((double)dy + 0.5);
        int y0 = (int)(center_y - support_y + 0.5);
        int y1 = (int)(center_y + support_y + 0.5);
        if (y0 < 0) y0 = 0;
        if (y1 > (int)src_height) y1 = (int)src_height;
        for (uint32_t dx = 0; dx < dst_width; dx++) {
            double center_x = scale_x * ((double)dx + 0.5);
            int x0 = (int)(center_x - support_x + 0.5);
            int x1 = (int)(center_x + support_x + 0.5);
            if (x0 < 0) x0 = 0;
            if (x1 > (int)src_width) x1 = (int)src_width;
            double sum[3] = {0, 0, 0};
            double weight_sum = 0;
            for (int iy = y0; iy < y1; iy++) {
                double wy = ds4_cubic(((double)iy + 0.5 - center_y) * filter_y,
                                      -0.5);
                for (int ix = x0; ix < x1; ix++) {
                    double wx = ds4_cubic(((double)ix + 0.5 - center_x) * filter_x,
                                          -0.5);
                    double weight = wx * wy;
                    const uint8_t *pixel = src +
                        ((size_t)iy * src_width + (uint32_t)ix) * 3;
                    sum[0] += pixel[0] * weight;
                    sum[1] += pixel[1] * weight;
                    sum[2] += pixel[2] * weight;
                    weight_sum += weight;
                }
            }
            float *pixel = dst + ((size_t)dy * dst_stride + dx) * 3;
            for (unsigned c = 0; c < 3; c++) {
                double value = round(sum[c] / weight_sum);
                if (value < 0.0) value = 0.0;
                if (value > 255.0) value = 255.0;
                pixel[c] = (float)value;
            }
        }
    }
}

static void *ds4_resize_bicubic_rows(void *context) {
    const ds4_resize_rows *rows = context;
    if (rows->first_y >= rows->end_y) return NULL;
    if (!rows->ax_x || !rows->ax_y) {
        ds4_resize_bicubic_rows_2d(rows);
        return NULL;
    }

    const uint8_t *src = rows->src;
    float *dst = rows->dst;
    const uint32_t src_width = rows->src_width;
    const uint32_t dst_width = rows->dst_width;
    const uint32_t dst_stride = rows->dst_stride;
    const ds4_bicubic_axis *ax_x = rows->ax_x;
    const ds4_bicubic_axis *ax_y = rows->ax_y;
    const size_t src_row_bytes = (size_t)src_width * 3u;
    const size_t row_vals = (size_t)dst_width * 3u;

    /* For upscaling and mild downscaling (<= 8 vertical taps), cache the
     * small sliding window of horizontally filtered source rows in a ring. */
    const size_t planar_vals = (size_t)src_width * 3u;
    if (ax_y->max_taps <= 8) {
        const size_t ring_cap = ax_y->max_taps > 0 ? (size_t)ax_y->max_taps : 1u;
        double *scratch = malloc(((ring_cap + 1u) * row_vals + planar_vals) * sizeof(*scratch));
        if (!scratch) {
            ds4_resize_bicubic_rows_2d(rows);
            return NULL;
        }
        double *acc = scratch;
        double *ring = acc + row_vals;
        double *src_r = ring + ring_cap * row_vals;
        double *src_g = src_r + src_width;
        double *src_b = src_g + src_width;
        int cached_end = ax_y->t0[rows->first_y];

        for (uint32_t dy = rows->first_y; dy < rows->end_y; dy++) {
            const int y0 = ax_y->t0[dy];
            const int y1 = ax_y->t1[dy];
            if (cached_end < y0) cached_end = y0;
            while (cached_end < y1) {
                double *hrow = ring + ((size_t)cached_end % ring_cap) * row_vals;
                ds4_bicubic_horiz_row(src + (size_t)cached_end * src_row_bytes,
                                      src_width, src_r, src_g, src_b,
                                      hrow, dst_width, ax_x);
                cached_end++;
            }
            const double *wy = ax_y->weights + ax_y->off[dy];
            if (y0 < y1) {
                const double *hrow0 = ring + ((size_t)y0 % ring_cap) * row_vals;
                ds4_bicubic_vert_scale(acc, hrow0, row_vals, wy[0]);
                for (int iy = y0 + 1; iy < y1; iy++) {
                    const double *hrow = ring + ((size_t)iy % ring_cap) * row_vals;
                    ds4_bicubic_vert_axpy(acc, hrow, row_vals, wy[iy - y0]);
                }
            } else {
                memset(acc, 0, row_vals * sizeof(*acc));
            }
            ds4_bicubic_finalize_row(acc, dst + (size_t)dy * dst_stride * 3u, row_vals);
        }
        free(scratch);
        return NULL;
    }

    /* For heavier downscaling (> 8 vertical taps), stream each source row once
     * into a small ring of active output accumulators (at most 5-6 active rows
     * for any scale_y >= 1.0, keeping working memory O(dst_width) in L2). */
    const int y_start = ax_y->t0[rows->first_y];
    const int y_end = ax_y->t1[rows->end_y - 1u];
    size_t acc_cap = 1u;
    {
        uint32_t lo = rows->first_y, hi = rows->first_y;
        for (int iy = y_start; iy < y_end; iy++) {
            while (lo < hi && ax_y->t1[lo] <= iy) lo++;
            while (hi < rows->end_y && ax_y->t0[hi] <= iy) hi++;
            if ((size_t)(hi - lo) > acc_cap) acc_cap = (size_t)(hi - lo);
        }
    }

    double *scratch = malloc(((acc_cap + 1u) * row_vals + planar_vals) * sizeof(*scratch));
    if (!scratch) {
        ds4_resize_bicubic_rows_2d(rows);
        return NULL;
    }
    double *hrow = scratch;
    double *acc_ring = hrow + row_vals;
    double *src_r = acc_ring + acc_cap * row_vals;
    double *src_g = src_r + src_width;
    double *src_b = src_g + src_width;

    uint32_t lo = rows->first_y, hi = rows->first_y;
    for (int iy = y_start; iy < y_end; iy++) {
        while (lo < hi && ax_y->t1[lo] <= iy) {
            const double *acc = acc_ring + ((size_t)lo % acc_cap) * row_vals;
            ds4_bicubic_finalize_row(acc, dst + (size_t)lo * dst_stride * 3u, row_vals);
            lo++;
        }
        while (hi < rows->end_y && ax_y->t0[hi] <= iy) {
            if (ax_y->t1[hi] <= iy) {
                double *acc = acc_ring + ((size_t)hi % acc_cap) * row_vals;
                memset(acc, 0, row_vals * sizeof(*acc));
            }
            hi++;
        }
        if (lo == hi) continue;

        ds4_bicubic_horiz_row(src + (size_t)iy * src_row_bytes,
                              src_width, src_r, src_g, src_b,
                              hrow, dst_width, ax_x);
        for (uint32_t dy = lo; dy < hi; dy++) {
            const int y0 = ax_y->t0[dy];
            if (iy >= ax_y->t1[dy]) continue;
            const double wy = ax_y->weights[ax_y->off[dy] + (size_t)(iy - y0)];
            double *acc = acc_ring + ((size_t)dy % acc_cap) * row_vals;
            if (iy == y0) ds4_bicubic_vert_scale(acc, hrow, row_vals, wy);
            else ds4_bicubic_vert_axpy(acc, hrow, row_vals, wy);
        }
    }
    while (lo < hi) {
        const double *acc = acc_ring + ((size_t)lo % acc_cap) * row_vals;
        ds4_bicubic_finalize_row(acc, dst + (size_t)lo * dst_stride * 3u, row_vals);
        lo++;
    }
    while (hi < rows->end_y) {
        memset(dst + (size_t)hi * dst_stride * 3u, 0, row_vals * sizeof(*dst));
        hi++;
    }
    free(scratch);
    return NULL;
}

static void ds4_resize_rgb_bicubic(
        const uint8_t *src,
        uint32_t src_width,
        uint32_t src_height,
        float *dst,
        uint32_t dst_width,
        uint32_t dst_height,
        uint32_t dst_stride) {
    enum { MAX_WORKERS = 8 };
    ds4_bicubic_axis ax_x = {0}, ax_y = {0};
    const int have_axes = ds4_bicubic_axis_build(&ax_x, src_width, dst_width) &&
                          ds4_bicubic_axis_build(&ax_y, src_height, dst_height);
    if (!have_axes) {
        ds4_bicubic_axis_free(&ax_x);
        ds4_bicubic_axis_free(&ax_y);
    }

    /* Separate output row ranges use the original horizontal and vertical
     * coordinates, including when the destination is a padded canvas. */
    const uint64_t work = (uint64_t)(src_width > dst_width ? src_width : dst_width) *
                          (src_height > dst_height ? src_height : dst_height);
    uint32_t workers = work / 65536u < MAX_WORKERS ? (uint32_t)(work / 65536u) : MAX_WORKERS;
    if (workers > dst_height) workers = dst_height;
    ds4_resize_rows whole = {src, dst, src_width, src_height, dst_width, dst_height,
                             dst_stride, 0, dst_height,
                             have_axes ? &ax_x : NULL, have_axes ? &ax_y : NULL};
    if (workers < 2u) {
        ds4_resize_bicubic_rows(&whole);
        if (have_axes) {
            ds4_bicubic_axis_free(&ax_x);
            ds4_bicubic_axis_free(&ax_y);
        }
        return;
    }
    ds4_resize_rows rows[MAX_WORKERS];
    pthread_t threads[MAX_WORKERS - 1];
    uint32_t started = 0;
    for (; started + 1u < workers; started++) {
        rows[started] = whole;
        rows[started].first_y = (uint64_t)dst_height * started / workers;
        rows[started].end_y = (uint64_t)dst_height * (started + 1u) / workers;
        if (pthread_create(&threads[started], NULL, ds4_resize_bicubic_rows, &rows[started])) break;
    }
    whole.first_y = (uint64_t)dst_height * started / workers;
    ds4_resize_bicubic_rows(&whole);
    for (uint32_t i = 0; i < started; i++) {
        if (pthread_join(threads[i], NULL)) abort();
    }
    if (have_axes) {
        ds4_bicubic_axis_free(&ax_x);
        ds4_bicubic_axis_free(&ax_y);
    }
}

int ds4_image_preprocess_glm53(
        ds4_image_patches *out,
        const ds4_image *image,
        uint32_t min_image_tokens,
        uint32_t max_image_tokens,
        char *error,
        size_t error_cap) {
    static const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    static const float stddev[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!image || !image->rgb || image->width == 0 || image->height == 0 ||
        min_image_tokens == 0 || max_image_tokens < min_image_tokens ||
        max_image_tokens > 8000) {
        ds4_image_error(error, error_cap, "invalid GLM 5.3 image preprocessing parameters");
        return 0;
    }

    uint32_t target_height, target_width;
    if (!ds4_glm53_smart_resize(image->height, image->width,
                                min_image_tokens, max_image_tokens,
                                &target_height, &target_width)) {
        ds4_image_error(error, error_cap, "image token budget is too small");
        return 0;
    }
    double scale = fmin((double)target_height / image->height,
                        (double)target_width / image->width);
    uint64_t min_pixels = (uint64_t)2 * 28 * 28 * min_image_tokens;
    if ((uint64_t)2 * image->height * image->width >= min_pixels && scale > 1.0) {
        scale = 1.0;
    }
    uint32_t content_height = (uint32_t)floor(image->height * scale);
    uint32_t content_width = (uint32_t)floor(image->width * scale);
    if (content_height < 1) content_height = 1;
    if (content_width < 1) content_width = 1;
    if (content_height > target_height) content_height = target_height;
    if (content_width > target_width) content_width = target_width;

    size_t canvas_values = (size_t)target_height * target_width * 3;
    float *canvas = calloc(canvas_values, sizeof(float));
    if (!canvas) {
        ds4_image_error(error, error_cap, "unable to allocate resized image");
        return 0;
    }
    if (content_width == image->width && content_height == image->height) {
        for (uint32_t y = 0; y < content_height; y++) {
            for (uint32_t x = 0; x < content_width; x++) {
                const uint8_t *src = image->rgb + ((size_t)y * image->width + x) * 3;
                float *dst = canvas + ((size_t)y * target_width + x) * 3;
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
            }
        }
    } else {
        ds4_resize_rgb_bicubic(image->rgb, image->width, image->height,
                               canvas, content_width, content_height, target_width);
    }

    for (uint32_t y = 0; y < target_height; y++) {
        for (uint32_t x = 0; x < target_width; x++) {
            float *pixel = canvas + ((size_t)y * target_width + x) * 3;
            for (unsigned c = 0; c < 3; c++) {
                float value = (x < content_width && y < content_height) ? pixel[c] : 0.0f;
                pixel[c] = (value / 255.0f - mean[c]) / stddev[c];
            }
        }
    }

    uint32_t grid_height = target_height / 14;
    uint32_t grid_width = target_width / 14;
    uint32_t patch_count = grid_height * grid_width;
    size_t patch_values = (size_t)patch_count * 3 * 2 * 14 * 14;
    float *patches = malloc(patch_values * sizeof(float));
    if (!patches) {
        free(canvas);
        ds4_image_error(error, error_cap, "unable to allocate vision patches");
        return 0;
    }

    size_t index = 0;
    for (uint32_t block_y = 0; block_y < grid_height / 2; block_y++) {
        for (uint32_t block_x = 0; block_x < grid_width / 2; block_x++) {
            for (uint32_t merge_y = 0; merge_y < 2; merge_y++) {
                for (uint32_t merge_x = 0; merge_x < 2; merge_x++) {
                    uint32_t patch_y = block_y * 2 + merge_y;
                    uint32_t patch_x = block_x * 2 + merge_x;
                    for (uint32_t channel = 0; channel < 3; channel++) {
                        for (uint32_t temporal = 0; temporal < 2; temporal++) {
                            (void)temporal;
                            for (uint32_t y = 0; y < 14; y++) {
                                for (uint32_t x = 0; x < 14; x++) {
                                    const float *pixel = canvas +
                                        ((size_t)(patch_y * 14 + y) * target_width +
                                         patch_x * 14 + x) * 3;
                                    patches[index++] = pixel[channel];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    free(canvas);
    if (index != patch_values) {
        free(patches);
        ds4_image_error(error, error_cap, "internal vision patch layout mismatch");
        return 0;
    }

    out->content_width = content_width;
    out->content_height = content_height;
    out->padded_width = target_width;
    out->padded_height = target_height;
    out->grid_width = grid_width;
    out->grid_height = grid_height;
    out->patch_count = patch_count;
    out->image_token_count = patch_count / 4;
    out->patches = patches;
    return 1;
}

int ds4_image_preprocess_qwen4(
        ds4_image_patches *out,
        const ds4_image *image,
        uint32_t min_image_tokens,
        uint32_t max_image_tokens,
        char *error,
        size_t error_cap) {
    const uint32_t patch = 16, factor = 32;
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!image || !image->rgb || image->width == 0 || image->height == 0 ||
        min_image_tokens == 0 || max_image_tokens < min_image_tokens) {
        ds4_image_error(error, error_cap, "invalid Qwen3.8 image preprocessing parameters");
        return 0;
    }
    const double h = image->height, w = image->width;
    if (fmax(h, w) / fmin(h, w) > 200.0) {
        ds4_image_error(error, error_cap, "image aspect ratio must be below 200");
        return 0;
    }
    /* Qwen2VL smart_resize: round to the factor, then scale into [min, max] pixels */
    const double min_pixels = (double)min_image_tokens * factor * factor;
    const double max_pixels = (double)max_image_tokens * factor * factor;
    double h_bar = fmax(factor, round(h / factor) * factor);
    double w_bar = fmax(factor, round(w / factor) * factor);
    if (h_bar * w_bar > max_pixels) {
        const double beta = sqrt(h * w / max_pixels);
        h_bar = fmax(factor, floor(h / beta / factor) * factor);
        w_bar = fmax(factor, floor(w / beta / factor) * factor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta = sqrt(min_pixels / (h * w));
        h_bar = ceil(h * beta / factor) * factor;
        w_bar = ceil(w * beta / factor) * factor;
    }
    const uint32_t target_height = (uint32_t)h_bar, target_width = (uint32_t)w_bar;
    if (target_width > DS4_IMAGE_MAX_DIMENSION || target_height > DS4_IMAGE_MAX_DIMENSION ||
        (uint64_t)target_width * target_height > DS4_IMAGE_MAX_PIXELS) {
        ds4_image_error(error, error_cap, "resized image is too large");
        return 0;
    }
    float *canvas = malloc((size_t)target_height * target_width * 3 * sizeof(float));
    if (!canvas) {
        ds4_image_error(error, error_cap, "unable to allocate resized image");
        return 0;
    }
    if (target_width == image->width && target_height == image->height) {
        for (size_t i = 0; i < (size_t)target_height * target_width * 3; i++) canvas[i] = image->rgb[i];
    } else {
        ds4_resize_rgb_bicubic(image->rgb, image->width, image->height,
                               canvas, target_width, target_height, target_width);
    }
    for (size_t i = 0; i < (size_t)target_height * target_width * 3; i++) {
        canvas[i] = (canvas[i] / 255.0f - 0.5f) / 0.5f;
    }
    const uint32_t grid_height = target_height / patch, grid_width = target_width / patch;
    const uint32_t patch_count = grid_height * grid_width;
    const size_t patch_values = (size_t)patch_count * 3 * patch * patch;
    float *patches = malloc(patch_values * sizeof(float));
    if (!patches) {
        free(canvas);
        ds4_image_error(error, error_cap, "unable to allocate vision patches");
        return 0;
    }
    size_t index = 0;
    for (uint32_t block_y = 0; block_y < grid_height / 2; block_y++) {
        for (uint32_t block_x = 0; block_x < grid_width / 2; block_x++) {
            for (uint32_t merge_y = 0; merge_y < 2; merge_y++) {
                for (uint32_t merge_x = 0; merge_x < 2; merge_x++) {
                    const uint32_t patch_y = block_y * 2 + merge_y, patch_x = block_x * 2 + merge_x;
                    for (uint32_t channel = 0; channel < 3; channel++) {
                        for (uint32_t y = 0; y < patch; y++) {
                            for (uint32_t x = 0; x < patch; x++) {
                                patches[index++] = canvas[((size_t)(patch_y * patch + y) * target_width +
                                                           patch_x * patch + x) * 3 + channel];
                            }
                        }
                    }
                }
            }
        }
    }
    free(canvas);
    out->content_width = target_width;
    out->content_height = target_height;
    out->padded_width = target_width;
    out->padded_height = target_height;
    out->grid_width = grid_width;
    out->grid_height = grid_height;
    out->patch_count = patch_count;
    out->image_token_count = patch_count / 4;
    out->patches = patches;
    return 1;
}

/* One output pixel covers a run of source pixels. Only the two edges
 * can be partially covered. */
typedef struct {
    uint32_t first, last;
    float left, right, interior;
} ds4_area_span;

static ds4_area_span ds4_mistral5_span(uint32_t src, uint32_t dst, uint32_t i, bool grow) {
    const double ratio = (double)dst / src;
    const double scale = 1.0 / ratio;
    const double start = i * scale;
    const uint32_t first = (uint32_t)start;

    /* mistral-common uses OpenCV INTER_AREA. If either axis grows, it
     * interpolates two neighbours on BOTH axes using the pixel edges. */
    if (grow) {
        float f = (float)((i + 1) - (first + 1) * ratio);
        f = f > 0 ? f - floorf(f) : 0;
        if (first + 1 >= src) return (ds4_area_span){first, first, 1, 0, 0};
        return (ds4_area_span){first, first + 1, 1 - f, f, 0};
    }

    /* When reducing, average over the whole footprint. The reference
     * discards slivers smaller than 0.001 of a source pixel. */
    const double end = fmin(start + scale, src);
    const uint32_t last = (uint32_t)ceil(end) - 1;
    const double a = first + 1 - start, b = end - last;
    return (ds4_area_span){first, last, a > 1e-3 ? a * ratio : 0,
                           b > 1e-3 ? b * ratio : 0, ratio};
}

static float ds4_area_weight(ds4_area_span span, uint32_t i) {
    return i == span.first ? span.left : i == span.last ? span.right : span.interior;
}

int ds4_image_preprocess_mistral5(
        ds4_image_patches *out,
        const ds4_image *image,
        uint32_t patch, uint32_t merge, uint32_t max_side,
        const float mean[3], const float stddev[3],
        char *error, size_t error_cap) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!image || !image->rgb || !image->width || !image->height ||
        !patch || !merge || (uint64_t)patch * merge > max_side ||
        max_side > DS4_IMAGE_MAX_DIMENSION || !mean || !stddev) {
        ds4_image_error(error, error_cap, "invalid Mistral 5 image preprocessing parameters");
        return 0;
    }

    /* Cap the long side first, then round UP to whole merged patches.
     * For example, 320x240 gives 12x9 tokens at 28 pixels per token. */
    const uint32_t unit = patch * merge;
    uint32_t w = image->width, h = image->height;
    if (w > max_side || h > max_side) {
        double ratio = (double)(w > h ? w : h) / max_side;
        w = (uint32_t)nearbyint(w / ratio);
        h = (uint32_t)nearbyint(h / ratio);
    }
    w = ds4_align_u32(w ? w : 1, unit);
    h = ds4_align_u32(h ? h : 1, unit);
    if ((uint64_t)w * h > DS4_IMAGE_MAX_PIXELS) {
        ds4_image_error(error, error_cap, "Mistral 5 image is too large");
        return 0;
    }

    float *patches = malloc((size_t)w * h * 3 * sizeof(float));
    ds4_area_span *cols = malloc(w * sizeof(*cols));
    if (!patches || !cols) {
        free(patches);
        free(cols);
        ds4_image_error(error, error_cap, "unable to allocate Mistral 5 image patches");
        return 0;
    }
    const bool grow = w > image->width || h > image->height;
    for (uint32_t x = 0; x < w; x++)
        cols[x] = ds4_mistral5_span(image->width, w, x, grow);

    /* Write normalized RGB directly in [patch_y, patch_x, C, y, x] order. */
    for (uint32_t y = 0; y < h; y++) {
        ds4_area_span rows = ds4_mistral5_span(image->height, h, y, grow);
        for (uint32_t x = 0; x < w; x++) {
            ds4_area_span col = cols[x];
            float rgb[3] = {0};
            for (uint32_t j = rows.first; j <= rows.last; j++) {
                float row[3] = {0};
                for (uint32_t i = col.first; i <= col.last; i++) {
                    const uint8_t *pixel = image->rgb + ((size_t)j * image->width + i) * 3;
                    for (int c = 0; c < 3; c++) row[c] += pixel[c] * ds4_area_weight(col, i);
                }
                for (int c = 0; c < 3; c++) rgb[c] += row[c] * ds4_area_weight(rows, j);
            }
            size_t p = (y / patch) * (w / patch) + x / patch;
            size_t offset = (y % patch) * patch + x % patch;
            for (int c = 0; c < 3; c++) {
                patches[(3 * p + c) * patch * patch + offset] =
                    (rgb[c] / 255.0f - mean[c]) / stddev[c];
            }
        }
    }
    free(cols);
    out->content_width = out->padded_width = w;
    out->content_height = out->padded_height = h;
    out->grid_width = w / patch;
    out->grid_height = h / patch;
    out->patch_count = out->grid_width * out->grid_height;
    out->image_token_count = (w / unit) * (h / unit);
    out->patches = patches;
    return 1;
}

void ds4_image_patches_free(ds4_image_patches *patches) {
    if (!patches) return;
    free(patches->patches);
    memset(patches, 0, sizeof(*patches));
}

static uint32_t ds4_deepseek4_grid_tokens(
        uint32_t height,
        uint32_t width,
        uint32_t *grid_height,
        uint32_t *grid_width,
        bool v41) {
    const uint32_t h = (height / 14u + 2u) / 3u;
    const uint32_t w = (width / 14u + 2u) / 3u;
    uint64_t count = (uint64_t)h * (w + 1u) + 2u;
    if (!v41) {
        if (h & 1u) count += w + 1u;
        if ((((h + 1u) / 2u) * (w + 1u)) & 1u) count += 2u;
    }
    if (grid_height) *grid_height = h;
    if (grid_width) *grid_width = w;
    return count <= UINT32_MAX ? (uint32_t)count : UINT32_MAX;
}

static int ds4_deepseek4_solve_resize(
        uint32_t height,
        uint32_t width,
        uint32_t budget,
        uint32_t *best_height,
        uint32_t *best_width,
        bool v41) {
    const double ratio = (double)height / width;
    const double max_w_float = sqrt(((double)budget - 2.0) / ratio + 0.25) - 0.5;
    const double max_h_float = max_w_float * ratio;
    uint32_t max_h, max_w;
    if (max_w_float < 1.0) {
        max_w = 1;
        max_h = (budget - 2u) / (max_w + 1u);
        if (!v41) max_h &= ~1u;
        if (max_h == 0) return 0;
        *best_width = max_w * 42u;
        *best_height = max_h * 42u;
    } else if (max_h_float < (v41 ? 1.0 : 2.0)) {
        max_h = v41 ? 1u : 2u;
        max_w = (budget - 2u) / max_h - 1u;
        if (max_w <= 1u) return 0;
        *best_width = max_w * 42u;
        *best_height = max_h * 42u;
    } else {
        max_w = (uint32_t)floor(max_w_float);
        max_h = (uint32_t)floor(max_h_float);
        if (!v41) max_h &= ~1u;
        if (max_w == 0 || max_h == 0) return 0;
        const double scale = fmin((double)max_w * 42.0 / width,
                                  (double)max_h * 42.0 / height);
        *best_width = (uint32_t)floor(width * scale / 14.0) * 14u;
        *best_height = (uint32_t)floor(height * scale / 14.0) * 14u;
    }
    return *best_width != 0 && *best_height != 0;
}

static int ds4_deepseek4_safe_resize(
        uint32_t height,
        uint32_t width,
        uint32_t *best_height,
        uint32_t *best_width,
        uint32_t *llm_height,
        uint32_t *llm_width,
        bool v41) {
    const uint32_t max_tokens = v41 ? 1024u : 381u;
    uint32_t budget = max_tokens;
    uint32_t tokens = ds4_deepseek4_grid_tokens(
            *best_height, *best_width, llm_height, llm_width, v41);
    while (tokens > max_tokens) {
        if (budget <= 4u ||
            !ds4_deepseek4_solve_resize(height, width, budget,
                                        best_height, best_width, v41)) {
            return 0;
        }
        tokens = ds4_deepseek4_grid_tokens(
                *best_height, *best_width, llm_height, llm_width, v41);
        budget--;
    }
    return 1;
}

/* Use exactly the same resize when counting V4.1 placeholders before
 * inference as when building the actual patch tensor. */
static int deepseek_image_grid(const ds4_image *image, bool v41,
                                uint32_t *width, uint32_t *height,
                                uint32_t *cols, uint32_t *rows,
                                char *error, size_t error_cap) {
    uint32_t planned_width = image->width;
    uint32_t planned_height = image->height;
    if (!v41 && (uint64_t)planned_width > (uint64_t)planned_height * 8u) {
        planned_width = planned_height * 8u;
    }
    const uint64_t planned_pixels =
        (uint64_t)planned_width * planned_height;
    const uint32_t min_pixels = v41 ? 295936u : 147456u;
    if (planned_pixels < min_pixels) {
        const double scale = sqrt((double)min_pixels / planned_pixels);
        planned_width = (uint32_t)(planned_width * scale);
        planned_height = (uint32_t)(planned_height * scale);
        if (planned_width == 0) planned_width = 1;
        if (planned_height == 0) planned_height = 1;
    }

    uint32_t best_width = ds4_align_u32(planned_width, 14u);
    uint32_t best_height = ds4_align_u32(planned_height, 14u);
    uint32_t llm_height = 0, llm_width = 0;
    if (!ds4_deepseek4_safe_resize(planned_height, planned_width,
                                   &best_height, &best_width,
                                   &llm_height, &llm_width, v41)) {
        ds4_image_error(error, error_cap,
                        "unable to fit image within the vision token budget");
        return 0;
    }
    if (best_width > DS4_IMAGE_MAX_DIMENSION ||
        best_height > DS4_IMAGE_MAX_DIMENSION ||
        (uint64_t)best_width * best_height > DS4_IMAGE_MAX_PIXELS) {
        ds4_image_error(error, error_cap,
                        "resized image exceeds the decoded image limits");
        return 0;
    }

    *width = best_width;
    *height = best_height;
    *cols = llm_width;
    *rows = llm_height;
    return 1;
}

int ds4_deepseek41_image_grid(const ds4_image *image, uint32_t *cols,
                               uint32_t *rows, char *error, size_t error_cap) {
    uint32_t w, h;
    return image && image->width && image->height && cols && rows &&
        deepseek_image_grid(image, true, &w, &h, cols, rows, error, error_cap);
}

static int ds4_image_preprocess_deepseek(
        ds4_deepseek4_image_patches *out,
        const ds4_image *image,
        char *error,
        size_t error_cap,
        bool v41) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!image || !image->rgb || image->width == 0 || image->height == 0) {
        ds4_image_error(error, error_cap,
                        "invalid DeepSeek V4 image preprocessing input");
        return 0;
    }

    uint32_t best_width, best_height, llm_width, llm_height;
    if (!deepseek_image_grid(image, v41, &best_width, &best_height,
                             &llm_width, &llm_height, error, error_cap)) return 0;

    size_t canvas_values = (size_t)best_width * best_height * 3u;
    float *canvas = malloc(canvas_values * sizeof(*canvas));
    if (!canvas) {
        ds4_image_error(error, error_cap, "unable to allocate resized image");
        return 0;
    }
    for (size_t i = 0; i < canvas_values; i++) canvas[i] = 127.0f;

    uint32_t content_width = best_width;
    uint32_t content_height = best_height;
    uint32_t offset_x = 0, offset_y = 0;
    const bool force_resize =
        !v41 && (uint64_t)image->width >= (uint64_t)image->height * 8u;
    if (!force_resize) {
        const double scale = fmin((double)best_width / image->width,
                                  (double)best_height / image->height);
        content_width = (uint32_t)lrint(image->width * scale);
        content_height = (uint32_t)lrint(image->height * scale);
        if (content_width < 1) content_width = 1;
        if (content_height < 1) content_height = 1;
        if (content_width > best_width) content_width = best_width;
        if (content_height > best_height) content_height = best_height;
        offset_x = (uint32_t)lrint((best_width - content_width) * 0.5);
        offset_y = (uint32_t)lrint((best_height - content_height) * 0.5);
    }

    float *resized = canvas + ((size_t)offset_y * best_width + offset_x) * 3u;
    ds4_resize_rgb_bicubic(image->rgb, image->width, image->height,
                           resized, content_width, content_height, best_width);
    for (size_t i = 0; i < canvas_values; i++) {
        canvas[i] = canvas[i] / 127.5f - 1.0f;
    }

    const uint32_t grid_height = best_height / 14u;
    const uint32_t grid_width = best_width / 14u;
    const uint32_t patch_count = grid_height * grid_width;
    const size_t patch_values = (size_t)patch_count * 3u * 14u * 14u;
    float *patches = malloc(patch_values * sizeof(*patches));
    if (!patches) {
        free(canvas);
        ds4_image_error(error, error_cap, "unable to allocate vision patches");
        return 0;
    }
    size_t index = 0;
    for (uint32_t patch_y = 0; patch_y < grid_height; patch_y++) {
        for (uint32_t patch_x = 0; patch_x < grid_width; patch_x++) {
            for (uint32_t channel = 0; channel < 3u; channel++) {
                for (uint32_t y = 0; y < 14u; y++) {
                    for (uint32_t x = 0; x < 14u; x++) {
                        const float *pixel = canvas +
                            ((size_t)(patch_y * 14u + y) * best_width +
                             patch_x * 14u + x) * 3u;
                        patches[index++] = pixel[channel];
                    }
                }
            }
        }
    }
    free(canvas);
    if (index != patch_values) {
        free(patches);
        ds4_image_error(error, error_cap,
                        "internal DeepSeek vision patch layout mismatch");
        return 0;
    }

    out->content_width = content_width;
    out->content_height = content_height;
    out->padded_width = best_width;
    out->padded_height = best_height;
    out->grid_width = grid_width;
    out->grid_height = grid_height;
    out->llm_grid_width = llm_width;
    out->llm_grid_height = llm_height;
    out->patch_count = patch_count;
    out->patches = patches;
    return 1;
}

int ds4_image_preprocess_deepseek4(
        ds4_deepseek4_image_patches *out, const ds4_image *image,
        char *error, size_t error_cap) {
    return ds4_image_preprocess_deepseek(out, image, error, error_cap, false);
}

int ds4_image_preprocess_deepseek41(
        ds4_deepseek4_image_patches *out, const ds4_image *image,
        char *error, size_t error_cap) {
    return ds4_image_preprocess_deepseek(out, image, error, error_cap, true);
}

int ds4_deepseek41_image_layout_build(
        ds4_deepseek4_image_layout *out, uint32_t height, uint32_t width,
        char *error, size_t error_cap) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    const uint64_t count = (uint64_t)height * ((uint64_t)width + 1u) + 2u;
    if (!height || !width || count > 1024u) {
        ds4_image_error(error, error_cap, "invalid V4.1 image token grid");
        return 0;
    }
    uint8_t *types = malloc((size_t)count);
    uint32_t *perm = malloc((size_t)height * width * sizeof(*perm));
    if (!types || !perm) {
        free(types); free(perm);
        ds4_image_error(error, error_cap, "unable to allocate V4.1 image layout");
        return 0;
    }
    uint32_t token = 0, image = 0;
    types[token++] = DS4_DEEPSEEK4_IMAGE_START;
    for (uint32_t row = 0; row < height; row++) {
        for (uint32_t col = 0; col < width; col++) {
            types[token++] = DS4_DEEPSEEK4_IMAGE;
            perm[image] = image;
            image++;
        }
        types[token++] = DS4_DEEPSEEK4_IMAGE_NEWLINE;
    }
    types[token++] = DS4_DEEPSEEK4_IMAGE_END;
    *out = (ds4_deepseek4_image_layout){token, image, types, perm};
    return 1;
}

int ds4_deepseek4_image_layout_build(
        ds4_deepseek4_image_layout *out,
        uint32_t grid_height,
        uint32_t grid_width,
        uint32_t start_pos,
        char *error,
        size_t error_cap) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (grid_height == 0 || grid_width == 0) {
        ds4_image_error(error, error_cap, "invalid DeepSeek image token grid");
        return 0;
    }
    const uint32_t pad_height = grid_height & 1u;
    const uint32_t rows = grid_height + pad_height;
    const uint32_t row_length = grid_width + 1u;
    const uint32_t compress_pad = 3u - start_pos % 4u;
    const uint32_t pad_last = (((rows / 2u) * row_length) & 1u) * 2u;
    const uint64_t body_count64 = (uint64_t)rows * row_length;
    const uint64_t token_count64 =
        compress_pad + 1u + body_count64 + pad_last + 1u;
    const uint64_t image_count64 = (uint64_t)grid_height * grid_width;
    if (token_count64 > 384u || token_count64 > UINT32_MAX ||
        image_count64 > UINT32_MAX) {
        ds4_image_error(error, error_cap,
                        "DeepSeek image token layout exceeds its model limit");
        return 0;
    }

    const uint32_t body_count = (uint32_t)body_count64;
    uint8_t *body_types = malloc(body_count);
    int32_t *body_images = malloc((size_t)body_count * sizeof(*body_images));
    uint8_t *types = malloc((size_t)token_count64);
    uint32_t *perm = malloc((size_t)image_count64 * sizeof(*perm));
    if (!body_types || !body_images || !types || !perm) {
        free(body_types);
        free(body_images);
        free(types);
        free(perm);
        ds4_image_error(error, error_cap,
                        "unable to allocate DeepSeek image token layout");
        return 0;
    }

    for (uint32_t row = 0; row < rows; row++) {
        for (uint32_t column = 0; column < row_length; column++) {
            const uint32_t index = row * row_length + column;
            if (row < grid_height && column < grid_width) {
                body_types[index] = DS4_DEEPSEEK4_IMAGE;
                body_images[index] = (int32_t)(row * grid_width + column);
            } else {
                body_types[index] = row < grid_height
                    ? DS4_DEEPSEEK4_IMAGE_NEWLINE
                    : DS4_DEEPSEEK4_IMAGE_PAD;
                body_images[index] = -1;
            }
        }
    }

    uint32_t type_pos = 0, perm_pos = 0;
    for (uint32_t i = 0; i < compress_pad; i++)
        types[type_pos++] = DS4_DEEPSEEK4_IMAGE_PAD;
    types[type_pos++] = DS4_DEEPSEEK4_IMAGE_START;
    for (uint32_t pair = 0; pair < rows / 2u; pair++) {
        for (uint32_t column = 0; column < row_length; column++) {
            for (uint32_t row_in_pair = 0; row_in_pair < 2u; row_in_pair++) {
                const uint32_t source =
                    (pair * 2u + row_in_pair) * row_length + column;
                types[type_pos++] = body_types[source];
                if (body_images[source] >= 0)
                    perm[perm_pos++] = (uint32_t)body_images[source];
            }
        }
    }
    for (uint32_t i = 0; i < pad_last; i++)
        types[type_pos++] = DS4_DEEPSEEK4_IMAGE_PAD;
    types[type_pos++] = DS4_DEEPSEEK4_IMAGE_END;
    free(body_images);
    free(body_types);
    if (type_pos != token_count64 || perm_pos != image_count64) {
        free(types);
        free(perm);
        ds4_image_error(error, error_cap,
                        "internal DeepSeek image token layout mismatch");
        return 0;
    }
    out->token_count = type_pos;
    out->image_count = perm_pos;
    out->types = types;
    out->perm = perm;
    return 1;
}

void ds4_deepseek4_image_patches_free(ds4_deepseek4_image_patches *patches) {
    if (!patches) return;
    free(patches->patches);
    memset(patches, 0, sizeof(*patches));
}

void ds4_deepseek4_image_layout_free(ds4_deepseek4_image_layout *layout) {
    if (!layout) return;
    free(layout->types);
    free(layout->perm);
    memset(layout, 0, sizeof(*layout));
}

int ds4_deepseek4_next_image_span(
        const int *tokens,
        uint32_t   token_count,
        uint32_t   vocab_size,
        uint32_t  *cursor,
        uint32_t  *block_start,
        uint32_t  *image_start,
        uint32_t  *image_end) {
    if (!tokens || !cursor || !block_start || !image_start || !image_end ||
        vocab_size == 0 || *cursor > token_count) return -1;

    uint32_t i = *cursor;
    while (i < token_count && tokens[i] >= 0 &&
           (uint32_t)tokens[i] < vocab_size) i++;
    if (i == token_count) {
        *cursor = i;
        return 0;
    }
    if (tokens[i] < 0) return -1;

    const uint32_t block = i;
    const int pad = (int)vocab_size + DS4_DEEPSEEK4_IMAGE_PAD;
    while (i < token_count && tokens[i] == pad) i++;
    if (i == token_count ||
        tokens[i] != (int)vocab_size + DS4_DEEPSEEK4_IMAGE_START) {
        return -1;
    }
    const uint32_t start = i++;
    while (i < token_count) {
        const int token = tokens[i];
        if (token < (int)vocab_size ||
            token > (int)vocab_size + DS4_DEEPSEEK4_IMAGE_END ||
            token == (int)vocab_size + DS4_DEEPSEEK4_IMAGE_START) {
            return -1;
        }
        if (token == (int)vocab_size + DS4_DEEPSEEK4_IMAGE_END) {
            *block_start = block;
            *image_start = start;
            *image_end = i;
            *cursor = i + 1u;
            return 1;
        }
        i++;
    }
    return -1;
}

int ds4_deepseek4_prefill_chunk(
        const int *tokens,
        uint32_t   token_count,
        uint32_t   vocab_size,
        uint32_t   pos0,
        uint32_t   cap,
        uint32_t  *chunk) {
    if (!tokens || !chunk || vocab_size == 0 || cap == 0 ||
        pos0 >= token_count) return 0;
    uint32_t limit = pos0 +
        (token_count - pos0 < cap ? token_count - pos0 : cap);
    uint32_t cursor = pos0;
    for (;;) {
        uint32_t block_start, image_start, image_end;
        const int parsed = ds4_deepseek4_next_image_span(
                tokens, token_count, vocab_size, &cursor,
                &block_start, &image_start, &image_end);
        (void)image_start;
        if (parsed < 0) return 0;
        if (parsed == 0 || block_start >= limit) break;
        const uint32_t after_image = image_end + 1u;
        if (after_image > limit) {
            if (after_image - pos0 > cap) {
                if (block_start == pos0) return 0;
                limit = block_start;
                break;
            }
            limit = after_image;
        }
    }
    *chunk = limit - pos0;
    return *chunk != 0;
}

int ds4_deepseek4_attention_bounds(
        const int *tokens,
        uint32_t   token_count,
        uint32_t   vocab_size,
        uint32_t   pos0,
        uint32_t   n_raw,
        uint32_t   window,
        uint32_t  *bounds) {
    if (!tokens || !bounds || token_count == 0 || vocab_size == 0 ||
        pos0 > UINT32_MAX - token_count || n_raw == 0 ||
        n_raw > pos0 + token_count) return 0;
    const uint32_t first_raw_pos = pos0 + token_count - n_raw;
    const uint32_t last_raw_pos = first_raw_pos + n_raw - 1u;
    for (uint32_t q = 0; q < token_count; q++) {
        const uint32_t qpos = pos0 + q;
        uint32_t lo = first_raw_pos;
        if (window != 0 && qpos + 1u > window) {
            const uint32_t window_lo = qpos + 1u - window;
            if (window_lo > lo) lo = window_lo;
        }
        bounds[2u * q] = lo;
        bounds[2u * q + 1u] = qpos < last_raw_pos ? qpos : last_raw_pos;
    }

    uint32_t cursor = 0;
    for (;;) {
        uint32_t block_start, image_start, image_end;
        const int parsed = ds4_deepseek4_next_image_span(
                tokens, token_count, vocab_size, &cursor,
                &block_start, &image_start, &image_end);
        (void)block_start;
        if (parsed < 0) return 0;
        if (parsed == 0) break;
        for (uint32_t q = image_start; q <= image_end; q++) {
            const uint32_t qpos = pos0 + q;
            const uint32_t left = q - image_start < 383u
                ? q - image_start : 383u;
            const uint32_t right = image_end - q < 384u
                ? image_end - q : 384u;
            const uint32_t left_add = window != 0 && left >= window
                ? left - (window - 1u) : 0u;
            uint32_t lo = 0;
            if (window != 0) {
                const uint32_t back = window - 1u + left_add;
                lo = qpos > back ? qpos - back : 0u;
            }
            uint32_t hi = qpos + right;
            if (lo < first_raw_pos) lo = first_raw_pos;
            if (hi > last_raw_pos) hi = last_raw_pos;
            bounds[2u * q] = lo;
            bounds[2u * q + 1u] = hi;
        }
    }
    return 1;
}
