// Included by ds4_glm54_load.m to share its safetensors metadata reader.
#include "ds4_gpu.h"
#include "ds4_image.h"
#include <math.h>

bool ds4_gpu_glm54_vision_encode(float *out, const ds4_image_patches *patches,
                                 const ds4_glm53_vision_weights *weights,
                                 const int fd[2], const uint64_t bytes[2]);

typedef struct {
    NSDictionary *header[2];
    uint64_t base[2], bytes[2];
    NSUInteger remaining;
} vision_shards;

static bool vision_config(int dir) {
    NSDictionary *v = document(dir, @"config.json")[@"vision_config"];
    NSDictionary *expected = @{
        @"model_type": @"glm_loop_vision", @"hidden_act": @"silu", @"attention_bias": @YES,
        @"depth": @(DS4_GLM53_VISION_LAYERS), @"num_heads": @16, @"hidden_size": @1024,
        @"in_channels": @3, @"temporal_patch_size": @2, @"patch_size": @14, @"spatial_merge_size": @2,
        @"intermediate_size": @4096, @"out_hidden_size": @6144, @"projection_intermediate_size": @10240,
        @"rms_norm_eps": @1e-5,
    };
    if (![v isKindOfClass:NSDictionary.class]) return invalid(@"Missing vision_config in config.json");
    for (NSString *key in expected) {
        if (![v[key] isEqual:expected[key]]) return invalid(@"Expected vision_config.%@ = %@", key, expected[key]);
    }
    id limit = v[@"swiglu_limit"];
    if (limit && limit != NSNull.null && (![limit isKindOfClass:NSNumber.class] || [limit doubleValue] > 0)) {
        return invalid(@"Expected unclamped GLM-5.4 vision SwiGLU");
    }
    return true;
}

static bool vision_header(vision_shards *s, unsigned i, int fd, NSString *file, uint64_t size) {
    uint64_t len;
    if (size < 8 || pread(fd, &len, 8, 0) != 8 || len > size - 8 || (len & 1u)) {
        return invalid(@"Invalid safetensors header length in %@", file);
    }
    NSDictionary *header = read_json(fd, file, 8, len);
    if (!header) return false;
    s->header[i] = header;
    s->base[i] = (i ? s->bytes[0] : 0) + 8 + len;
    uint64_t payload = size - 8 - len;
    NSMutableIndexSet *used = [NSMutableIndexSet indexSet];
    for (NSString *name in header) {
        if ([name isEqual:@"__metadata__"]) continue;
        NSDictionary *entry = header[name];
        if (![entry isKindOfClass:NSDictionary.class]) return invalid(@"Invalid tensor %@ in %@", name, file);
        NSArray *offsets = entry[@"data_offsets"];
        if (![offsets isKindOfClass:NSArray.class] || offsets.count != 2) {
            return invalid(@"Expected two data offsets for %@ in %@", name, file);
        }
        uint64_t start = integer(offsets[0]), end = integer(offsets[1]);
        if (start >= end || end > payload || [used intersectsIndexesInRange:NSMakeRange(start, end - start)]) {
            return invalid(@"Invalid or overlapping offsets for %@ in %@", name, file);
        }
        [used addIndexesInRange:NSMakeRange(start, end - start)];
        // Shard 141 also contains language weights. Map only through its last vision tensor.
        if (![name hasPrefix:@"model.visual."]) continue;
        s->bytes[i] = MAX(s->bytes[i], 8 + len + end);
        ++s->remaining;
    }
    if (!s->bytes[i] || used.count != payload) return invalid(@"Invalid vision payload in %@", file);
    return true;
}

static bool vision_bind(vision_shards *s, NSString *name, uint64_t *offset, NSArray *expected) {
    unsigned i = s->header[0][name] ? 0 : 1;
    NSDictionary *entry = s->header[i][name];
    NSArray *shape = entry[@"shape"];
    if (![entry[@"dtype"] isEqual:@"BF16"] || ![shape isKindOfClass:NSArray.class] || shape.count != expected.count) {
        return invalid(@"Expected BF16 %@ for %@", expected, name);
    }
    uint64_t bytes = sizeof(uint16_t);
    for (NSUInteger d = 0; d < shape.count; ++d) {
        uint64_t dim = integer(shape[d]);
        if (dim != [expected[d] unsignedLongLongValue]) return invalid(@"Expected shape %@ for %@", expected, name);
        bytes *= dim;
    }
    NSArray *range = entry[@"data_offsets"];
    uint64_t start = integer(range[0]);
    if (integer(range[1]) - start != bytes || (start & 1u)) return invalid(@"Invalid BF16 extent for %@", name);
    *offset = s->base[i] + start;
    --s->remaining;
    return true;
}

static bool vision_weights(vision_shards *s, ds4_glm53_vision_weights *w) {
    NSString *prefix = @"model.visual.";
#define BIND(field, name, ...) \
    if (!vision_bind(s, [prefix stringByAppendingString:@name], &(field), @[__VA_ARGS__])) return false
    BIND(w->patch_weight, "patch_embed.proj.weight", @1024, @3, @2, @14, @14);
    BIND(w->patch_bias, "patch_embed.proj.bias", @1024);
    BIND(w->post_norm, "post_layernorm.weight", @1024);
    BIND(w->downsample_weight, "downsample.weight", @6144, @1024, @2, @2);
    BIND(w->downsample_bias, "downsample.bias", @6144);
    BIND(w->merger_proj, "merger.proj.weight", @6144, @6144);
    BIND(w->merger_norm, "merger.post_projection_norm.weight", @6144);
    BIND(w->merger_norm_bias, "merger.post_projection_norm.bias", @6144);
    BIND(w->merger_gate, "merger.gate_proj.weight", @10240, @6144);
    BIND(w->merger_up, "merger.up_proj.weight", @10240, @6144);
    BIND(w->merger_down, "merger.down_proj.weight", @6144, @10240);
    for (unsigned il = 0; il < DS4_GLM53_VISION_LAYERS; ++il) {
        prefix = [NSString stringWithFormat:@"model.visual.blocks.%u.", il];
        ds4_glm53_vision_layer_weights *b = &w->layer[il];
        BIND(b->norm1, "norm1.weight", @1024);
        BIND(b->qkv_weight, "attn.qkv.weight", @3072, @1024);
        BIND(b->qkv_bias, "attn.qkv.bias", @3072);
        BIND(b->q_norm, "attn.q_norm.weight", @64);
        BIND(b->k_norm, "attn.k_norm.weight", @64);
        BIND(b->attn_proj_weight, "attn.proj.weight", @1024, @1024);
        BIND(b->attn_proj_bias, "attn.proj.bias", @1024);
        BIND(b->norm2, "norm2.weight", @1024);
        BIND(b->gate_weight, "mlp.gate_proj.weight", @4096, @1024);
        BIND(b->gate_bias, "mlp.gate_proj.bias", @4096);
        BIND(b->up_weight, "mlp.up_proj.weight", @4096, @1024);
        BIND(b->up_bias, "mlp.up_proj.bias", @4096);
        BIND(b->down_weight, "mlp.down_proj.weight", @1024, @4096);
        BIND(b->down_bias, "mlp.down_proj.bias", @1024);
    }
#undef BIND
    return !s->remaining || invalid(@"Unexpected or duplicate GLM-5.4 vision tensors");
}

static bool vision_project(int dir, const ds4_image_patches *patches, float **output, char *err, size_t errlen) {
    int fd[2] = {-1, -1};
    vision_shards s = {0};
    ds4_glm53_vision_weights w;
    const char *error = "Invalid GLM-5.4 vision checkpoint";
    if (!vision_config(dir)) goto cleanup;
    for (unsigned i = 0; i < 2; ++i) {
        NSString *file = [NSString stringWithFormat:@"model-%05u-of-00142.safetensors", 141 + i];
        uint64_t size;
        fd[i] = open_file(dir, file, &size);
        if (fd[i] < 0 || !vision_header(&s, i, fd[i], file, size)) goto cleanup;
    }
    if (!vision_weights(&s, &w)) goto cleanup;
    *output = malloc((size_t)patches->image_token_count * 6144u * sizeof(float));
    if (!*output) error = "Cannot allocate GLM-5.4 image embeddings";
    else if (!ds4_gpu_glm54_vision_encode(*output, patches, &w, fd, s.bytes)) error = "GLM-5.4 vision inference failed";
    else error = NULL;
cleanup:
    for (unsigned i = 0; i < 2; ++i) if (fd[i] >= 0) close(fd[i]);
    if (!error) {
        for (size_t i = 0; i < (size_t)patches->image_token_count * 6144; i++) {
            if (!isfinite((*output)[i])) {
                error = "GLM-5.4 vision encoder produced nonfinite values";
                break;
            }
        }
    }
    if (error && err && errlen) snprintf(err, errlen, "%s", error);
    return !error;
}

bool glm54_encode_image(const char *root, const void *bytes, size_t size, ds4_vision_embedding *out,
                        char *err, size_t errlen) {
    @autoreleasepool {
        if (out) *out = (ds4_vision_embedding){0};
        if (!out || !root || !*root) {
            if (err && errlen) snprintf(err, errlen, "Expected a checkpoint directory and image output");
            return false;
        }
        ds4_image image;
        if (!ds4_image_decode_memory(&image, bytes, size, err, errlen)) return false;
        ds4_vision_embedding result = {.width = image.width, .height = image.height};
        memcpy(result.fingerprint, image.fingerprint, sizeof(result.fingerprint));
        ds4_image_patches patches;
        bool ok = ds4_image_preprocess_glm53(&patches, &image, 16, 8000, err, errlen);
        ds4_image_free(&image);
        if (!ok) return false;
        result.token_count = patches.image_token_count;
        result.grid_width = patches.grid_width / 2;
        result.grid_height = patches.grid_height / 2;
        result.content_width = patches.content_width;
        result.content_height = patches.content_height;
        int dir = open(root, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dir < 0) {
            if (err && errlen) snprintf(err, errlen, "Cannot open GLM-5.4 checkpoint: %s", strerror(errno));
            ok = false;
        } else {
            ok = vision_project(dir, &patches, &result.data, err, errlen);
            close(dir);
        }
        ds4_image_patches_free(&patches);
        if (ok) *out = result;
        else free(result.data);
        return ok;
    }
}
