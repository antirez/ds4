#import "ds4_glm54.h"
#import <Foundation/Foundation.h>

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static bool invalid(NSString *format, ...) NS_FORMAT_FUNCTION(1, 2);
static bool invalid(NSString *format, ...) {
    va_list args;
    va_start(args, format);
    NSString *message = [[NSString alloc] initWithFormat:format arguments:args];
    va_end(args);
    fprintf(stderr, "ds4: GLM-5.4: %s\n", message.UTF8String);
    return false;
}

static int open_file(int dir, NSString *file, uint64_t *size) {
    int fd = openat(dir, file.fileSystemRepresentation, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) < 0) {
        invalid(@"Cannot open %@: %s", file, strerror(errno));
        if (fd >= 0) close(fd);
        return -1;
    }
    if (!S_ISREG(st.st_mode) || st.st_size <= 0) {
        invalid(@"Expected a nonempty regular file: %@", file);
        close(fd);
        return -1;
    }
    *size = (uint64_t)st.st_size;
    return fd;
}

static NSDictionary *read_json(int fd, NSString *file, off_t offset, uint64_t size) {
    if (!size || size > 64 * 1024 * 1024) {
        invalid(@"Invalid JSON length in %@: %llu", file, size);
        return nil;
    }
    NSMutableData *data = [NSMutableData dataWithLength:size];
    if (pread(fd, data.mutableBytes, size, offset) != (ssize_t)size) {
        invalid(@"Cannot read %llu bytes of metadata from %@", size, file);
        return nil;
    }
    NSError *error = nil;
    id json = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
    if (![json isKindOfClass:NSDictionary.class]) {
        invalid(@"Invalid JSON in %@: %@", file, error.localizedDescription ?: @"expected an object");
        return nil;
    }
    return json;
}

static NSDictionary *document(int dir, NSString *file) {
    uint64_t size;
    int fd = open_file(dir, file, &size);
    if (fd < 0) return nil;
    NSDictionary *json = read_json(fd, file, 0, size);
    close(fd);
    return json;
}

static uint32_t indexer_owner(uint32_t layer) {
    return layer < 2 ? layer : layer - (layer - 2) % 4;
}

static bool check_config(NSDictionary *config) {
    NSDictionary *text = config[@"text_config"];
    NSDictionary *quant = config[@"quantization_config"];
    if (![config[@"model_type"] isEqual:@"glm_loop"] || ![text isKindOfClass:NSDictionary.class] ||
        ![quant isKindOfClass:NSDictionary.class] || ![quant[@"quant_method"] isEqual:@"mxfp4"] ||
        ![quant[@"fp8_channelwise_layers"] isKindOfClass:NSArray.class]) {
        return invalid(@"Expected a glm_loop MXFP4/FP8 text model in config.json");
    }
    NSDictionary *expected = @{
        @"model_type": @"glm_loop_text", @"dtype": @"bfloat16", @"hidden_act": @"silu",
        @"hidden_size": @6144, @"vocab_size": @(GLM54_VOCAB), @"tie_word_embeddings": @NO,
        @"num_hidden_layers": @(GLM54_LAYERS), @"num_nextn_predict_layers": @1,
        @"intermediate_size": @12288, @"moe_intermediate_size": @2048, @"first_k_dense_replace": @3,
        @"n_routed_experts": @(GLM54_EXPERTS), @"n_shared_experts": @1, @"num_experts_per_tok": @8,
        @"moe_router_dtype": @"float32", @"norm_topk_prob": @YES, @"routed_scaling_factor": @2.5,
        @"n_group": @1, @"topk_group": @1, @"topk_method": @"noaux_tc", @"scoring_func": @"sigmoid",
        @"num_attention_heads": @64, @"num_key_value_heads": @64, @"attention_bias": @NO,
        @"q_lora_rank": @2048, @"kv_lora_rank": @512, @"qk_head_dim": @256,
        @"qk_nope_head_dim": @192, @"qk_rope_head_dim": @64, @"v_head_dim": @256,
        @"rms_norm_eps": @1e-5, @"max_position_embeddings": @1048576, @"rope_interleave": @YES,
        @"rope_parameters": @{@"rope_theta": @8000000, @"rope_type": @"default",
                              @"partial_rotary_factor": @1.0, @"mrope_section": @[@8, @12, @12]},
        @"index_n_heads": @32, @"index_head_dim": @128, @"index_topk": @2048,
        @"indexer_rope_interleave": @YES, @"loop_prelude_layers": @26, @"loop_layers": @28,
        @"loop_cycles": @2, @"loop_coda_layers": @24, @"loop_swa_window": @128,
    };
    for (NSString *key in expected) {
        id value = text[key];
        if (![value isEqual:expected[key]] ||
            CFGetTypeID((__bridge CFTypeRef)value) != CFGetTypeID((__bridge CFTypeRef)expected[key])) {
            return invalid(@"Expected text_config.%@ = %@", key, expected[key]);
        }
    }
    for (NSString *key in @[@"layer_types", @"mlp_layer_types", @"indexer_types"]) {
        NSArray *types = text[key];
        if (![types isKindOfClass:NSArray.class] || types.count != GLM54_LAYERS) {
            return invalid(@"Expected %d entries in text_config.%@", GLM54_LAYERS, key);
        }
    }
    for (uint32_t i = 0; i < GLM54_LAYERS; i++) {
        if (![text[@"layer_types"][i] isEqual:@"indexed_attention"] ||
            ![text[@"mlp_layer_types"][i] isEqual:i < 3 ? @"dense" : @"sparse"] ||
            ![text[@"indexer_types"][i] isEqual:indexer_owner(i) == i ? @"full" : @"shared"]) {
            return invalid(@"Unsupported attention, MLP or indexer type at layer %u", i);
        }
    }
    return true;
}

typedef enum { BF16, F32, FP8, MXFP4, E8M0 } storage;
typedef struct {
    glm54_span *span;
    storage type;
    uint32_t rows, cols;
} tensor_spec;

typedef struct {
    NSMutableDictionary<NSString *, NSValue *> *tensors;
    NSMutableSet<NSString *> *channelwise;
    bool mtp;
} manifest;

// Build the expected names first so each shard header can be discarded after one pass.
static void tensor(manifest *m, NSString *name, glm54_span *span, storage type, uint32_t rows, uint32_t cols) {
    tensor_spec spec = {span, type, rows, cols};
    m->tensors[name] = [NSValue valueWithBytes:&spec objCType:@encode(tensor_spec)];
}

static void projection(manifest *m, NSString *name, glm54_matrix *matrix, storage type,
                       uint32_t rows, uint32_t cols) {
    if (type == FP8) [m->channelwise addObject:name];
    tensor(m, [name stringByAppendingString:@".weight"], &matrix->w, type, rows, type == FP8 ? cols : cols / 2);
    tensor(m, [name stringByAppendingString:@".weight_scale"], &matrix->scale,
           type == FP8 ? F32 : E8M0, rows, type == FP8 ? 1 : cols / 32);
}

static void ffn(manifest *m, NSString *prefix, glm54_ffn *f, storage type, uint32_t inner) {
    projection(m, [prefix stringByAppendingString:@"gate_proj"], &f->gate, type, inner, 6144);
    projection(m, [prefix stringByAppendingString:@"up_proj"], &f->up, type, inner, 6144);
    projection(m, [prefix stringByAppendingString:@"down_proj"], &f->down, type, 6144, inner);
}

static void text_tensors(manifest *m, glm54_weights *w) {
    tensor(m, @"lm_head.weight", &w->output, BF16, GLM54_VOCAB, 6144);
    tensor(m, @"model.language_model.embed_tokens.weight", &w->embedding, BF16, GLM54_VOCAB, 6144);
    tensor(m, @"model.language_model.norm.weight", &w->norm, BF16, 6144, 0);
    for (int i = 0; i < 2; i++) {
        tensor(m, [NSString stringWithFormat:@"loop_region_gate_1_%d.weight", i], &w->gate[i], BF16, 1, 6144);
        tensor(m, [NSString stringWithFormat:@"loop_region_gate_1_%d.bias", i], &w->bias[i], BF16, 1, 0);
    }
    for (uint32_t i = 0; i < GLM54_LAYERS + m->mtp; i++) @autoreleasepool {
        glm54_layer *l = &w->layer[i];
        l->owner = indexer_owner(i);
        NSString *prefix = [NSString stringWithFormat:@"model.language_model.layers.%u.", i];
        if (i == GLM54_LAYERS) {
            tensor(m, [prefix stringByAppendingString:@"enorm.weight"], &w->enorm, BF16, 6144, 0);
            tensor(m, [prefix stringByAppendingString:@"hnorm.weight"], &w->hnorm, BF16, 6144, 0);
            tensor(m, [prefix stringByAppendingString:@"eh_proj.weight"], &w->eh, BF16, 6144, 12288);
            tensor(m, [prefix stringByAppendingString:@"shared_head.norm.weight"], &w->draft_norm, BF16, 6144, 0);
        }
        tensor(m, [prefix stringByAppendingString:@"input_layernorm.weight"], &l->input_norm, BF16, 6144, 0);
        tensor(m, [prefix stringByAppendingString:@"post_attention_layernorm.weight"], &l->post_norm, BF16, 6144, 0);
        NSString *a = [prefix stringByAppendingString:@"self_attn."];
        tensor(m, [a stringByAppendingString:@"q_a_layernorm.weight"], &l->q_norm, BF16, 2048, 0);
        tensor(m, [a stringByAppendingString:@"kv_a_layernorm.weight"], &l->kv_norm, BF16, 512, 0);
        projection(m, [a stringByAppendingString:@"q_a_proj"], &l->qa, FP8, 2048, 6144);
        projection(m, [a stringByAppendingString:@"q_b_proj"], &l->qb, FP8, 16384, 2048);
        projection(m, [a stringByAppendingString:@"kv_a_proj_with_mqa"], &l->kva, FP8, 576, 6144);
        projection(m, [a stringByAppendingString:@"kv_b_proj"], &l->kvb, FP8, 28672, 512);
        projection(m, [a stringByAppendingString:@"o_proj"], &l->out, FP8, 6144, 16384);
        if (l->owner == i) {
            NSString *idx = [a stringByAppendingString:@"indexer."];
            projection(m, [idx stringByAppendingString:@"wq_b"], &l->idx_q, FP8, 4096, 2048);
            projection(m, [idx stringByAppendingString:@"wk"], &l->idx_k, FP8, 128, 6144);
            tensor(m, [idx stringByAppendingString:@"weights_proj.weight"], &l->idx_weights, BF16, 32, 6144);
            tensor(m, [idx stringByAppendingString:@"k_norm.weight"], &l->idx_norm, BF16, 128, 0);
            tensor(m, [idx stringByAppendingString:@"k_norm.bias"], &l->idx_bias, BF16, 128, 0);
        }
        NSString *mlp = [prefix stringByAppendingString:@"mlp."];
        if (i < 3) {
            ffn(m, mlp, &l->shared, FP8, 12288);
            continue;
        }
        tensor(m, [mlp stringByAppendingString:@"gate.weight"], &l->router, BF16, GLM54_EXPERTS, 6144);
        tensor(m, [mlp stringByAppendingString:@"gate.e_score_correction_bias"], &l->correction, F32, GLM54_EXPERTS, 0);
        ffn(m, [mlp stringByAppendingString:@"shared_experts."], &l->shared, FP8, 2048);
        for (uint32_t e = 0; e < GLM54_EXPERTS; e++) {
            ffn(m, [mlp stringByAppendingFormat:@"experts.%u.", e], &l->expert[e], MXFP4, 2048);
        }
    }
}

static bool excluded(NSString *name, bool mtp) {
    return [name hasPrefix:@"model.visual."] || (!mtp && [name hasPrefix:@"model.language_model.layers.78."]);
}

static uint64_t integer(id value) {
    if (![value isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)value) != CFNumberGetTypeID() ||
        CFNumberIsFloatType((__bridge CFNumberRef)value) || [value longLongValue] < 0) return UINT64_MAX;
    return [value unsignedLongLongValue];
}

static bool bind_header(manifest *m, NSDictionary *index, NSString *file, NSDictionary *header,
                        uint32_t shard, uint64_t base, uint64_t payload) {
    static NSString *const dtype[] = {@"BF16", @"F32", @"F8_E4M3", @"U8", @"U8"};
    static const uint8_t width[] = {2, 4, 1, 1, 1};
    static const uint8_t alignment[] = {2, 4, 4, 4, 1};
    NSMutableIndexSet *used = [NSMutableIndexSet indexSet];
    for (NSString *name in header) {
        if ([name isEqual:@"__metadata__"]) continue;
        NSDictionary *entry = header[name];
        if (![index[name] isEqual:file] || ![entry isKindOfClass:NSDictionary.class]) {
            return invalid(@"Invalid or misindexed tensor %@ in %@", name, file);
        }
        NSArray *offsets = entry[@"data_offsets"];
        if (![offsets isKindOfClass:NSArray.class] || offsets.count != 2) {
            return invalid(@"Expected two data offsets for %@ in %@", name, file);
        }
        uint64_t start = integer(offsets[0]), end = integer(offsets[1]);
        if (start >= end || end > payload || [used intersectsIndexesInRange:NSMakeRange(start, end - start)]) {
            return invalid(@"Invalid or overlapping offsets for %@ in %@", name, file);
        }
        [used addIndexesInRange:NSMakeRange(start, end - start)];
        if (excluded(name, m->mtp)) continue;
        NSValue *value = m->tensors[name];
        if (!value) return invalid(@"Unexpected tensor %@ in %@", name, file);
        tensor_spec spec;
        [value getValue:&spec size:sizeof(spec)];
        NSArray *shape = entry[@"shape"];
        if (![entry[@"dtype"] isEqual:dtype[spec.type]] || ![shape isKindOfClass:NSArray.class] ||
            shape.count != (spec.cols ? 2 : 1) || integer(shape[0]) != spec.rows ||
            (spec.cols && integer(shape[1]) != spec.cols)) {
            return invalid(@"Wrong dtype or shape for %@ in %@: expected %@ %@", name, file, dtype[spec.type],
                           spec.cols ? @[@(spec.rows), @(spec.cols)] : @[@(spec.rows)]);
        }
        uint64_t bytes = (uint64_t)spec.rows * (spec.cols ? spec.cols : 1) * width[spec.type];
        if (end - start != bytes || (base + start) % alignment[spec.type]) {
            return invalid(@"Invalid byte count or alignment for %@ in %@", name, file);
        }
        *spec.span = (glm54_span){shard, base + start};
        [m->tensors removeObjectForKey:name];
    }
    if (used.count != payload) return invalid(@"Unaccounted payload bytes in %@", file);
    return true;
}

static id<MTLBuffer> map_shard(id<MTLDevice> device, int fd, NSString *file, uint64_t size,
                               manifest *m, NSDictionary *index, uint32_t shard) {
    uint64_t header_size;
    if (size < 8 || pread(fd, &header_size, 8, 0) != 8 || header_size > size - 8) {
        invalid(@"Invalid safetensors header length in %@", file);
        return nil;
    }
    NSUInteger length = NSRoundUpToMultipleOfPageSize(size);
    if (length > device.maxBufferLength) {
        invalid(@"%@ exceeds the Metal buffer limit of %lu bytes", file, device.maxBufferLength);
        return nil;
    }
    NSDictionary *header = read_json(fd, file, 8, header_size);
    uint64_t base = 8 + header_size;
    if (!header || !bind_header(m, index, file, header, shard, base, size - base)) return nil;

    // Metal needs whole pages. Tensor bounds above use the unrounded file size.
    void *map = mmap(NULL, length, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        invalid(@"Cannot map %@: %s", file, strerror(errno));
        return nil;
    }
    id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:map length:length options:MTLResourceStorageModeShared
                                               deallocator:^(void *ptr, NSUInteger len) { munmap(ptr, len); }];
    if (!buffer) {
        munmap(map, length);
        invalid(@"Metal could not register %@ (%lu bytes)", file, length);
    }
    return buffer;
}

static NSArray<id<MTLBuffer>> *load_text(id<MTLDevice> device, int dir, glm54_weights *weights, bool mtp) {
    NSDictionary *config = document(dir, @"config.json");
    if (!config || !check_config(config)) return nil;
    NSDictionary *index = document(dir, @"model.safetensors.index.json")[@"weight_map"];
    if (![index isKindOfClass:NSDictionary.class] || !index.count) {
        invalid(@"Missing or invalid weight_map in model.safetensors.index.json");
        return nil;
    }
    manifest m = {[NSMutableDictionary dictionary], [NSMutableSet set], mtp};
    text_tensors(&m, weights);
    for (id name in config[@"quantization_config"][@"fp8_channelwise_layers"]) {
        if ([name isKindOfClass:NSString.class] && excluded(name, mtp)) continue;
        if (![m.channelwise containsObject:name]) {
            invalid(@"Unexpected or duplicate FP8 projection: %@", name);
            return nil;
        }
        [m.channelwise removeObject:name];
    }
    if (m.channelwise.count) {
        invalid(@"Missing channelwise FP8 projection: %@", m.channelwise.anyObject);
        return nil;
    }
    NSMutableSet<NSString *> *files = [NSMutableSet set];
    NSCharacterSet *bad = [NSCharacterSet characterSetWithCharactersInString:
        @"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"].invertedSet;
    for (NSString *name in index) {
        NSString *file = index[name];
        if (![file isKindOfClass:NSString.class] || ![file hasSuffix:@".safetensors"] ||
            [file rangeOfCharacterFromSet:bad].location != NSNotFound) {
            invalid(@"Invalid shard filename for %@", name);
            return nil;
        }
        if (excluded(name, mtp)) continue;
        if (!m.tensors[name]) {
            invalid(@"Unexpected text tensor in weight_map: %@", name);
            return nil;
        }
        [files addObject:file];
    }
    NSMutableArray<id<MTLBuffer>> *buffers = [NSMutableArray arrayWithCapacity:files.count];
    for (NSString *file in [files.allObjects sortedArrayUsingSelector:@selector(compare:)]) @autoreleasepool {
        uint64_t size;
        int fd = open_file(dir, file, &size);
        if (fd < 0) return nil;
        id<MTLBuffer> buffer = map_shard(device, fd, file, size, &m, index, (uint32_t)buffers.count);
        close(fd);
        if (!buffer) return nil;
        [buffers addObject:buffer];
    }
    if (m.tensors.count) {
        invalid(@"Missing text tensor: %@", m.tensors.keyEnumerator.nextObject);
        return nil;
    }
    return buffers;
}

#include "ds4_glm54_vision.m"

NSArray<id<MTLBuffer>> *glm54_load(id<MTLDevice> device, const char *root, glm54_weights *weights, bool mtp) {
    @autoreleasepool {
        if (!device || !root || !*root || !weights) {
            invalid(@"Expected a Metal device, checkpoint directory and weight table");
            return nil;
        }
        int dir = open(root, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dir < 0) {
            invalid(@"Cannot open checkpoint directory %s: %s", root, strerror(errno));
            return nil;
        }
        NSArray<id<MTLBuffer>> *buffers = load_text(device, dir, weights, mtp);
        close(dir);
        return buffers;
    }
}
