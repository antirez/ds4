#ifndef DS4_SSD_RAM_H
#define DS4_SSD_RAM_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

enum { DS4_RAM_ALIGN = 4096 };

/* One engine, one mapped GGUF. The inference thread owns this index.
 * A layer reserves all its rows before issuing I/O. Readers can fill
 * distinct rows but must finish before the next reservation. */
typedef struct {
    uint64_t gate, up, down, gate_bytes, down_bytes;
} ds4_ram_layer;

typedef struct {
    uint32_t prev, next, key;
} ds4_ram_slot;

typedef struct {
    uint8_t     *data;
    uint32_t    *index;    /* 0 absent, UINT32_MAX seen once, otherwise slot */
    ds4_ram_slot *slot;     /* slot zero links the newest and oldest entries */
    uint32_t    cap, layers, experts;
    size_t      bytes, stride;
    const void *map;
    ds4_ram_layer *layout; /* Exact file ranges for CUDA's three-matrix path. */
    bool        decode_only, decode, second;
    size_t      pinned_bytes; /* CUDA-registered suffix of the host pool. */
    uint64_t    direct_bytes, read_bytes;
    bool        direct_read;
    uint64_t    hits[2], misses[2], fills[2]; /* prefill, decode */
} ds4_ram_cache;

static inline void ds4_ram_free(ds4_ram_cache *c) {
    if (!c) return;
    free(c->data);
    free(c->layout);
    free(c->slot);
    free(c->index);
    free(c);
}

static inline ds4_ram_cache *ds4_ram_create(uint64_t budget, uint32_t layers,
                                             uint32_t experts, size_t stride) {
    const uint64_t keys = (uint64_t)layers * experts;
    if (!keys || keys >= UINT32_MAX || !stride || stride % DS4_RAM_ALIGN ||
        stride > SIZE_MAX - sizeof(ds4_ram_slot) || budget > SIZE_MAX) return NULL;
    const uint64_t fixed = sizeof(ds4_ram_cache) + sizeof(ds4_ram_slot) +
                           keys * sizeof(uint32_t) + (uint64_t)layers * sizeof(ds4_ram_layer);
    if (budget <= fixed) return NULL;
    const uint64_t slots = (budget - fixed) / (stride + sizeof(ds4_ram_slot));
    if (!slots) return NULL;
    const uint32_t n = (uint32_t)(slots < keys ? slots : keys);
    ds4_ram_cache *c = (ds4_ram_cache *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->index = (uint32_t *)calloc(keys, sizeof(*c->index));
    c->slot = (ds4_ram_slot *)calloc(n + 1, sizeof(*c->slot));
    c->layout = (ds4_ram_layer *)calloc(layers, sizeof(*c->layout));
    void *data = NULL;
    if (!c->index || !c->slot || !c->layout || posix_memalign(&data, DS4_RAM_ALIGN, n * stride)) {
        ds4_ram_free(c);
        return NULL;
    }
    c->layers = layers;
    c->experts = experts;
    c->data = (uint8_t *)data;
    c->stride = stride;
    c->cap = n;
    c->bytes = fixed + n * (stride + sizeof(*c->slot));
    for (uint32_t i = 0; i <= n; i++) {
        c->slot[i].prev = i ? i - 1 : n;
        c->slot[i].next = i < n ? i + 1 : 0;
        c->slot[i].key = UINT32_MAX;
    }
    return c;
}

static inline bool ds4_ram_pinned(const ds4_ram_cache *c, const uint8_t *row) {
    return row && row >= c->data + (c->cap * c->stride - c->pinned_bytes);
}

static inline bool ds4_ram_contains(const ds4_ram_cache *c, uint32_t key) {
    return c->index[key] != 0 && c->index[key] != UINT32_MAX;
}

static inline void ds4_ram_move_after(ds4_ram_slot *s, uint32_t i, uint32_t after) {
    if (i == after || s[i].prev == after) return;
    s[s[i].prev].next = s[i].next;
    s[s[i].next].prev = s[i].prev;
    s[i].prev = after;
    s[i].next = s[after].next;
    s[s[i].next].prev = i;
    s[after].next = i;
}

static inline uint8_t *ds4_ram_take(ds4_ram_cache *c, uint32_t key, bool *hit) {
    uint32_t i = c->index[key];
    *hit = ds4_ram_contains(c, key);
    if (*hit) {
        c->hits[c->decode]++;
    } else {
        c->misses[c->decode]++;
        if (c->decode_only && !c->decode) return NULL;
        /* A first request needs no slot. Eviction clears the history
         * along with the mapping. Slot numbers never reach UINT32_MAX. */
        if (c->second && !i) {
            c->index[key] = UINT32_MAX;
            return NULL;
        }
        c->fills[c->decode]++;
        i = c->slot[0].prev;
        if (c->slot[i].key != UINT32_MAX) c->index[c->slot[i].key] = 0;
        c->slot[i].key = key;
        c->index[key] = i;
    }
    ds4_ram_move_after(c->slot, i, 0);
    return c->data + (i - 1) * c->stride;
}

typedef struct {
    uint8_t *data;
    bool hit;
} ds4_ram_row;

/* Both loaders pass distinct expert IDs and reserve at most cap rows.
 * Promote every hit before admitting misses so a late hit at the LRU
 * tail cannot be evicted by the first miss in the same layer. */
static inline void ds4_ram_reserve(ds4_ram_cache *c, uint32_t key, ds4_ram_row *row,
                                   bool admit) {
    if (row->data || (!admit && !ds4_ram_contains(c, key))) return;
    row->data = ds4_ram_take(c, key, &row->hit);
}

static inline void ds4_ram_forget(ds4_ram_cache *c, uint32_t key) {
    uint32_t i = c->index[key];
    if (!ds4_ram_contains(c, key)) return;
    /* On a failed fill keep the first request so the retry can fill. */
    c->index[key] = c->second ? UINT32_MAX : 0;
    c->slot[i].key = UINT32_MAX;
    ds4_ram_move_after(c->slot, i, c->slot[0].prev);
}

#endif
