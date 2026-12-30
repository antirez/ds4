#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "ds4_ssd_ram.h"

int main(void) {
    /* Two matrices per expert, with space for a leading partial page. */
    const size_t stride = 5 * DS4_RAM_ALIGN;
    const uint32_t keys = 3 * 512;
    const size_t budget = 3 * stride + keys * sizeof(int32_t) + 1024;
    assert(!ds4_ram_create(0, 3, 512, stride));
    assert(!ds4_ram_create(stride, 3, 512, stride));
    ds4_ram_cache *c = ds4_ram_create(budget, 3, 512, stride);
    assert(c && c->cap == 3 && c->bytes <= budget);

    bool hit;
    uint8_t *a = ds4_ram_take(c, 511, &hit);
    assert(!hit && (uintptr_t)a % DS4_RAM_ALIGN == 0);
    memset(a, 42, stride);
    uint8_t *b = ds4_ram_take(c, 512 + 511, &hit);
    assert(!hit && a != b);
    /* Registration covers a suffix, starting with the first LRU victim. */
    assert(!ds4_ram_pinned(c, a));
    c->pinned_bytes = stride;
    assert(ds4_ram_pinned(c, a) && !ds4_ram_pinned(c, b));
    assert(!ds4_ram_pinned(c, NULL));
    c->pinned_bytes = c->cap * stride;
    assert(ds4_ram_pinned(c, c->data));
    c->pinned_bytes = 0;
    uint8_t *d = ds4_ram_take(c, 512 + 1, &hit);
    assert(!hit && d != a && d != b);
    assert(ds4_ram_take(c, 511, &hit) == a && hit);
    assert(a[0] == 42 && a[stride - 1] == 42);
    assert(ds4_ram_take(c, 1024 + 511, &hit) == b && !hit);
    assert(!ds4_ram_contains(c, 512 + 511));

    /* A failed read must not leave the next request looking at partial bytes. */
    ds4_ram_forget(c, 1024 + 511);
    assert(!ds4_ram_contains(c, 1024 + 511));
    ds4_ram_take(c, 1024 + 511, &hit);
    assert(!hit && c->hits[0] == 1 && c->misses[0] == 5);
    ds4_ram_free(c);

    /* The first miss in a batch must not evict a later hit. */
    c = ds4_ram_create(2 * stride + 1024, 1, 17, stride);
    assert(c && c->cap == 2);
    a = ds4_ram_take(c, 1, &hit);
    ds4_ram_take(c, 2, &hit);
    ds4_ram_row rows[2] = {0};
    for (int pass = 0; pass < 2; pass++) {
        ds4_ram_reserve(c, 3, &rows[0], pass != 0);
        ds4_ram_reserve(c, 1, &rows[1], pass != 0);
    }
    assert(rows[1].hit && rows[1].data == a);
    assert(!rows[0].hit && rows[0].data && rows[0].data != a);
    assert(!ds4_ram_contains(c, 2) && c->hits[0] == 1 && c->misses[0] == 3);
    ds4_ram_free(c);

    /* A new prompt can reuse old decode data, without displacing it. */
    c = ds4_ram_create(stride + 1024, 1, 17, stride);
    assert(c && c->cap == 1);
    c->decode_only = true;
    assert(!ds4_ram_take(c, 3, &hit) && !hit);
    assert(!ds4_ram_contains(c, 3) && c->fills[0] == 0);
    c->decode = true;
    a = ds4_ram_take(c, 3, &hit);
    assert(a && !hit && c->fills[1] == 1);
    a[0] = 123;
    c->decode = false;
    assert(!ds4_ram_take(c, 8, &hit) && !hit);
    assert(ds4_ram_take(c, 3, &hit) == a && hit && a[0] == 123);
    assert(c->hits[0] == 1 && c->misses[0] == 2 && !c->fills[0]);
    ds4_ram_free(c);
    assert(!ds4_ram_create(UINT64_MAX, UINT32_MAX, 2, stride));
    assert(!ds4_ram_create(UINT64_MAX, 1, 2, SIZE_MAX));
    assert(!ds4_ram_create(4096, 1, 2, 0));

    /* First touches neither count as hits nor evict a resident. The
     * request history crosses phases but is separate for each layer. */
    c = ds4_ram_create(stride + 1024, 2, 17, stride);
    assert(c && c->cap == 1);
    c->second = true;
    assert(!ds4_ram_take(c, 3, &hit) && !hit && !ds4_ram_contains(c, 3));
    c->decode = true;
    assert(ds4_ram_take(c, 3, &hit) && !hit);
    assert(!ds4_ram_take(c, 20, &hit) && !hit);
    assert(ds4_ram_take(c, 3, &hit) && hit);
    assert(ds4_ram_take(c, 20, &hit) && !hit && !ds4_ram_contains(c, 3));
    ds4_ram_forget(c, 20);
    assert(!ds4_ram_contains(c, 20));
    assert(ds4_ram_take(c, 20, &hit) && !hit);
    assert(!ds4_ram_take(c, 3, &hit) && !hit);
    assert(c->misses[0] == 1 && !c->fills[0]);
    assert(c->hits[1] == 1 && c->misses[1] == 5 && c->fills[1] == 3);
    ds4_ram_free(c);

    /* Compare the indexed LRU with a scan after repeated wraps and retries. */
    for (unsigned cap = 1; cap <= 7; cap++) {
        c = ds4_ram_create(cap * stride + 1024, 1, 17, stride);
        assert(c && c->cap == cap);
        unsigned age[17] = {0};
        unsigned live = 0;
        uint32_t state = 17;
        for (unsigned i = 1; i <= 5000; i++) {
            state = 1664525u * state + 1013904223u;
            unsigned k = state % 17;
            uint8_t *p = ds4_ram_take(c, k, &hit);
            assert(hit == (age[k] != 0));
            if (hit) {
                assert(p[0] == k && p[stride - 1] == k);
            } else {
                if (live == cap) {
                    unsigned oldest = 0;
                    while (!age[oldest]) oldest++;
                    for (unsigned j = oldest + 1; j < 17; j++)
                        if (age[j] && age[j] < age[oldest]) oldest = j;
                    age[oldest] = 0;
                    live--;
                }
                p[0] = p[stride - 1] = k;
                live++;
            }
            age[k] = i;
            if (i % 31 == 0) {
                ds4_ram_forget(c, k);
                age[k] = 0;
                live--;
            }
            for (unsigned j = 0; j < 17; j++)
                assert(ds4_ram_contains(c, j) == (age[j] != 0));
        }
        ds4_ram_free(c);
    }
    puts("SSD RAM cache: PASS");
    return 0;
}
