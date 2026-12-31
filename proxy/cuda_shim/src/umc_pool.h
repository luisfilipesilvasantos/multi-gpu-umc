#ifndef UMC_POOL_H
#define UMC_POOL_H
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define POOL_SLOTS 256

typedef struct {
    void *ptr;
    size_t size;
    int free;
    long long heat;
    unsigned long long key;
} UmcSlot;

typedef struct {
    UmcSlot slots[POOL_SLOTS];
    size_t cap_bytes;
    size_t used_bytes;   /* sum of sizes of slots currently in use (free==0) */
    size_t retained_bytes; /* sum of sizes of free slots retained for reuse */
    long long clock;
    long long hits, misses, evictions;
} UmcPool;

static UmcPool pool = {0};

static void pool_init(void) { memset(&pool, 0, sizeof(pool)); }

static void pool_account_free(UmcSlot *s) {
    if (s->free) return;
    pool.used_bytes -= s->size;
    pool.retained_bytes += s->size;
    s->free = 1;
}

static void *pool_alloc(size_t size, unsigned long long key) {
    /* best-fit reuse: smallest free slot >= size */
    int best = -1;
    for (int i = 0; i < POOL_SLOTS; i++) {
        if (!pool.slots[i].free || pool.slots[i].size < size) continue;
        if (best < 0 || pool.slots[i].size < pool.slots[best].size) best = i;
    }
    if (best >= 0) {
        pool.hits++;
        UmcSlot *s = &pool.slots[best];
        s->free = 0;
        pool.retained_bytes -= s->size;
        pool.used_bytes += size;
        s->size = size;
        s->key = key;
        s->heat = ++pool.clock;
        return s->ptr;
    }
    pool.misses++;
    void *p = malloc(size);
    if (!p) return NULL;
    /* evict LRU until used+size fits cap */
    while (pool.used_bytes + size > pool.cap_bytes) {
        int lru = -1;
        for (int i = 0; i < POOL_SLOTS; i++) {
            if (!pool.slots[i].free && pool.slots[i].ptr) {
                if (lru < 0 || pool.slots[i].heat < pool.slots[lru].heat) lru = i;
            }
        }
        if (lru < 0) break;
        UmcSlot *s = &pool.slots[lru];
        pool.used_bytes -= s->size;
        free(s->ptr);
        memset(s, 0, sizeof(UmcSlot));
        s->free = 1;
        pool.evictions++;
    }
    /* find free slot for new entry */
    int slot = -1;
    for (int i = 0; i < POOL_SLOTS; i++) {
        if (pool.slots[i].free) { slot = i; break; }
    }
    if (slot < 0) { free(p); return NULL; }
    pool.retained_bytes -= pool.slots[slot].size;
    pool.slots[slot].ptr = p;
    pool.slots[slot].size = size;
    pool.slots[slot].free = 0;
    pool.slots[slot].heat = ++pool.clock;
    pool.slots[slot].key = key;
    pool.used_bytes += size;
    return p;
}

static void pool_free(void *ptr, unsigned long long key) {
    (void)key;
    for (int i = 0; i < POOL_SLOTS; i++) {
        if (!pool.slots[i].free && pool.slots[i].ptr == ptr) {
            pool_account_free(&pool.slots[i]);
            return;
        }
    }
}

static void pool_report(const char *label) {
    long long total = pool.hits + pool.misses;
    double hr = total > 0 ? (double)pool.hits / total * 100.0 : 0.0;
    printf("%s hits=%lld misses=%lld evictions=%lld used=%zu retained=%zu total=%zu hit_rate=%.2f%%\n",
           label, pool.hits, pool.misses, pool.evictions,
           pool.used_bytes, pool.retained_bytes,
           pool.used_bytes + pool.retained_bytes, hr);
}

#endif