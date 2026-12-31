/*
 * UMC CUDA Shim - pool_manager.c
 *
 * Manages the allocation pool and communicates with umc_service.py
 * over HTTP to decide tier placement for tracked blocks.
 *
 * For the prototype: tracks which tier each allocation landed in
 * and exposes a simple query API. Migration logic is stubbed.
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Pool tier identifiers */
typedef enum {
    TIER_GPU0   = 0,  /* RTX 5060 Ti (16GB) - primary compute */
    TIER_GPU1   = 1,  /* RTX 3060 (12GB)    - storage tier    */
    TIER_RAM    = 2,  /* System RAM                      */
    TIER_FROZEN = 3   /* Disk (requires UMC_FROZEN_DIR) */
} umc_tier;

#define MAX_BLOCKS 4096

typedef struct {
    unsigned long long ptr;
    size_t             size;
    umc_tier           tier;
    int                pinned;
    int                active;
} block_entry;

static block_entry blocks[MAX_BLOCKS];
static int         block_count = 0;
static CRITICAL_SECTION pool_lock;

/* ----------------------------------------------------------------
 * Pool manager API
 * ---------------------------------------------------------------- */

/*
 * umc_pool_register:
 *   Registers an allocation with the pool manager.
 *   Returns the assigned tier.
 *   For the prototype: always returns TIER_GPU0.
 */
umc_tier umc_pool_register(unsigned long long ptr, size_t size, umc_tier hint)
{
    umc_tier tier = hint;

    /* Prototype: simple first-fit on GPU0, overflow to GPU1 */
    if (tier == TIER_GPU0) {
        size_t gpu0_used = 0;
        size_t gpu0_max  = 16ull * 1024 * 1024 * 1024; /* 16 GB */
        for (int i = 0; i < block_count; i++) {
            if (blocks[i].active && blocks[i].tier == TIER_GPU0)
                gpu0_used += blocks[i].size;
        }
        if (gpu0_used + size > gpu0_max)
            tier = TIER_GPU1;
    }

    EnterCriticalSection(&pool_lock);
    if (block_count < MAX_BLOCKS) {
        blocks[block_count].ptr    = ptr;
        blocks[block_count].size   = size;
        blocks[block_count].tier   = tier;
        blocks[block_count].pinned = 0;
        blocks[block_count].active = 1;
        block_count++;
        int idx = block_count - 1;
        LeaveCriticalSection(&pool_lock);
        return tier;
    }
    LeaveCriticalSection(&pool_lock);
    return TIER_GPU0; /* fallback */
}

/*
 * umc_pool_unregister:
 *   Removes an allocation from the pool.
 *   Returns 0 on success, -1 if not found.
 */
int umc_pool_unregister(unsigned long long ptr)
{
    EnterCriticalSection(&pool_lock);
    for (int i = 0; i < block_count; i++) {
        if (blocks[i].active && blocks[i].ptr == ptr) {
            blocks[i].active = 0;
            LeaveCriticalSection(&pool_lock);
            return 0;
        }
    }
    LeaveCriticalSection(&pool_lock);
    return -1;
}

/*
 * umc_pool_stats:
 *   Returns current pool usage summary.
 *   Called periodically for monitoring/debugging.
 */
void umc_pool_stats(size_t* gpu0_used, size_t* gpu1_used, size_t* ram_used)
{
    size_t g0 = 0, g1 = 0, r = 0;
    EnterCriticalSection(&pool_lock);
    for (int i = 0; i < block_count; i++) {
        if (!blocks[i].active) continue;
        switch (blocks[i].tier) {
        case TIER_GPU0: g0 += blocks[i].size; break;
        case TIER_GPU1: g1 += blocks[i].size; break;
        case TIER_RAM:  r  += blocks[i].size; break;
        }
    }
    LeaveCriticalSection(&pool_lock);
    *gpu0_used = g0;
    *gpu1_used = g1;
    *ram_used  = r;
}

/* ----------------------------------------------------------------
 * Initialization / teardown
 * ---------------------------------------------------------------- */
void umc_pool_init(void)
{
    InitializeCriticalSection(&pool_lock);
    fprintf(stderr, "[UMC_POOL] pool_manager initialized (max %d blocks)\n", MAX_BLOCKS);
}

void umc_pool_shutdown(void)
{
    DeleteCriticalSection(&pool_lock);
    fprintf(stderr, "[UMC_POOL] pool_manager shut down (%d blocks tracked)\n", block_count);
}