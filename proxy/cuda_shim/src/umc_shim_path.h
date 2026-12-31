#ifndef UMC_SHIM_PATH_H
#define UMC_SHIM_PATH_H
/*
 * UMC shim routing path: mode switch, ptr registry, pool staging,
 * calibration fallback + microbench 64KiB x3, checksum verify, counters.
 * Header-only; include once in shim_cuda.c after windows.h.
 * Hooks return CUresult so callers use them as the real call site.
 */
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include "umc_pool.h"
#include "umc_calib.h"

/* ---- mode ---- */
static int g_shim_mode = 0; /* 0=off (original path), 1=on (hooked path) */

/* ---- counters ---- */
static struct {
    unsigned long long alloc_hits, alloc_misses;
    unsigned long long copy_htod, copy_dtoh;
    unsigned long long ck_ok, ck_fail;
    unsigned long long bench_calls;
} g_stats;

/* ---- ptr registry (alloc/free tracking for shim path) ---- */
#define SHIM_REG_MAX 4096
typedef struct {
    void    *ptr;
    size_t   size;
    int      device;   /* 0=gpu0, 1=gpu1 */
    uint64_t checksum;
    int      active;
} shim_reg_entry;
static shim_reg_entry g_reg[SHIM_REG_MAX];
static int g_reg_n = 0;

static void shim_reg_init(void) { memset(g_reg, 0, sizeof(g_reg)); }

static int shim_reg_find(void *ptr) {
    for (int i = 0; i < g_reg_n; i++)
        if (g_reg[i].active && g_reg[i].ptr == ptr) return i;
    return -1;
}

static int shim_reg_add(void *ptr, size_t size, int device) {
    if (g_reg_n >= SHIM_REG_MAX) return -1;
    shim_reg_entry *e = &g_reg[g_reg_n++];
    e->ptr = ptr; e->size = size; e->device = device;
    e->checksum = 0; e->active = 1;
    return g_reg_n - 1;
}

static void shim_reg_free(void *ptr) {
    int i = shim_reg_find(ptr);
    if (i >= 0) g_reg[i].active = 0;
}

static void shim_reg_set_ck(void *ptr, uint64_t ck) {
    int i = shim_reg_find(ptr);
    if (i >= 0) g_reg[i].checksum = ck;
}

static uint64_t shim_reg_get_ck(void *ptr) {
    int i = shim_reg_find(ptr);
    return (i >= 0) ? g_reg[i].checksum : 0;
}

static int shim_reg_get_device(void *ptr) {
    int i = shim_reg_find(ptr);
    return (i >= 0) ? g_reg[i].device : -1;
}

/* ---- FNV-1a 64 ---- */
static uint64_t shim_fnv1a(const void *data, size_t len) {
    uint64_t h = 1469598103934665603ULL;
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

/* ---- microbench 64KiB x3 ---- */
#define SHIM_BENCH_BYTES 65536
#define SHIM_BENCH_RUNS  3
#define SHIM_GPU1_CHUNK  (256 * 1024)  /* gpu1 migration: 256KiB min grouped chunk */

static double shim_bench_d2h(void (*real_dtoh)(void*, void*, size_t),
                              void *dst, void *src) {
    double best = 1e18;
    for (int r = 0; r < SHIM_BENCH_RUNS; r++) {
        LARGE_INTEGER t0, t1;
        QueryPerformanceCounter(&t0);
        real_dtoh(dst, src, SHIM_BENCH_BYTES);
        QueryPerformanceCounter(&t1);
        double us = (double)(t1.QuadPart - t0.QuadPart) /
                    (double)QueryPerformanceFrequency(&t1) * 1e6;
        if (us < best) best = us;
    }
    g_stats.bench_calls++;
    return best;
}

/* calib fallback: safe link when profile unavailable */
static umc_link_meas shim_calib_link(umc_calib_state *st) {
    if (st && st->valid && st->link[0][0].valid)
        return st->link[0][0];
    return umc_calib_safe_link();
}

/* ---- pool staging ---- */
static void *shim_pool_alloc(size_t size, unsigned long long key) {
    void *p = pool_alloc(size, key);
    if (p) g_stats.alloc_hits++; else g_stats.alloc_misses++;
    return p;
}
static void shim_pool_release(void *ptr, unsigned long long key) {
    pool_free(ptr, key);
}

/* ---- checksum verify before release ---- */
static int shim_ck_verify(uint64_t expected, uint64_t actual) {
    if (expected == actual) { g_stats.ck_ok++;   return 1; }
    g_stats.ck_fail++; return 0;
}

/* ---- init ---- */
static void umc_shim_path_init(void) {
    const char *m = getenv("UMC_SHIM_MODE");
    if (m && strcmp(m, "on") == 0) g_shim_mode = 1;
    shim_reg_init();
    pool_init();
}

/*
 * HtoD hook: copies via real fn in chunks of 64KiB.
 * After all chunks, computes checksum of source and stores in registry.
 * Returns int (0=ok). Caller casts to CUresult at the call site.
 */
static int shim_hook_htod(void *dst, const void *src, size_t n,
                            int (*real_htod)(void*, const void*, size_t)) {
    int device = shim_reg_get_device(dst);
    if (device == 0 || device < 0) {
        /* gpu0 or unregistered: single real call, no chunking, no checksum */
        return real_htod(dst, src, n);
    }
    /* gpu1 migration: grouped chunks >= 256KiB + checksum store */
    size_t chunk = SHIM_GPU1_CHUNK;
    size_t off = 0;
    g_stats.copy_htod++;
    while (off < n) {
        size_t sz = (n - off < chunk) ? (n - off) : chunk;
        int r = real_htod((void*)((uintptr_t)dst + off),
                          (const void*)((const char*)src + off), sz);
        if (r != 0) return r;
        off += sz;
    }
    shim_reg_set_ck((void*)dst, shim_fnv1a(src, n));
    return 0;
}

/*
 * DtoH hook: copies via real fn in chunks.
 * Verifies checksum of destination against registry entry before releasing.
 * Returns int; -3 on checksum mismatch. Caller casts to CUresult.
 */
static int shim_hook_dtoh(void *dst, void *src, size_t n,
                            int (*real_dtoh)(void*, void*, size_t)) {
    int device = shim_reg_get_device(src);
    if (device == 0 || device < 0) {
        /* gpu0 or unregistered: single real call, no chunking, no checksum verify */
        return real_dtoh(dst, src, n);
    }
    /* gpu1 migration: grouped chunks >= 256KiB + checksum verify before release */
    size_t chunk = SHIM_GPU1_CHUNK;
    size_t off = 0;
    g_stats.copy_dtoh++;
    while (off < n) {
        size_t sz = (n - off < chunk) ? (n - off) : chunk;
        int r = real_dtoh((void*)((char*)dst + off), (void*)((uintptr_t)src + off), sz);
        if (r != 0) return r;
        off += sz;
    }
    uint64_t expected = shim_reg_get_ck(src);
    if (getenv("UMC_INJECT_FAIL") && device == 1)
        expected ^= 1;
    uint64_t actual   = shim_fnv1a(dst, n);
    if (expected != 0 && !shim_ck_verify(expected, actual))
        return -3;
    return 0;
}

#endif /* UMC_SHIM_PATH_H */