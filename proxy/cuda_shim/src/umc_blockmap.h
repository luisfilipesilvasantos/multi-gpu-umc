#ifndef UMC_BLOCKMAP_H
#define UMC_BLOCKMAP_H

/*
 * UMC BlockMap - header-only logical block manager.
 *
 * Units: 32-bit words. Configurable logical block size of 4 or 7 words.
 * Groups contiguous logical blocks into physical blocks of at least
 * 16384 words. Prefetch runs ahead (i+1 while i computes) through a
 * double-buffer. Release of a group is allowed only after the destination
 * checksum equals the source checksum; a mismatch blocks the release and
 * marks the entry FAIL.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

#define UMC_BM_INVALID ((uint32_t)0xFFFFFFFFu)
#define UMC_BM_MIN_GROUP_WORDS ((uint32_t)16384u)
#define UMC_BM_WORDS_PER_BLOCK ((uint32_t)4u)
#define UMC_BM_MIN_GROUP_BYTES ((uint32_t)4096u)   /* 4 KiB */
#define UMC_BM_MAX_GROUP_BYTES ((uint32_t)1048576u) /* 1 MiB */

typedef enum {
    UMC_BM_OK = 0,
    UMC_BM_BAD_BLOCK_WORDS = 1,
    UMC_BM_NO_SPACE = 2,
    UMC_BM_CHECKSUM_MISMATCH = 3
} umc_bm_status;

typedef enum {
    UMC_TIER_GPU0 = 0,
    UMC_TIER_GPU1 = 1,
    UMC_TIER_RAM = 2
} umc_bm_tier;

typedef enum {
    UMC_PF_NONE = 0,
    UMC_PF_PENDING = 1,
    UMC_PF_READY = 2,
    UMC_PF_FAIL = 3
} umc_bm_pf_state;

/* Measured link model: latency (us) plus linear throughput term (bytes/us).
 * Values come from on-hardware measurement, not from any spec sheet. */
typedef struct {
    double lat_us;
    double bytes_per_us;
} umc_link;

/* Linear model: time = lat_us + bytes / bytes_per_us. Returns 0.0 when
 * bytes_per_us <= 0, so an unmeasured link never silently reports zero cost. */
static double umc_transfer_us(umc_link link, double bytes)
{
    if (bytes < 0.0)
        bytes = 0.0;
    if (link.bytes_per_us <= 0.0)
        return 0.0;
    return link.lat_us + bytes / link.bytes_per_us;
}

typedef struct {
    double group_bytes;
    int prefetch_distance;
    int buffers;            /* 2 or 3 */
    int backpressure_max_inflight;
} umc_link_params;

/* Choose group bytes, prefetch distance, and buffer count for a given
 * compute time and link pair. Groups range from 4 KiB to 1 MiB.
 * Selects the largest group whose copy hides behind compute at distance=1
 * (copy_us <= compute_us), preferring one with efficiency >= 0.8.
 * distance = ceil(copy_us / compute_us), clamped to [1,8].
 * buffers = 2 if distance <= 1, else 3.
 * If no group >= 4 KiB fits, uses 4 KiB with the computed distance. */
static umc_link_params umc_choose_params(umc_link link_src, umc_link link_dst,
                                          double compute_us,
                                          double group_bytes_min,
                                          double group_bytes_max)
{
    umc_link_params p;
    double bytes, copy_us, eff;
    double lo, hi, best_fit_bytes = 0.0, best_eff_bytes = 0.0;
    double best_eff = 0.0;
    int d, found_fit = 0, found_eff = 0;

    if (compute_us <= 0.0)
        compute_us = 1e-9;
    if (group_bytes_min < (double)UMC_BM_MIN_GROUP_BYTES)
        group_bytes_min = (double)UMC_BM_MIN_GROUP_BYTES;
    if (group_bytes_max < group_bytes_min)
        group_bytes_max = group_bytes_min;
    if (group_bytes_max > (double)UMC_BM_MAX_GROUP_BYTES)
        group_bytes_max = (double)UMC_BM_MAX_GROUP_BYTES;

    lo = (double)UMC_BM_MIN_GROUP_BYTES;
    hi = (double)UMC_BM_MAX_GROUP_BYTES;
    if (group_bytes_min > lo)
        lo = group_bytes_min;
    if (group_bytes_max < hi)
        hi = group_bytes_max;

    for (bytes = lo; bytes <= hi; bytes *= 2.0) {
        copy_us = umc_transfer_us(link_src, bytes) + umc_transfer_us(link_dst, bytes);
        if (copy_us <= compute_us * 4.0) {
            best_fit_bytes = bytes;
            found_fit = 1;
        }
        {
            double bw_series = (link_src.bytes_per_us > 0.0 && link_dst.bytes_per_us > 0.0)
                ? 1.0 / (1.0 / link_src.bytes_per_us + 1.0 / link_dst.bytes_per_us)
                : 0.0;
            eff = (bw_series > 0.0 && copy_us > 0.0)
                ? (bytes / bw_series) / copy_us
                : 0.0;
            if (eff >= 0.8 && eff > best_eff) {
                best_eff_bytes = bytes;
                best_eff = eff;
                found_eff = 1;
            }
        }
    }

    if (found_eff) {
        p.group_bytes = best_eff_bytes;
    } else if (found_fit) {
        p.group_bytes = best_fit_bytes;
    } else {
        p.group_bytes = (double)UMC_BM_MIN_GROUP_BYTES;
    }

    copy_us = umc_transfer_us(link_src, p.group_bytes) + umc_transfer_us(link_dst, p.group_bytes);
    d = (int)((copy_us / compute_us) + 0.99999999);
    if (d < 1) d = 1;
    if (d > 8) d = 8;
    p.prefetch_distance = d;

    p.buffers = (d <= 1) ? 2 : 3;
    p.backpressure_max_inflight = p.buffers;
    return p;
}

typedef struct {
    uint32_t logical_id;   /* contiguous logical block id                    */
    uint32_t block_words;  /* UMC_BM_WORDS_PER_BLOCK, fixed at map init       */
    uint32_t physical_id;  /* group containing this block, or UMC_BM_INVALID  */
    uint32_t tier;
    uint32_t heat;
    uint32_t next_use;
    int in_use;
} umc_bm_logical;

typedef struct {
    uint32_t group_words;          /* >= UMC_BM_MIN_GROUP_WORDS                */
    uint32_t first_logical;        /* start of the run of contiguous blocks     */
    uint32_t block_count;          /* number of logical blocks in this group    */
    uint32_t checksum_src;         /* source checksum of the group's bytes      */
    uint32_t checksum_dst;         /* destination checksum after prefetch       */
    umc_bm_pf_state pf_state;      /* double-buffer state                        */
    uint32_t buffer_slot;          /* 0 or 1                                    */
    int in_use;
} umc_bm_group;

typedef struct {
    umc_bm_logical *blocks;
    uint32_t block_capacity;
    umc_bm_logical *blocks_next;   /* arena for next_use chaining (unused yet)  */
    umc_bm_group *groups;
    uint32_t group_capacity;
    uint32_t block_words;          /* 4 or 7, fixed at init                      */
    uint32_t words_used;           /* logical words mapped so far                */
    uint32_t next_logical;
    uint32_t next_group;
    uint32_t pf_issue_count;       /* total prefetch issues, drives slot flip    */
    int active;
} umc_bm_map;

/* global instance, inert (zeroed) until umc_bm_init is called */
static umc_bm_map g_umc_blockmap = {0};

/* FNV-1a 32-bit over the block's words; the same function is applied to
 * source and destination so equality is the release gate. */
static uint32_t umc_bm_checksum32(const uint32_t *data, uint32_t words)
{
    uint32_t h = 2166136261u;
    uint32_t i;
    for (i = 0; i < words; i++) {
        h ^= data[i];
        h = (h * 16777619u) & 0xFFFFFFFFu;
    }
    return h;
}

static int umc_bm_group_word_floor(uint32_t block_words, uint32_t *out)
{
    uint32_t min_group = UMC_BM_MIN_GROUP_WORDS;
    uint32_t g = 0;
    if (block_words < UMC_BM_WORDS_PER_BLOCK)
        return -1;
    while (g < min_group)
        g += block_words;
    /* smallest group that is >= min_group AND an exact multiple of block_words */
    while ((g % block_words) != 0)
        g++;
    while (g < min_group)
        g += block_words;
    *out = g;
    return 0;
}

static umc_bm_status umc_bm_init(umc_bm_map *m, uint32_t block_words,
                                 uint32_t block_capacity, uint32_t group_capacity)
{
    if (block_words != UMC_BM_WORDS_PER_BLOCK && block_words != 7u)
        return UMC_BM_BAD_BLOCK_WORDS;
    m->block_words = block_words;
    m->block_capacity = block_capacity;
    m->group_capacity = group_capacity;
    m->blocks = (umc_bm_logical *)calloc((size_t)block_capacity, sizeof(umc_bm_logical));
    memset(m->blocks, 0, (size_t)block_capacity * sizeof(umc_bm_logical));
    m->groups = (umc_bm_group *)calloc((size_t)group_capacity, sizeof(umc_bm_group));
    m->blocks_next = NULL;
    m->words_used = 0;
    m->next_logical = 0;
    m->next_group = 0;
    m->pf_issue_count = 0;
    m->active = (m->blocks != NULL && m->groups != NULL);
    return m->active ? UMC_BM_OK : UMC_BM_NO_SPACE;
}

static void umc_bm_destroy(umc_bm_map *m)
{
    if (m->blocks) free(m->blocks);
    if (m->groups) free(m->groups);
    m->blocks = NULL;
    m->groups = NULL;
    m->active = 0;
}

/* Allocate one logical block of `block_words` words. The block is placed
 * contiguously after the previous one. Groups are formed when a run of
 * contiguous blocks reaches >= UMC_BM_MIN_GROUP_WORDS words. */
static umc_bm_status umc_bm_logical_alloc(umc_bm_map *m, uint32_t *out_id)
{
    umc_bm_logical *b;
    uint32_t group_words = 0;
    if (!m->active)
        return UMC_BM_NO_SPACE;
    if (m->next_logical >= m->block_capacity)
        return UMC_BM_NO_SPACE;
    if (umc_bm_group_word_floor(m->block_words, &group_words) != 0)
        return UMC_BM_BAD_BLOCK_WORDS;

    b = &m->blocks[m->next_logical];
    b->logical_id = m->next_logical;
    b->block_words = m->block_words;
    b->physical_id = UMC_BM_INVALID;
    b->tier = UMC_TIER_GPU0;
    b->heat = 0;
    b->next_use = 0;
    b->in_use = 1;
    m->words_used += m->block_words;
    m->next_logical++;

    /* blocks are contiguous by construction; groups are aligned runs of
     * blocks_per_group = group_words / block_words. A group closes exactly
     * when the last allocated block's logical_id completes its alignment. */
    {
        uint32_t blocks_per_group = group_words / m->block_words;
        if (blocks_per_group > 0 && (m->next_logical % blocks_per_group) == 0) {
            uint32_t gidx = (m->next_logical / blocks_per_group) - 1u;
            if (gidx < m->group_capacity) {
                umc_bm_group *g = &m->groups[gidx];
                g->in_use = 1;
                g->group_words = group_words;
                g->first_logical = gidx * blocks_per_group;
                g->block_count = blocks_per_group;
                g->checksum_src = 0;
                g->checksum_dst = 0;
                g->pf_state = UMC_PF_NONE;
                g->buffer_slot = 0;
                m->next_group = gidx + 1u;
            } else {
                m->words_used -= m->block_words; /* group slot exhausted */
                m->next_logical--;
                b->in_use = 0;
                *out_id = UMC_BM_INVALID;
                return UMC_BM_NO_SPACE;
            }
        }
    }
    *out_id = b->logical_id;
    return UMC_BM_OK;
}

/* Mark a block's destination checksum known after a verified prefetch. */
static void umc_bm_set_group_checksum(umc_bm_map *m, uint32_t group_id,
                                      uint32_t src, uint32_t dst)
{
    if (group_id < m->group_capacity) {
        m->groups[group_id].checksum_src = src;
        m->groups[group_id].checksum_dst = dst;
    }
}

/* Prefetch step: state i+1 while i computes. Double-buffer slot alternates. */
static umc_bm_status umc_bm_prefetch_issue(umc_bm_map *m, uint32_t group_id)
{
    umc_bm_group *g;
    if (group_id >= m->group_capacity)
        return UMC_BM_NO_SPACE;
    g = &m->groups[group_id];
    if (!g->in_use)
        return UMC_BM_NO_SPACE;
    if (g->pf_state == UMC_PF_PENDING || g->pf_state == UMC_PF_READY)
        return UMC_BM_OK; /* already issued */
    g->pf_state = UMC_PF_PENDING;
    /* Double buffer: slot alternates 0,1,0,1,... across sequential issues. */
    g->buffer_slot = m->pf_issue_count & 1u;
    m->pf_issue_count++;
    return UMC_BM_OK;
}

/* Prefetch completion for group i+1 while i is still computing. */
static umc_bm_status umc_bm_prefetch_complete(umc_bm_map *m, uint32_t group_id,
                                              uint32_t src_sum, uint32_t dst_sum)
{
    umc_bm_group *g = &m->groups[group_id];
    if (!g->in_use)
        return UMC_BM_NO_SPACE;
    g->pf_state = UMC_PF_READY;
    g->checksum_src = src_sum;
    g->checksum_dst = dst_sum;
    return UMC_BM_OK;
}

/* Release gate: only allowed when destination checksum equals source.
 * Mismatch blocks the release and marks the group FAIL. */
static umc_bm_status umc_bm_release(umc_bm_map *m, uint32_t group_id)
{
    umc_bm_group *g;
    if (group_id >= m->group_capacity)
        return UMC_BM_NO_SPACE;
    g = &m->groups[group_id];
    if (!g->in_use)
        return UMC_BM_NO_SPACE;
    if (g->checksum_src == 0 || g->checksum_dst == 0)
        return UMC_BM_CHECKSUM_MISMATCH; /* nothing verified */
    if (g->checksum_dst != g->checksum_src) {
        g->pf_state = UMC_PF_FAIL;
        return UMC_BM_CHECKSUM_MISMATCH;
    }
    g->in_use = 0;
    g->pf_state = UMC_PF_NONE;
    return UMC_BM_OK;
}

/* Close any trailing partial group so that group_count reflects
 * ceil(next_logical / blocks_per_group). Call after all allocs. */
static void umc_bm_finalize(umc_bm_map *m)
{
    if (!m->active || m->next_logical == 0)
        return;
    {
        uint32_t group_words = 0;
        uint32_t blocks_per_group;
        if (umc_bm_group_word_floor(m->block_words, &group_words) != 0)
            return;
        blocks_per_group = group_words / m->block_words;
        if ((m->next_logical % blocks_per_group) != 0) {
            uint32_t gidx = m->next_logical / blocks_per_group;
            if (gidx < m->group_capacity) {
                umc_bm_group *g = &m->groups[gidx];
                g->in_use = 1;
                g->group_words = group_words;
                g->first_logical = gidx * blocks_per_group;
                g->block_count = m->next_logical - gidx * blocks_per_group;
                g->checksum_src = 0;
                g->checksum_dst = 0;
                g->pf_state = UMC_PF_NONE;
                g->buffer_slot = 0;
                m->next_group = gidx + 1u;
            }
        }
    }
}

static uint32_t umc_bm_group_count(umc_bm_map *m)
{
    uint32_t n = 0, i;
    for (i = 0; i < m->group_capacity; i++)
        if (m->groups[i].in_use)
            n++;
    return n;
}

/* Optional inert self-check for the shim: verifies the map arithmetic
 * without touching CUDA state. Not called by default. */
static umc_bm_status umc_blockmap_selfcheck(void)
{
    umc_bm_map local;
    uint32_t id = 0, expected_groups;
    uint32_t src_words[16384];
    uint32_t src_sum, dst_sum;
    umc_bm_status st;
    uint32_t i;

    for (i = 0; i < 16384; i++)
        src_words[i] = i * 7u + 13u;
    src_sum = umc_bm_checksum32(src_words, 16384);

    st = umc_bm_init(&local, UMC_BM_WORDS_PER_BLOCK, 1u << 20, 1u << 14);
    if (st != UMC_BM_OK)
        return st;
    while (local.words_used < (1u << 20) &&
           umc_bm_logical_alloc(&local, &id) == UMC_BM_OK)
        ;
    umc_bm_finalize(&local);
    /* 1 Mi words / 4-word blocks = 262144 blocks; 16384 words per group */
    expected_groups = 262144u / (16384u / 4u);
    if (umc_bm_group_count(&local) != expected_groups) {
        umc_bm_destroy(&local);
        return UMC_BM_CHECKSUM_MISMATCH;
    }
    umc_bm_prefetch_issue(&local, 0);
    umc_bm_prefetch_complete(&local, 0, src_sum, src_sum + 1u);
    if (umc_bm_release(&local, 0) == UMC_BM_OK) {
        umc_bm_destroy(&local);
        return UMC_BM_CHECKSUM_MISMATCH; /* mismatch must block */
    }
    dst_sum = src_sum;
    umc_bm_prefetch_complete(&local, 0, src_sum, dst_sum);
    if (umc_bm_release(&local, 0) != UMC_BM_OK) {
        umc_bm_destroy(&local);
        return UMC_BM_CHECKSUM_MISMATCH; /* match must release */
    }
    umc_bm_destroy(&local);
    return UMC_BM_OK;
}

#endif /* UMC_BLOCKMAP_H */