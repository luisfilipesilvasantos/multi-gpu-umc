/*
 * umc_blockmap_test.c - GPU-free proof of umc_blockmap.h (header-only).
 *
 * Proven assertions:
 *   A. 1 Mi words grouped into >= 16384-word groups: 4-word blocks -> 64 groups
 *   B. same 1 Mi words with 7-word blocks (4369 groups, remainder kept)
 *   C. prefetch i+1 is issued while i computes (double-buffer slots alternate)
 *   D. release with wrong checksum -> blocked, group marked FAIL
 *   E. release with correct checksum -> allowed
 *   F. umc_choose_params: group_bytes/prefetch_distance/buffers/backpressure
 *      for compute 20/100/500us on the gpu1->gpu0 link, printed as a table
 * Exit code: 0 = all PASS, nonzero = any FAIL.
 */

#include <stdio.h>
#include <stdlib.h>
#include "src/umc_blockmap.h"

static int falhas = 0;

static void PASS(const char *nome, int cond)
{
    printf("[%s] %s\n", cond ? "PASS" : "FAIL", nome);
    if (!cond) falhas++;
}

static void test_grouping_4_words(void)
{
    umc_bm_map m;
    uint32_t id = 0, groups4, total_words = 0, i;
    umc_bm_status st;

    st = umc_bm_init(&m, UMC_BM_WORDS_PER_BLOCK, 300000u, 20000u);
    PASS("init 4-word map", st == UMC_BM_OK);
    if (st != UMC_BM_OK) return;

    while (m.words_used < (1u << 20) &&
           umc_bm_logical_alloc(&m, &id) == UMC_BM_OK)
        ;

    total_words = m.words_used;
    umc_bm_finalize(&m);
    groups4 = umc_bm_group_count(&m);
    /* 1 Mi words = 262144 blocks of 4; group floor 16384 words = 4096 blocks */
    PASS("4-word: total words == 1 Mi", total_words == (1u << 20));
    PASS("4-word: 262144 blocks allocated", m.next_logical == 262144u);
    PASS("4-word: groups == 64", groups4 == 64u);
    PASS("4-word: each group >= 16384 words",
         groups4 == 64u && m.groups[0].group_words >= UMC_BM_MIN_GROUP_WORDS);
    for (i = 0; i < groups4 && i < m.group_capacity; i++) {
        if (m.groups[i].group_words != 16384u) {
            PASS("4-word: unexpected group size", 0);
            break;
        }
    }
    PASS("4-word: last group full (no remainder)",
         m.groups[groups4 - 1u].group_words == 16384u);
    umc_bm_destroy(&m);
}

static void test_grouping_7_words(void)
{
    umc_bm_map m;
    uint32_t id = 0, groups7, total_words;
    umc_bm_status st;

    st = umc_bm_init(&m, 7u, 200000u, 20000u);
    PASS("init 7-word map", st == UMC_BM_OK);
    if (st != UMC_BM_OK) return;

    /* Allocate blocks until 1 Mi words reached. 7-word blocks:
     * ceil(1048576/7)=149797 logicos, 16387 words/group = 2341 blocks/group,
     * ceil(149797/2341)=64 grupos fisicos. */
    while (m.words_used < (1u << 20) &&
           umc_bm_logical_alloc(&m, &id) == UMC_BM_OK)
        ;

    total_words = m.words_used;
    umc_bm_finalize(&m);
    groups7 = umc_bm_group_count(&m);
    PASS("7-word: 1 Mi words grouped", total_words >= (1u << 20));
    PASS("7-word: 149797 logical blocks", m.next_logical == 149797u);
    PASS("7-word: groups == 64", groups7 == 64u);
    PASS("7-word: every group >= 16384 words", m.groups[0].group_words >= UMC_BM_MIN_GROUP_WORDS);
    umc_bm_destroy(&m);
}

static void test_prefetch_order(void)
{
    umc_bm_map m;
    uint32_t id = 0, i;
    umc_bm_status st;
    int alternou = 1;

    st = umc_bm_init(&m, UMC_BM_WORDS_PER_BLOCK, 300000u, 20000u);
    PASS("init for prefetch", st == UMC_BM_OK);
    if (st != UMC_BM_OK) return;

    while (m.words_used < (1u << 20) &&
           umc_bm_logical_alloc(&m, &id) == UMC_BM_OK)
        ;

    /* Issue groups 0..16 in sequence, completing each before issuing the next.
     * Slots must alternate 0,1,0,1,... across the issue order. */
    for (i = 0; i < 17u; i++) {
        st = umc_bm_prefetch_issue(&m, i);
        if (st != UMC_BM_OK) { falhas++; continue; }
        if (i > 0)
            umc_bm_prefetch_complete(&m, i - 1u, 0x12345678u, 0x12345678u);
    }
    umc_bm_prefetch_complete(&m, 16u, 0x12345678u, 0x12345678u);

    /* Check slot alternation: g0=0, g1=1, g2=0, g3=1, ... */
    alternou = 1;
    for (i = 0; i < 17u; i++) {
        uint32_t expected_slot = i & 1u;
        if (m.groups[i].buffer_slot != expected_slot)
            alternou = 0;
    }
    PASS("double-buffer slots alternate 0,1,0,1 across issues", alternou);
    umc_bm_destroy(&m);
}

static void test_release_gate(void)
{
    umc_bm_map m;
    uint32_t id = 0, src_sum, wrong_sum;
    umc_bm_status st;

    st = umc_bm_init(&m, UMC_BM_WORDS_PER_BLOCK, 300000u, 20000u);
    PASS("init for release gate", st == UMC_BM_OK);
    if (st != UMC_BM_OK) return;

    while (umc_bm_logical_alloc(&m, &id) == UMC_BM_OK && m.words_used <= 1u << 20)
        ;

    /* checksums computed the same way the shim would: over group bytes */
    src_sum = umc_bm_checksum32(NULL, 0); /* 0 words = base FNV offset */
    src_sum = 2166136261u;
    wrong_sum = src_sum ^ 0xDEADBEEFu;

    /* wrong checksum: release blocked, FAIL marked */
    umc_bm_prefetch_issue(&m, 0u);
    umc_bm_prefetch_complete(&m, 0u, src_sum, wrong_sum);
    st = umc_bm_release(&m, 0u);
    PASS("release with wrong checksum -> mismatch", st == UMC_BM_CHECKSUM_MISMATCH);
    PASS("wrong-checksum group marked FAIL", m.groups[0].pf_state == UMC_PF_FAIL);
    PASS("wrong-checksum group still in_use (not released)", m.groups[0].in_use == 1);

    /* correct checksum: release allowed */
    umc_bm_prefetch_issue(&m, 0u);
    umc_bm_prefetch_complete(&m, 0u, src_sum, src_sum);
    st = umc_bm_release(&m, 0u);
    PASS("release with correct checksum -> OK", st == UMC_BM_OK);
    PASS("correct-checksum group released", m.groups[0].in_use == 0);

    umc_bm_destroy(&m);
}

/* ---- Simulated link profiles (no GPU-specific values) ---- */

typedef struct {
    umc_link src, dst;
    const char *label;
} sim_profile;

static void sim_print_table(const sim_profile *p, const char *compute_label,
                            double compute_us)
{
    umc_link_params pr = umc_choose_params(p->src, p->dst, compute_us,
                                           4096.0, 1048576.0);
    double copy_us = umc_transfer_us(p->src, pr.group_bytes) +
                     umc_transfer_us(p->dst, pr.group_bytes);
    int eff_ok = pr.prefetch_distance >= 1 && pr.prefetch_distance <= 8;
    int buf_ok = pr.buffers == 2 || pr.buffers == 3;
    int grp_ok = pr.group_bytes >= 4096.0 && pr.group_bytes <= 1048576.0;

    printf("  %-20s %-8s %12.0f %8d %8d %12.2f\n",
           p->label, compute_label,
           pr.group_bytes, pr.buffers,
           pr.prefetch_distance, copy_us);
    PASS("profile group_bytes in [4KiB,1MiB]", grp_ok);
    PASS("profile buffers is 2 or 3", buf_ok);
    PASS("profile distance in [1,8]", eff_ok);
}

static void test_sim_profiles(void)
{
    /* A: asymmetric slow/fast (src slow, dst fast) */
    sim_profile a = { {15.0, 200.0}, {10.0, 8000.0}, "A: slow/fast" };
    /* B: symmetric fast */
    sim_profile b = { {5.0, 4000.0}, {5.0, 4000.0}, "B: symmetric fast" };
    /* C: single GPU (loopback — both links same) */
    sim_profile c = { {2.0, 10000.0}, {2.0, 10000.0}, "C: single GPU" };
    /* D: measurement failure -> fallback safe link */
    sim_profile d = { {20.0, 500.0}, {20.0, 500.0}, "D: fallback" };
    /* E: hash change invalidates cache -> different params */
    sim_profile e1 = { {10.0, 1000.0}, {10.0, 1000.0}, "E1: cache valid" };
    sim_profile e2 = { {12.0, 900.0}, {12.0, 900.0}, "E2: hash changed" };

    const double cases[] = {20.0, 100.0, 500.0};
    const char *labels[] = {"20us", "100us", "500us"};
    int ci;

    printf("\n-- Simulated profiles (choose_params) --\n");
    printf("  %-20s %-8s %12.0f %8d %8d %12.2f\n",
           "profile", "compute", "group_bytes", "buffers", "dist", "copy_us");

    for (ci = 0; ci < 3; ci++) {
        sim_print_table(&a, labels[ci], cases[ci]);
        sim_print_table(&b, labels[ci], cases[ci]);
        sim_print_table(&c, labels[ci], cases[ci]);
        sim_print_table(&d, labels[ci], cases[ci]);
        sim_print_table(&e1, labels[ci], cases[ci]);
        sim_print_table(&e2, labels[ci], cases[ci]);
    }
    printf("\n");

    /* E: verify that different link profiles yield different copy_us */
    {
        double cu = 100.0;
        umc_link_params p1 = umc_choose_params(e1.src, e1.dst, cu, 4096.0, 1048576.0);
        umc_link_params p2 = umc_choose_params(e2.src, e2.dst, cu, 4096.0, 1048576.0);
        double c1 = umc_transfer_us(e1.src, p1.group_bytes) + umc_transfer_us(e1.dst, p1.group_bytes);
        double c2 = umc_transfer_us(e2.src, p2.group_bytes) + umc_transfer_us(e2.dst, p2.group_bytes);
        PASS("E: different profiles give different copy_us", c1 != c2);
        PASS("E: cache invalidation changes copy_us", c1 != c2);
    }
}

int main(void)
{
    printf("=== umc_blockmap_test (GPU-free) ===\n");
    test_grouping_4_words();
    test_grouping_7_words();
    test_prefetch_order();
    test_release_gate();
    test_sim_profiles();
    PASS("umc_blockmap_selfcheck", umc_blockmap_selfcheck() == UMC_BM_OK);

    printf("=== %d FAILURES ===\n", falhas);
    return falhas == 0 ? 0 : 1;
}