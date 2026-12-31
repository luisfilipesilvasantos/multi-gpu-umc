#include "umc_pool.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned long long rng_state = 12345ULL;

static unsigned long long lcg(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695041916959703ULL;
    return rng_state >> 33;
}

static size_t rand_size(void) {
    /* uniform in [4KiB, 256KiB] in 4KiB steps */
    size_t steps = 1 + (size_t)(lcg() % 65); /* 1..65 -> 4KiB..260KiB, clamp */
    size_t sz = steps * 4096;
    if (sz > 256 * 1024) sz = 256 * 1024;
    return sz;
}

#define CHURN 10000
#define N 64

static size_t run_case(const char *label, size_t cap) {
    pool_init();
    pool.cap_bytes = cap;

    void *ptrs[N];
    size_t sizes[N];
    size_t max_live = 0;

    for (int i = 0; i < CHURN; i++) {
        if (i < N) {
            sizes[i] = rand_size();
            ptrs[i] = pool_alloc(sizes[i], (unsigned long long)i);
            if (sizes[i] > max_live) max_live = sizes[i];
        } else {
            int victim = (int)(lcg() % N);
            pool_free(ptrs[victim], (unsigned long long)victim);
            sizes[victim] = rand_size();
            ptrs[victim] = pool_alloc(sizes[victim], (unsigned long long)victim);
            if (sizes[victim] > max_live) max_live = sizes[victim];
        }
    }

    size_t total = pool.used_bytes + pool.retained_bytes;
    pool_report(label);

    int ok = (pool.used_bytes <= pool.cap_bytes) &&
             (pool.retained_bytes <= pool.cap_bytes) &&
             (total <= pool.cap_bytes + max_live) &&
             (pool.evictions > 0);

    printf("cap=%zu used=%zu retained=%zu total=%zu max_live=%zu PASS=%s\n",
           pool.cap_bytes, pool.used_bytes, pool.retained_bytes,
           total, max_live, ok ? "PASS" : "FAIL");
    return ok ? 0u : 1u;
}

int main(void) {
    unsigned rc = 0u;

    rc |= run_case("churn10000_cap4MiB", 4u * 1024 * 1024);
    rc |= run_case("churn10000_cap256KiB", 256u * 1024);

    printf("EXIT=%u\n", rc);
    return (int)rc;
}