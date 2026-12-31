#ifndef UMC_CALIB_H
#define UMC_CALIB_H

/*
 * UMC Calib - header-only generic hardware calibration.
 * No GPU-specific values. Fallback-safe.
 */

#include <stdint.h>
#include <stddef.h>
#include <math.h>

#define UMC_CALIB_MAX_GPUS   8
#define UMC_CALIB_SAFE_LAT   20.0   /* us */
#define UMC_CALIB_SAFE_BW    500.0  /* bytes/us */
#define UMC_CALIB_THRASH     0.05
#define UMC_CALIB_MAX_AGE    3600.0 /* seconds */

typedef struct {
    double lat_us;
    double bytes_per_us;
    int valid;
} umc_link_meas;

typedef struct {
    int gpu_count;
    uint64_t vram_bytes[UMC_CALIB_MAX_GPUS];
    int link_gen[UMC_CALIB_MAX_GPUS];
    int link_width[UMC_CALIB_MAX_GPUS];
    uint64_t ram_free;
    int p2p[UMC_CALIB_MAX_GPUS][UMC_CALIB_MAX_GPUS];
    const char *driver_ver;
    uint32_t hash;
} umc_hw_profile;

typedef struct {
    umc_hw_profile profile;
    umc_link_meas link[UMC_CALIB_MAX_GPUS][UMC_CALIB_MAX_GPUS];
    uint32_t cached_hash;
    double timestamp;
    int valid;
} umc_calib_state;

/* Safe default link: latency 20us, bandwidth 500 B/us */
static umc_link_meas umc_calib_safe_link(void)
{
    umc_link_meas m;
    m.lat_us = UMC_CALIB_SAFE_LAT;
    m.bytes_per_us = UMC_CALIB_SAFE_BW;
    m.valid = 0;
    return m;
}

/* Compute a simple hash from hardware profile fields */
static uint32_t umc_calib_compute_hash(const umc_hw_profile *prof)
{
    uint32_t h = 2166136261u;
    int i, j;
    uint64_t v;

    h ^= (uint32_t)prof->gpu_count; h *= 16777619u;
    for (i = 0; i < prof->gpu_count && i < UMC_CALIB_MAX_GPUS; i++) {
        v = prof->vram_bytes[i];
        h ^= (uint32_t)(v & 0xFFFFFFFF); h *= 16777619u;
        h ^= (uint32_t)(v >> 32); h *= 16777619u;
        h ^= (uint32_t)prof->link_gen[i]; h *= 16777619u;
        h ^= (uint32_t)prof->link_width[i]; h *= 16777619u;
        for (j = 0; j < UMC_CALIB_MAX_GPUS; j++) {
            h ^= (uint32_t)prof->p2p[i][j]; h *= 16777619u;
        }
    }
    v = prof->ram_free;
    h ^= (uint32_t)(v & 0xFFFFFFFF); h *= 16777619u;
    return h;
}

/* Check if cache is still valid: same hash and not too old */
static int umc_calib_cache_valid(const umc_calib_state *st,
                                 const umc_hw_profile *prof,
                                 double now)
{
    if (!st->valid)
        return 0;
    if (st->cached_hash != umc_calib_compute_hash(prof))
        return 0;
    if (now - st->timestamp > UMC_CALIB_MAX_AGE)
        return 0;
    return 1;
}

/* Autotune placement: proportional to free VRAM, fallback to safe link */
static void umc_calib_autotune_placement(umc_calib_state *st, int gpu_id, double *out_score)
{
    double vram_frac;
    uint64_t total = 0;
    int i;

    for (i = 0; i < st->profile.gpu_count && i < UMC_CALIB_MAX_GPUS; i++)
        total += st->profile.vram_bytes[i];

    if (total == 0 || gpu_id < 0 || gpu_id >= st->profile.gpu_count) {
        *out_score = 0.5; /* neutral fallback */
        return;
    }

    vram_frac = (double)st->profile.vram_bytes[gpu_id] / (double)total;
    *out_score = vram_frac;
}

/* Recalibrate if needed: returns 1 if recalibration should happen */
static int umc_calib_needs_recalib(const umc_calib_state *st,
                                   const umc_hw_profile *prof,
                                   double thrash_rate,
                                   double now)
{
    if (!st->valid)
        return 1;
    if (st->cached_hash != umc_calib_compute_hash(prof))
        return 1;
    if (thrash_rate > UMC_CALIB_THRASH)
        return 1;
    if (now - st->timestamp > UMC_CALIB_MAX_AGE)
        return 1;
    return 0;
}

#endif /* UMC_CALIB_H */