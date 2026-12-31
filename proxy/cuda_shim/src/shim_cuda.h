#ifndef UMC_SHIM_CUDA_H
#define UMC_SHIM_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Pool tier identifiers (must match pool_manager.c) */
typedef enum {
    UMC_TIER_GPU0   = 0,
    UMC_TIER_GPU1   = 1,
    UMC_TIER_RAM    = 2,
    UMC_TIER_FROZEN = 3
} umc_tier;

/*
 * umc_pool_register: register an allocation with the pool manager.
 * Returns the assigned tier.
 */
umc_tier umc_pool_register(uint64_t ptr, size_t size, umc_tier hint);

/*
 * umc_pool_unregister: remove an allocation from the pool.
 * Returns 0 on success, -1 if not found.
 */
int umc_pool_unregister(uint64_t ptr);

/*
 * umc_pool_stats: get current pool usage by tier.
 */
void umc_pool_stats(size_t* gpu0_used, size_t* gpu1_used, size_t* ram_used);

/*
 * umc_pool_init / umc_pool_shutdown: lifecycle management.
 */
void umc_pool_init(void);
void umc_pool_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* UMC_SHIM_CUDA_H */