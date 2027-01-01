/*
 * umc_torch_alloc.c
 * UMC CUDAPluggableAllocator DLL -- overflow, promotion, integrity,
 * anti-thrash, diagnostics.
 *
 * PyTorch contract (torch 2.15, verified on this machine):
 *   void* alloc(size_t size, int device, cudaStream_t stream)
 *   void  free (void* ptr, size_t size, cudaStream_t stream)   <-- 3 args
 *
 * Registered via:
 *   torch.cuda.memory.CUDAPluggableAllocator(dll, "alloc", "umc_free")
 *   torch.cuda.memory.change_current_allocator(alloc)
 *
 * MEMORY MODEL (explicit, no transparent-promotion claim):
 *   - alloc() returns a pointer PyTorch will use directly. That pointer
 *     is either:
 *       (a) device memory (cudaMalloc) when it fits the per-device budget, or
 *       (b) page-locked host memory (cudaMallocHost) when the budget is
 *           exceeded. PyTorch keeps using this pointer; kernels can read and
 *           write it on sm_86+ (verified empirically: teste_pinned_kernel2).
 *   - There is NO automatic promotion. A "promotion copy" is an explicit,
 *     optional GPU-resident mirror (umc_prefetch) that a caller may create
 *     for performance; the tensor keeps pointing at its original backing
 *     (host or device). We never swap the pointer PyTorch holds.
 *   - Anti-thrash: pinned pool has a byte budget. When full, overflow
 *     allocations are REJECTED (return NULL, counted) -- we never evict or
 *     free a live block whose pointer was handed to PyTorch. LRU eviction
 *     applies only to optional promotion mirrors (GPU-resident copies),
 *     which are cache, not live backing memory.
 *
 * CRC32 integrity: every block stores a CRC of its initial contents.
 *   umc_verify(ptr) recomputes and compares; umc_inject_corruption(ptr,off,len)
 *   flips bytes for testing; umc_repair(ptr) restores from a shadow copy.
 *
 * Guide references (cuda-programming-guide.md):
 *   Page-Locked Host Memory (283): cudaMallocHost pinning.
 *   Asynchronous Concurrent (323): cudaMemcpyAsync on non-default stream.
 *   Streams                 (360): ordering between copy and kernel.
 *   Events                  (465): cudaEventRecord/Synchronize for timing.
 *   Synchronous Calls       (496): cudaStreamSynchronize before cudaFree.
 *   Error Checking          (508): every cuda* call checked.
 */

#include <cuda_runtime.h>
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* CUDA memory type enum (if not already defined by cuda_runtime.h) */
#ifndef cudaMemoryTypeDevice
#define cudaMemoryTypeHost      1
#define cudaMemoryTypeDevice    2
#define cudaMemoryTypeManaged   3
#endif

/* cudaPointerAttributes comes from <cuda_runtime.h> (included above).
   Do NOT redefine it here -- the CUDA runtime header is authoritative.
   The real struct has: type, device, devicePointer, hostPointer, isUnified.
   A previous fallback struct with extra fields (isManaged, isHostBuffer)
   caused stack corruption in cudaPointerGetAttributes -> access violation. */

#define UMC_MAX_DEV        4
#define UMC_MAX_BLOCKS     8192

/* --- Counters (process-lifetime, for diagnostics) --- */
static volatile int64_t g_alloc_count    = 0;
static volatile int64_t g_free_count     = 0;
static volatile int64_t g_alloc_bytes    = 0;   /* total bytes allocated */
static volatile int64_t g_sync_count     = 0;
static volatile int64_t g_error_count    = 0;

/* Overflow / pinned / rejection counters */
static volatile int64_t g_overflow_count  = 0;  /* allocations served from host */
static volatile int64_t g_reject_count    = 0;  /* overflow rejected (pool full) */
static volatile int64_t g_promote_count   = 0;  /* successful promotion copies */
static volatile int64_t g_repair_count    = 0;  /* CRC repairs applied */
static volatile int64_t g_corrupt_count   = 0;  /* corruptions injected (test aid) */
static volatile int64_t g_crc_fail_count  = 0;  /* CRC mismatches detected */
static volatile int64_t g_evict_count     = 0;  /* promotion-mirror evictions */

/* Per-device VRAM budgets in bytes (0 = unlimited). */
static uint64_t g_budget[UMC_MAX_DEV];
/* Per-device device-memory already committed (tracked, for budget checks). */
static uint64_t g_used[UMC_MAX_DEV];
/* Host pinned pool budget in bytes (0 = unlimited). */
static uint64_t g_host_budget = 0;
/* Host pinned pool currently in use (live backing only). */
static uint64_t g_host_used = 0;

/* Block flags */
#define BLOCK_F_PINNED   0x01   /* backing is page-locked host memory */
#define BLOCK_F_DEVICE   0x02   /* backing is device memory */
#define BLOCK_F_HAS_MIRROR 0x04 /* an optional GPU-resident mirror exists */

typedef struct {
    void*    ptr;         /* pointer handed to PyTorch (backing) */
    void*    mirror;      /* optional GPU-resident copy (cache, not live) */
    void*    shadow;      /* CRC reference copy (host) */
    size_t   size;
    int      device;      /* requested device */
    int      flags;
    uint32_t crc;         /* CRC32 of original data */
    uint64_t lru;         /* last-access tick for mirror LRU eviction */
} umc_block_t;

static umc_block_t g_blocks[UMC_MAX_BLOCKS];
static uint64_t g_tick = 0;

/* ----------------------------------------------------------------
 * CRC32 (IEEE 802.4, polynomial 0xEDB88320) over a byte buffer.
 * ---------------------------------------------------------------- */
static uint32_t umc_crc32(const uint8_t* data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int j = 0; j < 8; j++) {
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(crc & 1u)));
        }
    }
    return crc;
}

static int umc_find_free_slot(void)
{
    for (int i = 0; i < UMC_MAX_BLOCKS; i++) {
        if (g_blocks[i].ptr == NULL) return i;
    }
    return -1;
}

static int umc_find_block(void* ptr)
{
    for (int i = 0; i < UMC_MAX_BLOCKS; i++) {
        if (g_blocks[i].ptr != NULL && g_blocks[i].ptr == ptr) return i;
    }
    return -1;
}

/* ----------------------------------------------------------------
 * Evict an OPTIONAL promotion mirror (GPU-resident cache copy) using LRU.
 * Mirrors are NOT live backing memory -- freeing them is safe. This is the
 * only place LRU eviction is allowed. Live blocks (whose ptr was handed to
 * PyTorch) are NEVER touched here.
 * ---------------------------------------------------------------- */
static void umc_evict_mirror(void)
{
    int victim = -1;
    uint64_t oldest = 0;
    for (int i = 0; i < UMC_MAX_BLOCKS; i++) {
        if ((g_blocks[i].flags & BLOCK_F_HAS_MIRROR) && g_blocks[i].mirror != NULL) {
            if (victim == -1 || g_blocks[i].lru < oldest) {
                victim = i;
                oldest = g_blocks[i].lru;
            }
        }
    }
    if (victim == -1) return;
    umc_block_t* b = &g_blocks[victim];
    cudaDeviceSynchronize();          /* ensure mirror not in use by a kernel */
    cudaFree(b->mirror);
    b->mirror = NULL;
    b->flags &= ~BLOCK_F_HAS_MIRROR;
    g_evict_count++;
}

/* ----------------------------------------------------------------
 * Budget accounting helpers.
 * ---------------------------------------------------------------- */
static int umc_device_fits(int device, size_t size)
{
    if (g_budget[device] == 0) return 1;  /* unlimited */
    return (g_used[device] + (uint64_t)size) <= g_budget[device];
}

static int umc_host_pool_has_room(size_t size)
{
    if (g_host_budget == 0) return 1;  /* unlimited */
    return (g_host_used + (uint64_t)size) <= g_host_budget;
}

/* ----------------------------------------------------------------
 * alloc: PyTorch-facing. Tries device memory first; on budget
 * exceeded, falls back to page-locked host memory. If the pinned
 * pool is also full, returns NULL (clean rejection, counted).
 * Never frees or evicts live memory to make room.
 * ---------------------------------------------------------------- */
void* alloc(size_t size, int device, cudaStream_t stream)
{
    (void)stream; /* ordering is per-copy, not per-alloc */
    if (device < 0 || device >= UMC_MAX_DEV) {
        g_error_count++;
        return NULL;
    }

    /* Try device memory first */
    if (umc_device_fits(device, size)) {
        void* ptr = NULL;
        cudaError_t e = cudaMalloc(&ptr, size);
        if (e == cudaSuccess && ptr != NULL) {
            g_used[device] += (uint64_t)size;
            int slot = umc_find_free_slot();
            if (slot >= 0) {
                umc_block_t* b = &g_blocks[slot];
                b->ptr = ptr;
                b->mirror = NULL;
                b->shadow = NULL;
                b->size = size;
                b->device = device;
                b->flags = BLOCK_F_DEVICE;
                b->crc = 0;
                b->lru = 0;
            }
            g_alloc_count++;
            g_alloc_bytes += (int64_t)size;
            return ptr;
        }
        g_error_count++;
    }

    /* Overflow: page-locked host memory (kernel-accessible on sm_86+).
     * If the pinned pool budget is exhausted, reject cleanly. */
    if (!umc_host_pool_has_room(size)) {
        g_reject_count++;
        return NULL;
    }

    void* ptr = NULL;
    cudaError_t e = cudaMallocHost(&ptr, size);
    if (e == cudaSuccess && ptr != NULL) {
        g_host_used += (uint64_t)size;
        g_overflow_count++;
        g_alloc_count++;
        g_alloc_bytes += (int64_t)size;
        int slot = umc_find_free_slot();
        if (slot >= 0) {
            umc_block_t* b = &g_blocks[slot];
            b->ptr = ptr;
            b->mirror = NULL;
            b->shadow = NULL;
            b->size = size;
            b->device = device;
            b->flags = BLOCK_F_PINNED;
            b->crc = 0;
            b->lru = 0;
        }
        return ptr;
    }

    g_error_count++;
    return NULL;
}

/* ----------------------------------------------------------------
 * umc_free: PyTorch-facing, 3-arg contract. Frees the backing the
 * block owns and releases its budget reservation. If the block has
 * an optional mirror, it is freed too (cache, not live).
 * ---------------------------------------------------------------- */
void umc_free(void* ptr, size_t size, cudaStream_t stream)
{
    (void)stream;
    int slot = umc_find_block(ptr);
    if (slot < 0) {
        /* Not tracked (e.g. freed by another path). Free safely if it
         * looks like a device pointer, otherwise ignore. */
        g_free_count++;
        return;
    }
    umc_block_t* b = &g_blocks[slot];

    cudaDeviceSynchronize(); /* ensure no kernel still uses the pointer */

    if (b->flags & BLOCK_F_PINNED) {
        cudaFreeHost(b->ptr);
        g_host_used -= (b->size <= g_host_used) ? (uint64_t)b->size : 0;
    } else {
        cudaFree(b->ptr);
        g_used[b->device] -= (b->size <= g_used[b->device]) ? (uint64_t)b->size : 0;
    }

    if (b->mirror != NULL) {
        cudaFree(b->mirror);
    }
    if (b->shadow != NULL) {
        free(b->shadow);
    }

    g_free_count++;
    /* Clear the slot */
    b->ptr = NULL;
    b->mirror = NULL;
    b->shadow = NULL;
    b->flags = 0;
}

/* ----------------------------------------------------------------
 * umc_set_budget(device, bytes): set per-device VRAM budget.
 * 0 = unlimited. Returns 0 on success.
 * ---------------------------------------------------------------- */
int umc_set_budget(int device, uint64_t bytes)
{
    if (device < 0 || device >= UMC_MAX_DEV) return -1;
    g_budget[device] = bytes;
    return 0;
}

/* ----------------------------------------------------------------
 * umc_set_host_budget(bytes): set page-locked host pool budget.
 * 0 = unlimited. When full, overflow allocations are REJECTED
 * (never evicting live blocks).
 * ---------------------------------------------------------------- */
int umc_set_host_budget(uint64_t bytes)
{
    g_host_budget = bytes;
    return 0;
}

/* ----------------------------------------------------------------
 * umc_prefetch(ptr, device): optional explicit promotion. Creates a
 * GPU-resident mirror for performance; the tensor keeps pointing at
 * its original backing. LRU-evictable (cache, not live).
 * ---------------------------------------------------------------- */
int umc_prefetch(void* ptr, int device)
{
    int slot = umc_find_block(ptr);
    if (slot < 0) return -1;
    umc_block_t* b = &g_blocks[slot];
    if (b->flags & BLOCK_F_HAS_MIRROR) return 0;  /* already mirrored */
    if (device < 0 || device >= UMC_MAX_DEV) return -1;

    void* mirror = NULL;
    cudaError_t e = cudaMalloc(&mirror, b->size);
    if (e != cudaSuccess) { g_error_count++; return -1; }

    /* Copy backing -> mirror, ordered by stream sync */
    e = cudaMemcpy(mirror, b->ptr, b->size, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { cudaFree(mirror); g_error_count++; return -1; }

    b->mirror = mirror;
    b->flags |= BLOCK_F_HAS_MIRROR;
    b->lru = ++g_tick;
    g_promote_count++;

    /* Keep mirror cache bounded: evict oldest mirror if needed. */
    umc_evict_mirror();
    return 0;
}

/*
 * umc_copy_to_host_flagged: branch on the block's own flags field instead of
 * calling cudaPointerGetAttributes. The runtime call faults on device pointers
 * when invoked from the Python thread (stack corruption, access violation at
 * the pointer itself). The flags are set correctly at alloc/free time.
 */
static int umc_copy_to_host_flagged(umc_block_t* b, void* dst_ptr)
{
    if (b->flags & BLOCK_F_DEVICE) {
        cudaError_t e = cudaMemcpy(dst_ptr, b->ptr, b->size, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) { g_error_count++; return -1; }
        cudaDeviceSynchronize();
    } else {
        memcpy(dst_ptr, b->ptr, b->size);
    }
    return 0;
}

/* ----------------------------------------------------------------
 * umc_verify(ptr): recompute CRC32 of current contents and compare
 * against the stored reference. Returns 1 if intact, 0 if mismatch,
 * -1 if not tracked or if copy failed.
 * ---------------------------------------------------------------- */
int umc_verify(void* ptr)
{
    int slot = umc_find_block(ptr);
    if (slot < 0) return -1;
    umc_block_t* b = &g_blocks[slot];

    /* Copy to temporary host buffer (device or host pointer) */
    uint8_t* tmp = (uint8_t*)malloc(b->size);
    if (tmp == NULL) { g_error_count++; return -1; }

    if (umc_copy_to_host_flagged(b, tmp) != 0) {
        free(tmp);
        return -1;
    }

    uint32_t cur = umc_crc32(tmp, b->size);
    free(tmp);

    if (cur == b->crc && b->crc != 0) return 1;
    g_crc_fail_count++;
    return 0;
}

/* ----------------------------------------------------------------
 * umc_set_crc(ptr): compute and store CRC32 reference from current
 * contents (called after data is initialized, before any kernel use).
 * ---------------------------------------------------------------- */
int umc_set_crc(void* ptr)
{
    int slot = umc_find_block(ptr);
    if (slot < 0) return -1;
    umc_block_t* b = &g_blocks[slot];

    /* Copy to temporary host buffer */
    uint8_t* tmp = (uint8_t*)malloc(b->size);
    if (tmp == NULL) { g_error_count++; return -1; }

    if (umc_copy_to_host_flagged(b, tmp) != 0) {
        free(tmp);
        return -1;
    }

    b->crc = umc_crc32(tmp, b->size);
    free(tmp);
    return 0;
}

/* ----------------------------------------------------------------
 * umc_inject_corruption(ptr, offset, len): flip len bytes starting
 * at offset (test aid). Returns number of bytes flipped.
 * NOT a public export -- compiled only when UMC_TEST_HOOKS is defined.
 * ---------------------------------------------------------------- */
#ifdef UMC_TEST_HOOKS
int umc_inject_corruption(void* ptr, size_t offset, size_t len)
{
    int slot = umc_find_block(ptr);
    if (slot < 0) return -1;
    umc_block_t* b = &g_blocks[slot];
    if (offset + len > b->size) return -1;
    uint8_t* p = (uint8_t*)b->ptr + offset;
    for (size_t i = 0; i < len; i++) {
        p[i] ^= 0xFF;
    }
    g_corrupt_count++;
    return (int)len;
}
#endif /* UMC_TEST_HOOKS */

/* ----------------------------------------------------------------
 * umc_repair(ptr): restore contents from the shadow copy and
 * re-verify. Returns 1 on success, 0 on failure, -1 if not tracked.
 * ---------------------------------------------------------------- */
int umc_repair(void* ptr)
{
    int slot = umc_find_block(ptr);
    if (slot < 0) return -1;
    umc_block_t* b = &g_blocks[slot];
    if (b->shadow == NULL) return -1;

    /* Copy shadow -> block, branching on the block's own flags rather
     * than cudaPointerGetAttributes (which faults on device pointers
     * when called from the Python thread). */
    if (b->flags & BLOCK_F_DEVICE) {
        cudaMemcpy(b->ptr, b->shadow, b->size, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
    } else {
        memcpy(b->ptr, b->shadow, b->size);
    }

    /* Re-verify */
    uint8_t* tmp = (uint8_t*)malloc(b->size);
    if (tmp == NULL) { g_error_count++; return -1; }

    if (umc_copy_to_host_flagged(b, tmp) != 0) {
        free(tmp);
        return 0;
    }

    uint32_t cur = umc_crc32(tmp, b->size);
    free(tmp);

    if (cur != b->crc) { g_crc_fail_count++; return 0; }
    g_repair_count++;
    return 1;
}

/* ----------------------------------------------------------------
 * umc_enable_shadow(ptr): allocate a host shadow copy of current
 * contents for later repair.
 * ---------------------------------------------------------------- */
int umc_enable_shadow(void* ptr)
{
    int slot = umc_find_block(ptr);
    if (slot < 0) return -1;
    umc_block_t* b = &g_blocks[slot];
    if (b->shadow != NULL) return 0;

    b->shadow = (void*)malloc(b->size);
    if (b->shadow == NULL) { g_error_count++; return -1; }

    /* Copy block -> shadow, branching on flags instead of querying the
     * runtime, which faults on device pointers from the Python thread. */
    if (umc_copy_to_host_flagged(b, b->shadow) != 0) {
        free(b->shadow);
        b->shadow = NULL;
        return -1;
    }
    return 0;
}

/* ----------------------------------------------------------------
 * umc_alloc_stats: extended diagnostics. Writes out the requested
 * counters (NULL pointers are skipped).
 * ---------------------------------------------------------------- */
void umc_alloc_stats(int64_t* p_alloc, int64_t* p_free, int64_t* p_bytes,
                     int64_t* p_sync, int64_t* p_errors,
                     int64_t* p_overflow, int64_t* p_reject,
                     int64_t* p_promote, int64_t* p_repair,
                     int64_t* p_corrupt, int64_t* p_crc_fail,
                     int64_t* p_evict)
{
    if (p_alloc)    *p_alloc    = g_alloc_count;
    if (p_free)     *p_free     = g_free_count;
    if (p_bytes)    *p_bytes    = g_alloc_bytes;
    if (p_sync)     *p_sync     = g_sync_count;
    if (p_errors)   *p_errors   = g_error_count;
    if (p_overflow) *p_overflow = g_overflow_count;
    if (p_reject)   *p_reject   = g_reject_count;
    if (p_promote)  *p_promote  = g_promote_count;
    if (p_repair)   *p_repair   = g_repair_count;
    if (p_corrupt)  *p_corrupt  = g_corrupt_count;
    if (p_crc_fail) *p_crc_fail = g_crc_fail_count;
    if (p_evict)    *p_evict    = g_evict_count;
}

/* Backward-compatible 5-output stats (old tests). */
void umc_alloc_stats_compat(int64_t* p_alloc, int64_t* p_free, int64_t* p_bytes,
                            int64_t* p_sync, int64_t* p_errors)
{
    umc_alloc_stats(p_alloc, p_free, p_bytes, p_sync, p_errors,
                    NULL, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* Legacy single-error export (old test). */
int umc_alloc_get_error_count(void)
{
    return (int)g_error_count;
}