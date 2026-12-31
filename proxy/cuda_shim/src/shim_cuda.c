/*
 * UMC CUDA Shim - cuda_shim.c
 *
 * Intercepts CUDA Driver API allocation/copy calls and routes them
 * through a controlled tiering policy:
 *   - gpu0 (RTX 5060 Ti, cuda:0): primary, artificial limit (default 1 MiB)
 *   - gpu1 (RTX 3060, cuda:1): overflow storage
 *
 * Tier-aware copies use host staging when the block lives on a different
 * device than the caller's current context. Checksum verification is
 * mandatory: destination is verified before source would be freed.
 *
 * NOT a general transparency layer. Proves controlled overflow only.
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "umc_blockmap.h"
#include "umc_shim_path.h"

/* Inert global block map: zeroed until umc_bm_init is called, and nothing
 * in the exported CUDA surface touches it. Only umc_blockmap_selfcheck,
 * which is not called by default, would exercise it. */

/* CUDA types - ABI-stable across versions, avoids cuda.h dependency */
typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st* CUcontext;
typedef struct CUstream_st* CUstream;
typedef unsigned long long CUdeviceptr;

/* CUDA Driver API function pointer types.
 * _v2 variants use void* for device pointers (same ABI as CUdeviceptr on x64). */
typedef CUresult (*PFN_cuInit)(unsigned int);
typedef CUresult (*PFN_cuDeviceGetCount)(int*);
typedef CUresult (*PFN_cuCtxCreate)(CUcontext*, unsigned int, int);
typedef CUresult (*PFN_cuCtxDestroy)(CUcontext);
typedef CUresult (*PFN_cuDevicePrimaryCtxRetain)(CUcontext*, int);
typedef CUresult (*PFN_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*PFN_cuCtxGetCurrent)(CUcontext*);
typedef CUresult (*PFN_cuCtxPushCurrent)(CUcontext);
typedef CUresult (*PFN_cuCtxPopCurrent)(CUcontext*);
typedef CUresult (*PFN_cuDeviceGet)(CUdevice*, int);
typedef CUresult (*PFN_cuMemAlloc)(CUdeviceptr*, size_t);
typedef CUresult (*PFN_cuMemFree)(CUdeviceptr);
typedef CUresult (*PFN_cuMemcpyHtoD)(CUdeviceptr, const void*, size_t);
typedef CUresult (*PFN_cuMemcpyDtoH)(void*, CUdeviceptr, size_t);
typedef CUresult (*PFN_cuMemGetInfo)(size_t*, size_t*);
/* _v2 pointer-to-function types (same signature, different symbol names) */
typedef CUresult (*PFN_cuMemAlloc_v2)(void**, size_t);
typedef CUresult (*PFN_cuMemFree_v2)(void*);
typedef CUresult (*PFN_cuMemcpyHtoD_v2)(void*, const void*, size_t);
typedef CUresult (*PFN_cuMemcpyDtoH_v2)(void*, void*, size_t);

/* Stream/Event types for async migration */
typedef struct CUstream_st* CUstream;
typedef struct CUevent_st* CUevent;

typedef CUresult (*PFN_cuStreamCreateWithFlags)(CUstream*, unsigned int);
typedef CUresult (*PFN_cuStreamDestroy)(CUstream);
typedef CUresult (*PFN_cuStreamSynchronize)(CUstream);
typedef CUresult (*PFN_cuEventCreate)(CUevent*, unsigned int);
typedef CUresult (*PFN_cuEventRecord)(CUevent, CUstream);
typedef CUresult (*PFN_cuEventSynchronize)(CUevent);
typedef CUresult (*PFN_cuEventDestroy)(CUevent);
typedef CUresult (*PFN_cuMemcpyAsync)(void*, const void*, size_t, CUstream);
typedef CUresult (*PFN_cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream);
typedef CUresult (*PFN_cuMemAllocHost)(void**, size_t);
typedef CUresult (*PFN_cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult (*PFN_cuMemFreeHost)(void*);

/* ---- Global state ---- */
static HMODULE h_real_cuda = NULL;
static PFN_cuInit            real_cuInit            = NULL;
static PFN_cuDeviceGetCount  real_cuDeviceGetCount  = NULL;
static PFN_cuDeviceGet       real_cuDeviceGet       = NULL;
static PFN_cuCtxCreate       real_cuCtxCreate       = NULL;
static PFN_cuCtxDestroy      real_cuCtxDestroy      = NULL;
static PFN_cuDevicePrimaryCtxRetain real_cuDevicePrimaryCtxRetain = NULL;
static PFN_cuCtxSetCurrent  real_cuCtxSetCurrent   = NULL;
static PFN_cuCtxPushCurrent  real_cuCtxPushCurrent  = NULL;
static PFN_cuCtxPopCurrent   real_cuCtxPopCurrent   = NULL;
static PFN_cuCtxGetCurrent   real_cuCtxGetCurrent   = NULL;
static PFN_cuMemAlloc        real_cuMemAlloc        = NULL;
static PFN_cuMemFree         real_cuMemFree         = NULL;
static PFN_cuMemcpyHtoD      real_cuMemcpyHtoD      = NULL;
static PFN_cuMemcpyDtoH      real_cuMemcpyDtoH      = NULL;
static PFN_cuMemGetInfo      real_cuMemGetInfo      = NULL;
/* _v2 real pointers (prefer over v1 when both are available) */
static PFN_cuMemAlloc_v2     real_cuMemAlloc_v2     = NULL;
static PFN_cuMemFree_v2      real_cuMemFree_v2      = NULL;
static PFN_cuMemcpyHtoD_v2   real_cuMemcpyHtoD_v2   = NULL;
static PFN_cuMemcpyDtoH_v2   real_cuMemcpyDtoH_v2   = NULL;

static CUdevice dev_gpu0 = -1;
static CUdevice dev_gpu1 = -1;
static CUcontext ctx_gpu0 = NULL;
static CUcontext ctx_gpu1 = NULL;
static CUcontext caller_ctx = NULL; /* Adopted from caller's current context */
static CUcontext caller_ctx_saved = NULL; /* Saved caller ctx for SetCurrent fallback */
static int peer_access_ok = 0;

/* Stream/Event function pointers (loaded in load_real_cuda) */
static PFN_cuStreamCreateWithFlags real_cuStreamCreateWithFlags = NULL;
static PFN_cuStreamDestroy        real_cuStreamDestroy        = NULL;
static PFN_cuStreamSynchronize    real_cuStreamSynchronize    = NULL;
static PFN_cuEventCreate          real_cuEventCreate          = NULL;
static PFN_cuEventRecord          real_cuEventRecord          = NULL;
static PFN_cuEventSynchronize     real_cuEventSynchronize     = NULL;
static PFN_cuEventDestroy         real_cuEventDestroy         = NULL;
static PFN_cuMemcpyAsync          real_cuMemcpyAsync          = NULL;
static PFN_cuMemcpyDtoHAsync_v2   real_cuMemcpyDtoHAsync_v2   = NULL;
static PFN_cuMemAllocHost         real_cuMemAllocHost         = NULL;
static PFN_cuMemcpyHtoDAsync_v2  real_cuMemcpyHtoDAsync_v2  = NULL;
static PFN_cuMemFreeHost          real_cuMemFreeHost          = NULL;

/* Migration state */

/* CRC32C (Castagnoli), reflected poly 0x82F63B78, init 0xFFFFFFFF,
 * final xor ~crc. Table generated at first use.
 * Self-test vector: crc32c(0xFFFFFFFF, "123456789", 9) == 0xE3069283. */
static uint32_t crc32c_table[256];
static int crc32c_ready = 0;

static void umc_crc32c_init(void)
{
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++)
            c = (c & 1) ? (c >> 1) ^ 0x82F63B78 : c >> 1;
        crc32c_table[i] = c;
    }
    crc32c_ready = 1;
}

static uint32_t umc_crc32c(uint32_t crc, const uint8_t* data, size_t len)
{
    if (!crc32c_ready) umc_crc32c_init();
    for (size_t i = 0; i < len; i++)
        crc = crc32c_table[(crc ^ data[i]) & 0xff] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFF;
}

#define UMC_BLK_MAX 128

typedef struct {
    uint32_t crc;         /* crc32c do bloco na origem */
    uint32_t generation;  /* counter de migracoes deste bloco */
    uint8_t  dirty;
    uint8_t  state;       /* 0=pending, 1=src_copied, 2=dst_verified */
} umc_blk_info;

#define MAX_MIGRATION_SLOTS 64
typedef struct {
    CUstream  stream;
    CUevent   event;
    void*     src_dev;
    void*     dst_dev;
    CUstream  stream_src;
    CUstream  stream_dst;
    CUevent   ev_src;
    CUevent   ev_dst;
    void*     pinned_buf;
    size_t    pinned_size;
    size_t    bytes;
    size_t    block_data_size; /* bytes of valid payload per block; last block may be partial */
    int       mode;       /* 0=A, 1=B, 2=C */
    int       blocks_done;
    int       blocks_total;
    uint64_t  checksum_src;
    uint64_t  checksum_dst;
    CUcontext dst_ctx;
    CUcontext src_ctx;
    int dst_gpu;
    int src_gpu;
    umc_blk_info blocks[UMC_BLK_MAX];
    int       nblocks;
    int       active;
    int       completed;
    int       error;
} migration_slot;
static migration_slot migrate_slots[MAX_MIGRATION_SLOTS];
static int migrate_slot_count = 0;
static CRITICAL_SECTION migrate_lock;

/* Configurable gpu0 limit.
 * Default: 0 = no artificial cap (gpu0 uses caller's current context directly;
 * overflow to gpu1 only when gpu0_used would exceed the limit, which with
 * limit=0 means never unless explicitly set).
 * Override: UMC_VRAM_LIMIT_BYTES (preferred) or UMC_GPU0_LIMIT_BYTES (legacy).
 * Setting either to 0 explicitly disables overflow routing entirely. */
#define UMC_VRAM_LIMIT_DEFAULT ((size_t)0)
static size_t umc_gpu0_limit = UMC_VRAM_LIMIT_DEFAULT;

/* Allocation tracking table */
#define MAX_ALLOC_TRACKED 4096
typedef struct {
    CUdeviceptr ptr;
    size_t      size;
    int         device;    /* 0=gpu0, 1=gpu1 */
    uint64_t    checksum;  /* FNV-1a of contents on device */
    int         active;
} alloc_entry;

static alloc_entry alloc_table[MAX_ALLOC_TRACKED];
static int alloc_count = 0;
static CRITICAL_SECTION alloc_lock;
static size_t gpu0_used = 0;
static int g_shim_debug = 0;

/* Forward declarations */
static int  load_real_cuda(void);
static void ensure_cuda_init(void);
static uint64_t fnv1a_64(const void* data, size_t len);

/* ---- FNV-1a 64-bit checksum ---- */
static uint64_t fnv1a_64(const void* data, size_t len)
{
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* ---- Load real CUDA driver ---- */
static int load_real_cuda(void)
{
    const char* paths[] = { "nvcuda.dll", "C:\\Windows\\System32\\nvcuda.dll", NULL };
    for (int i = 0; paths[i]; i++) {
        h_real_cuda = LoadLibraryA(paths[i]);
        if (h_real_cuda) break;
    }
    if (!h_real_cuda) {
        fprintf(stderr, "[UMC_SHIM] WARNING: nvcuda.dll not found; shim inert\n");
        fflush(stderr);
        return 0;
    }
    real_cuInit            = (PFN_cuInit)            GetProcAddress(h_real_cuda, "cuInit");
    real_cuDeviceGetCount  = (PFN_cuDeviceGetCount)  GetProcAddress(h_real_cuda, "cuDeviceGetCount");
    real_cuDeviceGet       = (PFN_cuDeviceGet)       GetProcAddress(h_real_cuda, "cuDeviceGet");
    /* Prefer _v2 symbols; fall back to v1 if v2 not available */
    real_cuCtxCreate = (PFN_cuCtxCreate) GetProcAddress(h_real_cuda, "cuCtxCreate_v2");
    if (!real_cuCtxCreate)
        real_cuCtxCreate = (PFN_cuCtxCreate) GetProcAddress(h_real_cuda, "cuCtxCreate");
    real_cuCtxDestroy = (PFN_cuCtxDestroy) GetProcAddress(h_real_cuda, "cuCtxDestroy_v2");
    if (!real_cuCtxDestroy)
        real_cuCtxDestroy = (PFN_cuCtxDestroy) GetProcAddress(h_real_cuda, "cuCtxDestroy");
    real_cuDevicePrimaryCtxRetain = (PFN_cuDevicePrimaryCtxRetain) GetProcAddress(h_real_cuda, "cuDevicePrimaryCtxRetain_v2");
    if (!real_cuDevicePrimaryCtxRetain)
        real_cuDevicePrimaryCtxRetain = (PFN_cuDevicePrimaryCtxRetain) GetProcAddress(h_real_cuda, "cuDevicePrimaryCtxRetain");
    real_cuCtxSetCurrent = (PFN_cuCtxSetCurrent) GetProcAddress(h_real_cuda, "cuCtxSetCurrent_v2");
    if (!real_cuCtxSetCurrent)
        real_cuCtxSetCurrent = (PFN_cuCtxSetCurrent) GetProcAddress(h_real_cuda, "cuCtxSetCurrent");
    real_cuCtxPushCurrent = (PFN_cuCtxPushCurrent) GetProcAddress(h_real_cuda, "cuCtxPushCurrent_v2");
    if (!real_cuCtxPushCurrent)
        real_cuCtxPushCurrent = (PFN_cuCtxPushCurrent) GetProcAddress(h_real_cuda, "cuCtxPushCurrent");
    real_cuCtxPopCurrent = (PFN_cuCtxPopCurrent) GetProcAddress(h_real_cuda, "cuCtxPopCurrent_v2");
    if (!real_cuCtxPopCurrent)
        real_cuCtxPopCurrent = (PFN_cuCtxPopCurrent) GetProcAddress(h_real_cuda, "cuCtxPopCurrent");
    real_cuCtxGetCurrent = (PFN_cuCtxGetCurrent) GetProcAddress(h_real_cuda, "cuCtxGetCurrent_v2");
    if (!real_cuCtxGetCurrent)
        real_cuCtxGetCurrent = (PFN_cuCtxGetCurrent) GetProcAddress(h_real_cuda, "cuCtxGetCurrent");
    /* Prefer _v2 symbols; fall back to v1 if v2 not available */
    real_cuMemAlloc_v2   = (PFN_cuMemAlloc_v2)   GetProcAddress(h_real_cuda, "cuMemAlloc_v2");
    real_cuMemFree_v2    = (PFN_cuMemFree_v2)    GetProcAddress(h_real_cuda, "cuMemFree_v2");
    real_cuMemcpyHtoD_v2 = (PFN_cuMemcpyHtoD_v2)  GetProcAddress(h_real_cuda, "cuMemcpyHtoD_v2");
    real_cuMemcpyDtoH_v2 = (PFN_cuMemcpyDtoH_v2)  GetProcAddress(h_real_cuda, "cuMemcpyDtoH_v2");
    if (!real_cuMemAlloc_v2)
        real_cuMemAlloc   = (PFN_cuMemAlloc)       GetProcAddress(h_real_cuda, "cuMemAlloc");
    if (!real_cuMemFree_v2)
        real_cuMemFree    = (PFN_cuMemFree)         GetProcAddress(h_real_cuda, "cuMemFree");
    if (!real_cuMemcpyHtoD_v2)
        real_cuMemcpyHtoD = (PFN_cuMemcpyHtoD)      GetProcAddress(h_real_cuda, "cuMemcpyHtoD");
    if (!real_cuMemcpyDtoH_v2)
        real_cuMemcpyDtoH = (PFN_cuMemcpyDtoH)      GetProcAddress(h_real_cuda, "cuMemcpyDtoH");
    real_cuMemGetInfo      = (PFN_cuMemGetInfo)      GetProcAddress(h_real_cuda, "cuMemGetInfo");

    /* Stream/Event functions for async migration */
    real_cuStreamCreateWithFlags = (PFN_cuStreamCreateWithFlags) GetProcAddress(h_real_cuda, "cuStreamCreateWithFlags");
    if (!real_cuStreamCreateWithFlags)
        real_cuStreamCreateWithFlags = (PFN_cuStreamCreateWithFlags) GetProcAddress(h_real_cuda, "cuStreamCreate");
    real_cuStreamDestroy         = (PFN_cuStreamDestroy)         GetProcAddress(h_real_cuda, "cuStreamDestroy_v2");
    if (!real_cuStreamDestroy)
        real_cuStreamDestroy = (PFN_cuStreamDestroy) GetProcAddress(h_real_cuda, "cuStreamDestroy");
    real_cuStreamSynchronize     = (PFN_cuStreamSynchronize)     GetProcAddress(h_real_cuda, "cuStreamSynchronize_v2");
    if (!real_cuStreamSynchronize)
        real_cuStreamSynchronize = (PFN_cuStreamSynchronize) GetProcAddress(h_real_cuda, "cuStreamSynchronize");
    real_cuEventCreate           = (PFN_cuEventCreate)           GetProcAddress(h_real_cuda, "cuEventCreate");
    real_cuEventRecord           = (PFN_cuEventRecord)           GetProcAddress(h_real_cuda, "cuEventRecord_v2");
    if (!real_cuEventRecord)
        real_cuEventRecord = (PFN_cuEventRecord) GetProcAddress(h_real_cuda, "cuEventRecord");
    real_cuEventSynchronize      = (PFN_cuEventSynchronize)      GetProcAddress(h_real_cuda, "cuEventSynchronize_v2");
    if (!real_cuEventSynchronize)
        real_cuEventSynchronize = (PFN_cuEventSynchronize) GetProcAddress(h_real_cuda, "cuEventSynchronize");
    real_cuEventDestroy          = (PFN_cuEventDestroy)          GetProcAddress(h_real_cuda, "cuEventDestroy_v2");
    if (!real_cuEventDestroy)
        real_cuEventDestroy = (PFN_cuEventDestroy) GetProcAddress(h_real_cuda, "cuEventDestroy");
    real_cuMemcpyAsync           = (PFN_cuMemcpyAsync)           GetProcAddress(h_real_cuda, "cuMemcpyAsync_v2");
    if (!real_cuMemcpyAsync)
        real_cuMemcpyAsync = (PFN_cuMemcpyAsync) GetProcAddress(h_real_cuda, "cuMemcpyAsync");
    real_cuMemcpyDtoHAsync_v2    = (PFN_cuMemcpyDtoHAsync_v2)    GetProcAddress(h_real_cuda, "cuMemcpyDtoHAsync_v2");
    real_cuMemcpyHtoDAsync_v2    = (PFN_cuMemcpyHtoDAsync_v2)    GetProcAddress(h_real_cuda, "cuMemcpyHtoDAsync_v2");
    real_cuMemAllocHost           = (PFN_cuMemAllocHost)           GetProcAddress(h_real_cuda, "cuMemAllocHost_v2");
    if (!real_cuMemAllocHost)
        real_cuMemAllocHost = (PFN_cuMemAllocHost) GetProcAddress(h_real_cuda, "cuMemAllocHost");
    real_cuMemFreeHost            = (PFN_cuMemFreeHost)            GetProcAddress(h_real_cuda, "cuMemFreeHost_v2");
    if (!real_cuMemFreeHost)
        real_cuMemFreeHost = (PFN_cuMemFreeHost) GetProcAddress(h_real_cuda, "cuMemFreeHost");

    umc_shim_path_init();
    return 1;
}

/* Lazy CUDA init: called on first intercepted API use, NOT from DllMain.
 * DllMain runs under the loader lock; cuInit/cuCtxCreate must not be called there.
 *
 * Architecture: NO separate gpu0 context. We adopt the caller's current
 * context as gpu0. gpu1 context is created lazily on first overflow use. */
static void ensure_cuda_init(void)
{
    static int done = 0;
    static CRITICAL_SECTION init_lock;
    static int init_lock_ready = 0;

    if (!init_lock_ready) {
        InitializeCriticalSection(&init_lock);
        init_lock_ready = 1;
    }
    EnterCriticalSection(&init_lock);
    if (!done) {
        done = 1;
        /* Load real CUDA if not yet done (e.g. if migrate called before any intercepted API) */
        if (!h_real_cuda) {
            if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] h_real_cuda NULL, calling load_real_cuda\n");
            load_real_cuda();
        }
        if (real_cuInit && real_cuDeviceGetCount && real_cuDeviceGet) {
            int count = 0;
            CUresult r = real_cuInit(0);
            if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuInit: %d\n", r);
            if (r == 0 && real_cuDeviceGetCount(&count) == 0) {
                if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] device count: %d\n", count);
                if (count >= 2) {
                    r = real_cuDeviceGet(&dev_gpu0, 0);
                    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuDeviceGet(0): %d dev=%d\n", r, dev_gpu0);
                    r = real_cuDeviceGet(&dev_gpu1, 1);
                    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuDeviceGet(1): %d dev=%d\n", r, dev_gpu1);
                    /* Create ctx_gpu0 if caller has no current context;
                     * otherwise keep caller's context (do not touch it). */
                    if (real_cuCtxGetCurrent && real_cuCtxSetCurrent) {
                        CUcontext cur = NULL;
                        real_cuCtxGetCurrent(&cur);
                        if (cur == NULL && real_cuCtxCreate && dev_gpu0 != -1) {
                            CUresult cr = real_cuCtxCreate(&ctx_gpu0, 0, dev_gpu0);
                            if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] ensure_cuda_init: cuCtxCreate(gpu0): %d ctx=%p\n", cr, (void*)ctx_gpu0);
                        }
                    }
                    /* ctx_gpu1 NOT created here - created lazily on first use */
                } else {
                    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] %d GPU(s); overflow disabled\n", count);
                }
            } else {
                if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuInit or cuDeviceGetCount failed\n");
            }
        }
        const char* dbg = getenv("UMC_SHIM_DEBUG");
        if (dbg && dbg[0] == '1') g_shim_debug = 1;
        const char* env = getenv("UMC_VRAM_LIMIT_BYTES");
        if (!env) env = getenv("UMC_GPU0_LIMIT_BYTES");
        if (env) {
            size_t v = (size_t)strtoull(env, NULL, 10);
            if (v > 0 || !getenv("UMC_VRAM_LIMIT_BYTES")) umc_gpu0_limit = v;
        }
        if (g_shim_debug) { if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] gpu0_limit=%zu bytes (0=unlimited)\n", umc_gpu0_limit); if(g_shim_debug) fflush(stderr); }
    }
    LeaveCriticalSection(&init_lock);
}

/* Create ctx_gpu1 lazily via cuCtxCreate (not PrimaryCtxRetain — the primary
 * context is not allocatable on this driver). cuCtxCreate makes ctx_gpu1 current,
 * so we immediately restore the caller's context before returning. */
static CUresult ensure_ctx_gpu1(CUcontext caller_ctx)
{
    if (ctx_gpu1 != NULL) return 0; /* already created */
    if (dev_gpu1 == -1 || !real_cuCtxCreate) return (CUresult)-1;

    CUresult r = real_cuCtxCreate(&ctx_gpu1, 0, dev_gpu1);
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] lazy cuCtxCreate(dev_gpu1=%d): %d ctx=%p\n",
            dev_gpu1, r, (void*)ctx_gpu1);

    /* cuCtxCreate makes ctx_gpu1 current; restore caller's context immediately */
    if (r == 0 && caller_ctx != NULL && real_cuCtxSetCurrent) {
        real_cuCtxSetCurrent(caller_ctx);
        if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] restored caller ctx after create: %p\n", (void*)caller_ctx);
    }
    if(g_shim_debug) fflush(stderr);

    if (r != 0) ctx_gpu1 = NULL;
    return r;
}

/* ---- Helper: get device for a tracked pointer ---- */
static int get_device_for_ptr(CUdeviceptr ptr)
{
    for (int i = 0; i < alloc_count; i++) {
        if (alloc_table[i].active && alloc_table[i].ptr == ptr)
            return alloc_table[i].device;
    }
    return 0; /* default: gpu0 */
}

/* ---- Helper: get caller's current context (no validation) ---- */
static CUcontext get_caller_ctx(void)
{
    real_cuCtxGetCurrent(&caller_ctx);
    return caller_ctx;
}

/* ---- Helper: activate a device's context ----
 * For device 0: uses the caller's current context (assumes it's on device 0).
 * For device 1: creates ctx_gpu1 lazily if needed, pushes it, returns 1.
 * Returns 1 if a push happened (caller must pop), 0 otherwise.
 */
static int push_device_context(int device)
{
    if (device == 1) {
        CUcontext saved = NULL;
        real_cuCtxGetCurrent(&saved);

        CUresult r = ensure_ctx_gpu1(saved);
        if (r != 0 || !ctx_gpu1) {
            if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cannot create/use ctx_gpu1: %d\n", r);
            return 0;
        }

        /* ctx_gpu1 is now created (and caller's ctx already restored by ensure_ctx_gpu1).
         * Make ctx_gpu1 current for this operation; pop_device_context restores caller. */
        if (real_cuCtxSetCurrent) {
            r = real_cuCtxSetCurrent(ctx_gpu1);
            if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] push_device_context(1) SetCurrent: ctx_gpu1=%p, saved=%p, r=%d\n",
                    (void*)ctx_gpu1, (void*)saved, r);
            if(g_shim_debug) fflush(stderr);
            if (r != 0) return 0;
            caller_ctx_saved = saved;
            return 1;
        } else if (real_cuCtxPushCurrent) {
            r = real_cuCtxPushCurrent(ctx_gpu1);
            if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] push_device_context(1) PushCurrent: ctx_gpu1=%p, r=%d\n",
                    (void*)ctx_gpu1, r);
            if(g_shim_debug) fflush(stderr);
            if (r != 0) return 0;
            return 1;
        } else {
            if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] push_device_context(1): no SetCurrent or PushCurrent\n");
            return 0;
        }
    }
    /* Device 0: no push needed */
    CUcontext current = NULL;
    real_cuCtxGetCurrent(&current);
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] push_device_context(0): no push, current=%p\n",
            (void*)current);
    if(g_shim_debug) fflush(stderr);
    return 0;
}

static void pop_device_context(int pushed)
{
    if (!pushed) return;

    if (caller_ctx_saved != NULL && real_cuCtxSetCurrent) {
        /* Path: push_device_context used SetCurrent; restore saved caller ctx */
        CUresult r = real_cuCtxSetCurrent(caller_ctx_saved);
        if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] pop_device_context: SetCurrent restore to %p, r=%d\n",
                (void*)caller_ctx_saved, r);
        caller_ctx_saved = NULL;

        CUcontext current_after = NULL;
        real_cuCtxGetCurrent(&current_after);
        if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] pop_device_context: after restore, current=%p\n",
                (void*)current_after);
        if(g_shim_debug) fflush(stderr);
    } else if (real_cuCtxPopCurrent) {
        /* Path: push/pop was used (SetCurrent unavailable or not taken) */
        CUcontext popped = NULL;
        CUresult r = real_cuCtxPopCurrent(&popped);
        if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] pop_device_context: cuCtxPopCurrent r=%d, popped=%p\n",
                r, (void*)popped);

        CUcontext current_after = NULL;
        real_cuCtxGetCurrent(&current_after);
        if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] pop_device_context: after pop, current=%p\n",
                (void*)current_after);
        if(g_shim_debug) fflush(stderr);
    } else {
        if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] pop_device_context: nothing to restore\n");
    }
}

/* MSVC: calling convention matches test (both default cdecl on x64) */
#define SHIM_CALL

/* ---- cuMemAlloc: route gpu0 or gpu1 ----
 * gpu0: use caller's current context directly (no push/pop).
 * gpu1: push ctx_gpu1, allocate, pop to restore caller. */
static CUresult shim_cuMemAlloc_impl(void** dptr, size_t bytesize)
{
    ensure_cuda_init();
    if (!real_cuMemAlloc_v2 && !real_cuMemAlloc) return (CUresult)-1;

    /* Re-read env each alloc: app may change limit via SetEnvironmentVariableA
     * (Win32 env), which the shim's CRT getenv cache never sees. */
    char buf[32];
    DWORD n = GetEnvironmentVariableA("UMC_VRAM_LIMIT_BYTES", buf, sizeof buf);
    umc_gpu0_limit = (n > 0 && n < sizeof buf) ? strtoull(buf, 0, 10) : 0;

    int device = 0;

    EnterCriticalSection(&alloc_lock);
    if (umc_gpu0_limit == 0) {
        device = 0; /* no limit — all allocs stay on gpu0 */
    } else if (gpu0_used + bytesize <= umc_gpu0_limit) {
        device = 0;
    } else if (dev_gpu1 != -1) {
        device = 1;
    } else {
        device = 0;
        if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemAlloc: gpu0 full but no gpu1; staying gpu0\n");
    }
    LeaveCriticalSection(&alloc_lock);

    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemAlloc(%zu): routing to gpu%d (gpu0_used=%zu, limit=%zu)\n",
            bytesize, device, gpu0_used, umc_gpu0_limit);

    CUcontext caller_ctx_before = NULL;
    if (device != 0) real_cuCtxGetCurrent(&caller_ctx_before);
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemAlloc: caller_ctx_before=%p\n", (void*)caller_ctx_before);

    int pushed = (device == 1) ? push_device_context(device) : 0;
    CUresult result = (device == 1 && !pushed) ? (CUresult)-1
        : real_cuMemAlloc_v2
            ? real_cuMemAlloc_v2(dptr, bytesize)
            : real_cuMemAlloc((CUdeviceptr*)dptr, bytesize);
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemAlloc result: %d, dptr=0x%llu\n", result, (unsigned long long)(uintptr_t)*dptr);

    if (device == 1) pop_device_context(pushed);

    if (result == 0) {
        EnterCriticalSection(&alloc_lock);
        if (alloc_count < MAX_ALLOC_TRACKED) {
            alloc_table[alloc_count].ptr      = (CUdeviceptr)(uintptr_t)*dptr;
            alloc_table[alloc_count].size     = bytesize;
            alloc_table[alloc_count].device   = device;
            alloc_table[alloc_count].checksum = 0;
            alloc_table[alloc_count].active   = 1;
            alloc_count++;
        }
        if (device == 0) gpu0_used += bytesize;
        LeaveCriticalSection(&alloc_lock);
        if (g_shim_mode && result == 0 && dptr) shim_reg_add(*dptr, bytesize, device);
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemAlloc: %zu bytes -> gpu%d (gpu0_used=%zu, limit=%zu)\n",
                bytesize, device, device == 0 ? gpu0_used : gpu0_used, umc_gpu0_limit);
    }
    return result;
}

/* ---- cuMemAlloc_v2: exported _v2 entry point ---- */
__declspec(dllexport)
CUresult SHIM_CALL cuMemAlloc_v2(void** dptr, size_t bytesize)
{
    return shim_cuMemAlloc_impl(dptr, bytesize);
}

/* ---- cuMemAlloc: exported v1 entry point (same impl) ---- */
__declspec(dllexport)
CUresult SHIM_CALL cuMemAlloc(CUdeviceptr* dptr, size_t bytesize)
{
    return shim_cuMemAlloc_impl((void**)dptr, bytesize);
}

/* ---- cuMemFree: untrack ----
 * gpu0: free in caller's context (no push/pop).
 * gpu1: push ctx_gpu1, free, pop to restore caller. */
static CUresult shim_cuMemFree_impl(void* dptr)
{
    ensure_cuda_init();
    int device = 0;
    size_t freed_size = 0;

    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemFree: dptr=0x%llx\n", (unsigned long long)dptr);

    CUcontext caller_ctx_before = NULL;
    if (device != 0) real_cuCtxGetCurrent(&caller_ctx_before);
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemFree: caller_ctx_before=%p\n", (void*)caller_ctx_before);

    EnterCriticalSection(&alloc_lock);
    for (int i = 0; i < alloc_count; i++) {
        if (alloc_table[i].active && alloc_table[i].ptr == (CUdeviceptr)(uintptr_t)dptr) {
            if (alloc_table[i].device == 0)
                gpu0_used -= alloc_table[i].size;
            device = alloc_table[i].device;
            freed_size = alloc_table[i].size;
            alloc_table[i].active = 0;
            if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemFree: found 0x%llx (%zu bytes, gpu%d)\n",
                    (unsigned long long)dptr, freed_size, device);
            break;
        }
    }
    LeaveCriticalSection(&alloc_lock);

    if (device == 0 && freed_size == 0)
        if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemFree: ptr not in alloc_table, defaulting to gpu0\n");

    int pushed = (device == 1) ? push_device_context(device) : 0;
    CUresult result = (device == 1 && !pushed) ? (CUresult)-1
        : real_cuMemFree_v2
            ? real_cuMemFree_v2(dptr)
            : real_cuMemFree ? real_cuMemFree((CUdeviceptr)(uintptr_t)dptr) : (CUresult)-1;
    if (g_shim_mode && result == 0) shim_reg_free(dptr);
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemFree result: %d\n", result);
    if (device == 1) pop_device_context(pushed);

    CUcontext caller_ctx_after = NULL;
    if (device != 0) real_cuCtxGetCurrent(&caller_ctx_after);
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemFree: caller_ctx_after=%p (restored=%s)\n",
            (void*)caller_ctx_after, (caller_ctx_after == caller_ctx_before) ? "OK" : "MISMATCH");
    if(g_shim_debug) fflush(stderr);

    return result;
}

__declspec(dllexport)
CUresult WINAPI cuMemFree_v2(void* dptr)
{
    return shim_cuMemFree_impl(dptr);
}

__declspec(dllexport)
CUresult WINAPI cuMemFree(CUdeviceptr dptr)
{
    return shim_cuMemFree_impl((void*)(uintptr_t)dptr);
}

/* ---- cuMemcpyHtoD: tier-aware with checksum ----
 * gpu0: copy in caller's context (no push/pop).
 * gpu1: push ctx_gpu1, copy, pop to restore caller.
 * After copy, compute checksum of source and store in alloc_table.
 */
__declspec(dllexport)
CUresult WINAPI cuMemcpyHtoD(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount)
{
    ensure_cuda_init();
    if (!real_cuMemcpyHtoD && !real_cuMemcpyHtoD_v2) return (CUresult)-1;

    int device = get_device_for_ptr(dstDevice);
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemcpyHtoD: dst=0x%llx device=%d ByteCount=%zu\n",
            (unsigned long long)dstDevice, device, ByteCount);
    if(g_shim_debug) fflush(stderr);

    CUcontext caller_ctx_before = NULL;
    if (device != 0) real_cuCtxGetCurrent(&caller_ctx_before);
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemcpyHtoD: caller_ctx_before=%p\n", (void*)caller_ctx_before);

    int pushed = (device == 1) ? push_device_context(device) : 0;
    if (device == 1 && !pushed) return (CUresult)-1;
    int real_fn_ok = (real_cuMemcpyHtoD_v2 || real_cuMemcpyHtoD);
    CUresult result;
    if (device == 0 && real_fn_ok) {
        result = real_cuMemcpyHtoD_v2
            ? real_cuMemcpyHtoD_v2(dstDevice, srcHost, ByteCount)
            : (CUresult)real_cuMemcpyHtoD(dstDevice, srcHost, ByteCount);
    } else {
        result = g_shim_mode
            ? (CUresult)shim_hook_htod((void*)dstDevice, srcHost, ByteCount,
                (int(*)(void*,const void*,size_t))(real_cuMemcpyHtoD_v2 ? real_cuMemcpyHtoD_v2 : real_cuMemcpyHtoD))
            : (real_cuMemcpyHtoD_v2 ? real_cuMemcpyHtoD_v2 : real_cuMemcpyHtoD)(dstDevice, srcHost, ByteCount);
    }
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemcpyHtoD result: %d\n", result);
    if (device == 1) pop_device_context(pushed);

    CUcontext caller_ctx_after = NULL;
    if (device != 0) real_cuCtxGetCurrent(&caller_ctx_after);
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemcpyHtoD: caller_ctx_after=%p (restored=%s)\n",
            (void*)caller_ctx_after, (caller_ctx_after == caller_ctx_before) ? "OK" : "MISMATCH");
    if(g_shim_debug) fflush(stderr);

    if (result == 0 && device == 1) {
        /* Compute checksum of source and record it (gpu1 only) */
        uint64_t ck = fnv1a_64(srcHost, ByteCount);
        EnterCriticalSection(&alloc_lock);
        for (int i = 0; i < alloc_count; i++) {
            if (alloc_table[i].active && alloc_table[i].ptr == dstDevice) {
                alloc_table[i].checksum = ck;
                break;
            }
        }
        LeaveCriticalSection(&alloc_lock);
    }
    return result;
}

/* ---- cuMemcpyDtoH: tier-aware with checksum verification ----
 * gpu0: copy in caller's context (no push/pop).
 * gpu1: push ctx_gpu1, copy, pop to restore caller.
 * After copy, compare checksum of destination with recorded checksum.
 * On mismatch: report error, keep device data intact (do not free source).
 */
__declspec(dllexport)
CUresult WINAPI cuMemcpyDtoH(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount)
{
    ensure_cuda_init();
    if (!real_cuMemcpyDtoH && !real_cuMemcpyDtoH_v2) return (CUresult)-1;

    int device = get_device_for_ptr(srcDevice);

    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemcpyDtoH: src=0x%llx device=%d ByteCount=%zu\n",
            (unsigned long long)srcDevice, device, ByteCount);

    CUcontext caller_ctx_before = NULL;
    if (device != 0) real_cuCtxGetCurrent(&caller_ctx_before);
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemcpyDtoH: caller_ctx_before=%p\n", (void*)caller_ctx_before);

    uint64_t expected_ck = 0;
    int found = 0;

    if (device == 1) {
        EnterCriticalSection(&alloc_lock);
        for (int i = 0; i < alloc_count; i++) {
            if (alloc_table[i].active && alloc_table[i].ptr == srcDevice) {
                expected_ck = alloc_table[i].checksum;
                found = 1;
                break;
            }
        }
        LeaveCriticalSection(&alloc_lock);
    }

    int pushed = (device == 1) ? push_device_context(device) : 0;
    if (device == 1 && !pushed) return (CUresult)-1;
    int real_fn_ok = (real_cuMemcpyDtoH_v2 || real_cuMemcpyDtoH);
    CUresult result;
    if (device == 0 && real_fn_ok) {
        result = real_cuMemcpyDtoH_v2
            ? real_cuMemcpyDtoH_v2(dstHost, srcDevice, ByteCount)
            : (CUresult)real_cuMemcpyDtoH(dstHost, srcDevice, ByteCount);
    } else {
        result = g_shim_mode
            ? (CUresult)shim_hook_dtoh(dstHost, (void*)srcDevice, ByteCount,
                (int(*)(void*,void*,size_t))(real_cuMemcpyDtoH_v2 ? real_cuMemcpyDtoH_v2 : real_cuMemcpyDtoH))
            : (real_cuMemcpyDtoH_v2 ? real_cuMemcpyDtoH_v2 : real_cuMemcpyDtoH)(dstHost, srcDevice, ByteCount);
    }
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemcpyDtoH result: %d\n", result);
    if (device == 1) pop_device_context(pushed);

    CUcontext caller_ctx_after = NULL;
    if (device != 0) real_cuCtxGetCurrent(&caller_ctx_after);
    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemcpyDtoH: caller_ctx_after=%p (restored=%s)\n",
            (void*)caller_ctx_after, (caller_ctx_after == caller_ctx_before) ? "OK" : "MISMATCH");
    if(g_shim_debug) fflush(stderr);

    if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemcpyDtoH checksum: device=%d found=%d expected_ck=0x%llX\n",
            device, found, (unsigned long long)expected_ck);
    if (result == 0 && device == 1 && found && expected_ck != 0) {
        uint64_t actual_ck = fnv1a_64(dstHost, ByteCount);
        char inject_fail_buf[8];
        DWORD len = GetEnvironmentVariableA("UMC_INJECT_FAIL", inject_fail_buf, sizeof(inject_fail_buf));
        const char* inject_fail = (len > 0 && len < sizeof(inject_fail_buf)) ? inject_fail_buf : NULL;
        if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemcpyDtoH: actual_ck=0x%llX inject_fail=%s\n",
                (unsigned long long)actual_ck, inject_fail ? inject_fail : "NULL");
        if (inject_fail && inject_fail[0] == '1') {
            actual_ck ^= 1;
            if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemcpyDtoH: INJECT_FAIL xoring checksum\n");
        }
        if (actual_ck != expected_ck) {
            if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] cuMemcpyDtoH CHECKSUM MISMATCH: ptr=0x%llu expected=0x%llX actual=0x%llX\n",
                    (unsigned long long)srcDevice,
                    (unsigned long long)expected_ck,
                    (unsigned long long)actual_ck);
            return (CUresult)-3; /* custom error: checksum mismatch */
        }
    }
    return result;
}

/* ---- cuMemcpyHtoD_v2: v2 alias to common impl ---- */
__declspec(dllexport)
CUresult WINAPI cuMemcpyHtoD_v2(void* dstDevice, const void* srcHost, size_t ByteCount)
{
    return cuMemcpyHtoD((CUdeviceptr)(uintptr_t)dstDevice, srcHost, ByteCount);
}

/* ---- cuMemcpyDtoH_v2: v2 alias to common impl ---- */
__declspec(dllexport)
CUresult WINAPI cuMemcpyDtoH_v2(void* dstHost, void* srcDevice, size_t ByteCount)
{
    return cuMemcpyDtoH(dstHost, (CUdeviceptr)(uintptr_t)srcDevice, ByteCount);
}

/* ---- cuMemGetInfo: pass-through ---- */
__declspec(dllexport)
CUresult WINAPI cuMemGetInfo(size_t* free_, size_t* total)
{
    ensure_cuda_init();
    return real_cuMemGetInfo ? real_cuMemGetInfo(free_, total) : (CUresult)-1;
}

/* ---- UMC query: read allocation map (exported for test) ---- */
typedef struct {
    CUdeviceptr ptr;
    size_t      size;
    int         device;
    uint64_t    checksum;
    int         active;
} umc_alloc_info;

__declspec(dllexport)
int WINAPI umc_get_alloc_map(umc_alloc_info* buffer, int max_entries)
{
    if (!buffer || max_entries <= 0) return 0;
    EnterCriticalSection(&alloc_lock);
    int count = 0;
    for (int i = 0; i < alloc_count && count < max_entries; i++) {
        if (alloc_table[i].active) {
            buffer[count].ptr      = alloc_table[i].ptr;
            buffer[count].size     = alloc_table[i].size;
            buffer[count].device   = alloc_table[i].device;
            buffer[count].checksum = alloc_table[i].checksum;
            buffer[count].active   = 1;
            count++;
        }
    }
    LeaveCriticalSection(&alloc_lock);
    return count;
}

/* ---- Async Migration Functions ----
 *
 * umc_migrate_async: Initiates async migration from gpu1 to gpu0
 *   mode 0 = A: Serial 64KiB blocks, synchronous
 *   mode 1 = B: Prefetch pinned double-buffer with copy streams/events
 *   mode 2 = C: Grouped single copy
 *
 * umc_migrate_wait: Waits for migration to complete, returns 0 on success
 *   Verifies destination checksum before releasing source
 */

__declspec(dllexport)
int WINAPI umc_migrate_async(int src_gpu, int dst_gpu, size_t bytes, int mode)
{
    ensure_cuda_init();

    /* dst_ctx: caller's current context is the owner of dst_dev on gpu0 */
    CUcontext dst_ctx = NULL;
    if (real_cuCtxGetCurrent) {
        if (real_cuCtxGetCurrent(&dst_ctx) != 0 || dst_ctx == NULL)
            dst_ctx = caller_ctx;
    }
    if (!dst_ctx) dst_ctx = ctx_gpu0;

    /* src_ctx: ensure ctx for the source device exists */
    CUcontext src_ctx = NULL;
    if (src_gpu == 1) {
        if (ensure_ctx_gpu1(caller_ctx) != 0) {
            fprintf(stderr, "[UMC_MIGRATE] ERROR: cannot create ctx for src_gpu=1\n");
            return -1;
        }
        src_ctx = ctx_gpu1;
    } else {
        src_ctx = dst_ctx; /* gpu0→gpu0: no-op, use current */
    }

    if (!h_real_cuda || !real_cuStreamCreateWithFlags) {
        fprintf(stderr, "[UMC_MIGRATE] ERROR: CUDA driver not loaded\n");
        return -1;
    }
    if (!real_cuMemcpyDtoHAsync_v2 || !real_cuMemAllocHost) {
        fprintf(stderr, "[UMC_MIGRATE] ERROR: DtoHAsync or MemAllocHost not available\n");
        return -1;
    }
    if (!real_cuMemcpyHtoDAsync_v2) {
        fprintf(stderr, "[UMC_MIGRATE] ERROR: HtoDAsync_v2 not available\n");
        return -1;
    }
    if (mode < 0 || mode > 2) {
        fprintf(stderr, "[UMC_MIGRATE] ERROR: invalid mode %d\n", mode);
        return -1;
    }

    /* Resolve src/dst device pointers from alloc_table */
    EnterCriticalSection(&alloc_lock);
    CUdeviceptr src_ptr = 0, dst_ptr = 0;
    int src_slot = -1, dst_slot = -1;
    if (g_shim_debug) fprintf(stderr, "[UMC_MIGRATE] lookup: src_gpu=%d dst_gpu=%d alloc_count=%d\n", src_gpu, dst_gpu, alloc_count);
    for (int i = 0; i < alloc_count; i++) {
        if (g_shim_debug) fprintf(stderr, "[UMC_MIGRATE]   slot[%d]: ptr=0x%llx dev=%d active=%d size=%zu\n",
            i, (unsigned long long)(CUdeviceptr)(uintptr_t)alloc_table[i].ptr,
            alloc_table[i].device, alloc_table[i].active, alloc_table[i].size);
        if (!alloc_table[i].active) continue;
        if (alloc_table[i].device == src_gpu && src_ptr == 0) {
            src_ptr = (CUdeviceptr)(uintptr_t)alloc_table[i].ptr;
            src_slot = i;
        }
        if (alloc_table[i].device == dst_gpu && dst_ptr == 0) {
            dst_ptr = (CUdeviceptr)(uintptr_t)alloc_table[i].ptr;
            dst_slot = i;
        }
    }
    if (g_shim_debug) fprintf(stderr, "[UMC_MIGRATE]   -> src_slot=%d dst_slot=%d src_ptr=0x%llx dst_ptr=0x%llx\n",
        src_slot, dst_slot, (unsigned long long)src_ptr, (unsigned long long)dst_ptr);
    LeaveCriticalSection(&alloc_lock);

    if (!src_ptr || !dst_ptr) {
        fprintf(stderr, "[UMC_MIGRATE] ERROR: no ptr for src_gpu=%d dst_gpu=%d\n", src_gpu, dst_gpu);
        return -1;
    }

    /* Find free slot */
    EnterCriticalSection(&migrate_lock);
    int slot = -1;
    for (int i = 0; i < MAX_MIGRATION_SLOTS; i++) {
        if (!migrate_slots[i].active) { slot = i; break; }
    }
    if (slot < 0) {
        LeaveCriticalSection(&migrate_lock);
        fprintf(stderr, "[UMC_MIGRATE] ERROR: no free migration slots\n");
        return -1;
    }

    migration_slot* ms = &migrate_slots[slot];
    ms->active = 1; ms->completed = 0; ms->error = 0;
    ms->mode = mode; ms->bytes = bytes;
    ms->blocks_total = (int)((bytes + 65535) / 65536);
    ms->blocks_done = 0;
    ms->src_dev = (void*)(uintptr_t)src_ptr;
    ms->dst_dev = (void*)(uintptr_t)dst_ptr;
    ms->dst_gpu = dst_gpu;
    ms->src_gpu = src_gpu;
    ms->dst_ctx = (dst_gpu==0 ? caller_ctx : ctx_gpu1);
    ms->src_ctx = (src_gpu==0 ? caller_ctx : ctx_gpu1);
    ms->stream_src = NULL; ms->stream_dst = NULL;
    ms->ev_src = NULL; ms->ev_dst = NULL;
    ms->pinned_buf = NULL; ms->pinned_size = 0;

    /* Enumerate blocks before launch: crc32c on source, per-block metadata */
    {
        uint32_t gen = ms->blocks_total > 0 ? ms->blocks_total : 1;
        size_t off = 0;
        ms->nblocks = 0;
        while (off < bytes && ms->nblocks < UMC_BLK_MAX) {
            size_t chunk = (bytes - off) < 65536 ? (bytes - off) : 65536;
            ms->blocks[ms->nblocks].crc = 0;
            ms->blocks[ms->nblocks].generation = gen;
            ms->blocks[ms->nblocks].dirty = 1;
            ms->blocks[ms->nblocks].state = 0;
            ms->nblocks++;
            off += chunk;
        }
    }

    /* Allocate pinned host buffer */
    void* pin = NULL;
    size_t pin_sz = (mode == 1) ? bytes * 2 : bytes;
    if (real_cuMemAllocHost(&pin, pin_sz) != 0 || !pin) {
        LeaveCriticalSection(&migrate_lock);
        fprintf(stderr, "[UMC_MIGRATE] ERROR: cuMemAllocHost(%zu) failed\n", pin_sz);
        ms->active = 0;
        return -1;
    }
    ms->pinned_buf = pin; ms->pinned_size = pin_sz;

    /* Create streams: one in src_ctx, one in dst_ctx */
    CUstream s_src = NULL, s_dst = NULL;
    CUevent ev_src = NULL, ev_dst = NULL;

    real_cuCtxSetCurrent(src_ctx);
    real_cuStreamCreateWithFlags(&s_src, 0);
    if (real_cuEventCreate) real_cuEventCreate(&ev_src, 0);
    real_cuCtxSetCurrent(dst_ctx);
    real_cuStreamCreateWithFlags(&s_dst, 0);
    if (real_cuEventCreate) real_cuEventCreate(&ev_dst, 0);
    real_cuCtxSetCurrent(caller_ctx);

    ms->stream = s_dst; ms->event = ev_dst;
    ms->stream_src = s_src; ms->stream_dst = s_dst;
    ms->ev_src = ev_src; ms->ev_dst = ev_dst;

    LeaveCriticalSection(&migrate_lock);

    fprintf(stderr, "[UMC_MIGRATE] Started: mode=%d src_dev=%p dst_dev=%p bytes=%zu blocks=%d\n",
            mode, (void*)(uintptr_t)src_ptr, (void*)(uintptr_t)dst_ptr, bytes, ms->blocks_total);

    /* mode 0: serial 64KiB blocks via pinned buffer */
    if (mode == 0) {
        real_cuCtxSetCurrent(src_ctx);
        int bi = 0;
        for (int off = 0; off < (int)bytes; off += 65536) {
            size_t chunk = (bytes - off < 65536) ? (bytes - off) : 65536;
            real_cuMemcpyDtoHAsync_v2(ms->pinned_buf, (CUdeviceptr)(uintptr_t)(src_ptr + off), chunk, s_src);
            real_cuStreamSynchronize(s_src);
            ms->blocks[bi].crc = umc_crc32c(0xFFFFFFFF, (const uint8_t*)ms->pinned_buf, chunk);
            ms->blocks[bi].dirty = 1;
            ms->blocks[bi].generation++;
            ms->blocks[bi].state = 1;
            real_cuCtxSetCurrent(dst_ctx);
            real_cuMemcpyHtoDAsync_v2((CUdeviceptr)(uintptr_t)(dst_ptr + off), ms->pinned_buf, chunk, s_dst);
            real_cuStreamSynchronize(s_dst);
            bi++;
            ms->blocks_done++;
        }
        real_cuEventRecord(ev_dst, s_dst);
    } else if (mode == 1) {
        /* mode 1: double-buffer pipelined */
        char* p0 = (char*)ms->pinned_buf;
        char* p1 = p0 + bytes;
        real_cuCtxSetCurrent(src_ctx);
        real_cuCtxSetCurrent(dst_ctx);
        int inflight = 0;
        int bi = 0;
        for (int off = 0; off < (int)bytes; ) {
            size_t chunk = (bytes - off < 65536) ? (bytes - off) : 65536;
            int buf = inflight & 1;
            char* pbuf = buf ? p1 : p0;
            real_cuCtxSetCurrent(src_ctx);
            real_cuMemcpyDtoHAsync_v2(pbuf, (CUdeviceptr)(uintptr_t)(src_ptr + off), chunk, s_src);
            real_cuEventRecord(ev_src, s_src);
            real_cuEventSynchronize(ev_src);
            ms->blocks[bi].crc = umc_crc32c(0xFFFFFFFF, (const uint8_t*)pbuf, chunk);
            ms->blocks[bi].dirty = 1;
            ms->blocks[bi].generation++;
            ms->blocks[bi].state = 1;
            real_cuCtxSetCurrent(dst_ctx);
            real_cuMemcpyHtoDAsync_v2((CUdeviceptr)(uintptr_t)(dst_ptr + off), pbuf, chunk, s_dst);
            off += chunk; inflight++; bi++; ms->blocks_done++;
        }
        real_cuEventRecord(ev_dst, s_dst);
    } else {
        /* mode 2: single grouped copy via pinned buffer */
        real_cuCtxSetCurrent(src_ctx);
        real_cuMemcpyDtoHAsync_v2(ms->pinned_buf, src_ptr, bytes, s_src);
        real_cuStreamSynchronize(s_src);
        int bi2 = 0;
        for (int off = 0; off < (int)bytes; off += 65536) {
            size_t chunk = (bytes - off < 65536) ? (bytes - off) : 65536;
            ms->blocks[bi2].crc = umc_crc32c(0xFFFFFFFF, (const uint8_t*)ms->pinned_buf + off, chunk);
            ms->blocks[bi2].dirty = 1;
            ms->blocks[bi2].generation++;
            ms->blocks[bi2].state = 1;
            bi2++;
        }
        real_cuCtxSetCurrent(dst_ctx);
        real_cuMemcpyHtoDAsync_v2((CUdeviceptr)(uintptr_t)dst_ptr, ms->pinned_buf, bytes, s_dst);
        real_cuEventRecord(ev_dst, s_dst);
        ms->blocks_done = ms->blocks_total;
    }

    return slot;
}

__declspec(dllexport)
int WINAPI umc_migrate_wait(int slot)
{
    ensure_cuda_init();

    if (slot < 0 || slot >= MAX_MIGRATION_SLOTS) {
        fprintf(stderr, "[UMC_MIGRATE] ERROR: invalid slot %d\n", slot);
        return -1;
    }

    EnterCriticalSection(&migrate_lock);
    migration_slot* ms = &migrate_slots[slot];

    if (!ms->active) {
        LeaveCriticalSection(&migrate_lock);
        fprintf(stderr, "[UMC_MIGRATE] ERROR: slot %d not active\n", slot);
        return -1;
    }

    if (ms->stream && real_cuStreamSynchronize) {
        if (real_cuStreamSynchronize(ms->stream) != 0) {
            ms->error = 1; LeaveCriticalSection(&migrate_lock);
            fprintf(stderr, "[UMC_MIGRATE] ERROR: stream sync failed\n"); return -1;
        }
    }
    if (ms->event && real_cuEventSynchronize) {
        if (real_cuEventSynchronize(ms->event) != 0) {
            ms->error = 1; LeaveCriticalSection(&migrate_lock);
            fprintf(stderr, "[UMC_MIGRATE] ERROR: event sync failed\n"); return -1;
        }
    }

    /* Readback dst via fresh malloc and compare per-block CRC against pinned_buf.
    * CRC was computed on pinned host after DtoH sync (modes 0/1) or after the
    * single sync (mode 2). Never compute CRC on device pointers. */
    uint64_t ck = 0;
    int verify_ok = 0;
    if ((real_cuMemcpyDtoH_v2 || real_cuMemcpyDtoH) && ms->dst_dev && ms->bytes > 0 && ms->pinned_buf) {
        /* Switch to the context that owns dst_dev (captured in umc_migrate_async).
         * ctx_gpu0 may be NULL or not the owner; dst_ctx is the real owner. */
        if (ms->dst_ctx) real_cuCtxSetCurrent(ms->dst_ctx);
        void* verify = malloc(ms->bytes);
        if (!verify) {
            fprintf(stderr, "[UMC_MIGRATE] ERROR: verify malloc failed (%zu bytes)\n", ms->bytes);
        } else {
            CUresult vr = ((CUresult(*)(void*,CUdeviceptr,size_t))real_cuMemcpyDtoH_v2)(verify, (CUdeviceptr)(uintptr_t)ms->dst_dev, ms->bytes);
            if (vr != 0) {
                fprintf(stderr, "[UMC_MIGRATE] ERROR: verify DtoH rc=%d\n", (int)vr);
            } else {
                char corrupt_buf[8];
                DWORD clen = GetEnvironmentVariableA("UMC_INJECT_CORRUPT", corrupt_buf, sizeof(corrupt_buf));
                if (clen > 0 && clen < sizeof(corrupt_buf) && corrupt_buf[0] == '1') {
                    ((uint8_t*)verify)[0] ^= 0xFF;
                    fprintf(stderr, "[UMC_MIGRATE] INJECT_CORRUPT: flipped verify[0]^0xFF\n");
                }
                int blocks_ok = 1;
                for (int bi = 0; bi < ms->nblocks; bi++) {
                    size_t off = (size_t)bi * 65536;
                    size_t chunk = (ms->bytes - off < 65536) ? (ms->bytes - off) : 65536;
                    uint32_t crc_dst = umc_crc32c(0xFFFFFFFF, (const uint8_t*)verify + off, chunk);
                    if (crc_dst != ms->blocks[bi].crc) {
                        fprintf(stderr, "[UMC_MIGRATE] ERROR: block %d CRC mismatch dst=0x%08X expected=0x%08X\n",
                                bi, crc_dst, ms->blocks[bi].crc);
                        blocks_ok = 0;
                        break;
                    }
                }
                if (blocks_ok) {
                    for (int bi = 0; bi < ms->nblocks; bi++) {
                        ms->blocks[bi].state = 2;
                        ms->blocks[bi].dirty = 0;
                    }
                    verify_ok = 1;
                    ck = fnv1a_64(verify, ms->bytes);
                }
            }
            free(verify);
        }
    }

    /* Update alloc_table: mark dst as gpu0 with checksum, free src from gpu1
       only when verification succeeded; otherwise keep src alive for retry. */
    if (!verify_ok) ms->error = 1;
    EnterCriticalSection(&alloc_lock);
    for (int i = 0; i < alloc_count; i++) {
        if (!alloc_table[i].active) continue;
        if ((CUdeviceptr)(uintptr_t)alloc_table[i].ptr == (CUdeviceptr)(uintptr_t)ms->dst_dev) {
            alloc_table[i].device   = ms->dst_gpu;
            alloc_table[i].checksum = ck;
        }
        if (verify_ok && (CUdeviceptr)(uintptr_t)alloc_table[i].ptr == (CUdeviceptr)(uintptr_t)ms->src_dev) {
            alloc_table[i].active = 0;     /* release src slot only after verify */
        }
    }
    LeaveCriticalSection(&alloc_lock);

    /* Cleanup streams, events, pinned buffer */
    if (ms->stream_src && real_cuStreamDestroy) real_cuStreamDestroy(ms->stream_src);
    if (ms->stream_dst && real_cuStreamDestroy) real_cuStreamDestroy(ms->stream_dst);
    if (ms->ev_src  && real_cuEventDestroy)  real_cuEventDestroy(ms->ev_src);
    if (ms->ev_dst  && real_cuEventDestroy)  real_cuEventDestroy(ms->ev_dst);
    if (ms->pinned_buf && real_cuMemFreeHost) real_cuMemFreeHost(ms->pinned_buf);

    ms->stream = NULL; ms->event = NULL;
    ms->stream_src = NULL; ms->stream_dst = NULL;
    ms->ev_src = NULL; ms->ev_dst = NULL;
    ms->pinned_buf = NULL;
    ms->completed = 1; ms->active = 0;
    int err = ms->error;
    LeaveCriticalSection(&migrate_lock);

    if (g_shim_debug) fprintf(stderr, "[UMC_MIGRATE] completed: slot=%d mode=%d ck=0x%llX\n", slot, ms->mode, ck);
    fprintf(stderr, "[UMC_MIGRATE] Migration completed: slot=%d, mode=%d\n", slot, ms->mode);

    /* Restore dst_ctx so the caller continues in the right context */
    if (ms->dst_ctx && real_cuCtxSetCurrent) {
        real_cuCtxSetCurrent(ms->dst_ctx);
    }

    return err ? -1 : 0;
}

/* ---- DllMain ----
 * Only LoadLibraryA + GetProcAddress here. Do NOT call cuInit/cuCtxCreate:
 * DllMain runs under the loader lock and CUDA driver calls deadlock on it.
 * ensure_cuda_init() runs lazily on first intercepted API call instead. */
BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved)
{
    (void)hinst; (void)reserved;
    switch (reason) {
    case DLL_PROCESS_ATTACH:
        InitializeCriticalSection(&alloc_lock);
        InitializeCriticalSection(&migrate_lock);
        load_real_cuda();
        if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] DLL loaded (PID %lu) - CUDA init deferred\n", GetCurrentProcessId());
        if(g_shim_debug) fflush(stderr);
        DisableThreadLibraryCalls(hinst);
        break;
    case DLL_PROCESS_DETACH:
        if (ctx_gpu1 && real_cuCtxDestroy) {
            real_cuCtxDestroy(ctx_gpu1);
            ctx_gpu1 = NULL;
        }
        DeleteCriticalSection(&alloc_lock);
        DeleteCriticalSection(&migrate_lock);
        if(g_shim_debug) fprintf(stderr, "[UMC_SHIM] DLL unloading\n");
        if(g_shim_debug) fflush(stderr);
        break;
    }
    return TRUE;
}
/* Referenced but never called by default: exercises umc_blockmap.h so the
 * header's code is compiled into the DLL without changing exported behavior. */
static umc_bm_status (*const umc_blockmap_ref)(void) = umc_blockmap_selfcheck;
