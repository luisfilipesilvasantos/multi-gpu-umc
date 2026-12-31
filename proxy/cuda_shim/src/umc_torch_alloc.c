/*
 * umc_torch_alloc.c
 * CUDAPluggableAllocator DLL: alloc/free exports for torch.cuda.memory.
 *
 * API: torch.cuda.memory.CUDAPluggableAllocator(dll_path, "alloc", "free")
 *      -> torch.cuda.memory.change_current_allocator(alloc)
 *
 * Signatures (must match PyTorch expectation):
 *   void* alloc(size_t size, int device, cudaStream_t stream)
 *   void  umc_free(void* ptr, size_t size, int device, cudaStream_t stream)
 *
 * Guide references (cuda-programming-guide.md):
 *   Page-Locked Host Memory  (line 283): cudaHostAlloc for pinning;
 *       page-locked copies overlap with kernel execution.
 *   Asynchronous Concurrent  (line 323): cudaMemcpyAsync on non-default stream.
 *   Streams                  (line 360): cudaStreamCreateWithFlags; ordering.
 *   Events                   (line 465): cudaEventRecord/Synchronize for
 *       accurate timing between copy and compute.
 *   Synchronous Calls        (line 496): cudaStreamSynchronize blocks host;
 *       used here before cudaFree to ensure stream is idle.
 *   Error Checking           (line 508): every cuda* call checked; cudaGetLastError
 *       after kernel launches.
 */

#include <cuda_runtime.h>
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* --- Counters (process-lifetime, for diagnostics) --- */
static volatile int64_t g_alloc_count   = 0;
static volatile int64_t g_free_count    = 0;
static volatile int64_t g_alloc_bytes   = 0;   /* total bytes allocated */
static volatile int64_t g_sync_count    = 0;
static volatile int64_t g_error_count   = 0;

#define MAX_TRACKED 8192
/* Ring buffer of (ptr, size, device) for optional leak detection */
typedef struct { void* ptr; size_t size; int device; } alloc_entry_t;
static alloc_entry_t g_track[MAX_TRACKED];
static int g_track_head = 0;

#define UMC_CHECK(call) do {                                        \
    cudaError_t err = (call);                                       \
    if (err != cudaSuccess) {                                       \
        g_error_count++;                                            \
        fprintf(stderr, "[UMC_ALLOC] ERROR at %s:%d: %s\n",        \
                __FILE__, __LINE__, cudaGetErrorString(err));       \
        return NULL;                                                \
    }                                                               \
} while(0)

/* ----------------------------------------------------------------
 * alloc: called by PyTorch for every CUDA allocation.
 * cudaSetDevice ensures the context is on the requested device,
 * then cudaMalloc on that device. stream is passed through so the
 * caller's stream ordering is preserved.
 * ---------------------------------------------------------------- */
__declspec(dllexport)
void* alloc(size_t size, int device, cudaStream_t stream)
{
    void* ptr = NULL;

    if (size == 0) return NULL;

    /* Error Checking (guide line 508): set device first so the
     * allocation lands on the right GPU. */
    cudaError_t err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        g_error_count++;
        fprintf(stderr, "[UMC_ALLOC] cudaSetDevice(%d) failed: %s\n",
                device, cudaGetErrorString(err));
        return NULL;
    }

    /* The actual allocation. stream is not passed to cudaMalloc (it
     * has no stream parameter), but the caller's stream ordering is
     * preserved because PyTorch issues the allocation on the given
     * stream context. */
    err = cudaMalloc(&ptr, size);
    if (err != cudaSuccess) {
        g_error_count++;
        fprintf(stderr, "[UMC_ALLOC] cudaMalloc(%zu) failed: %s\n",
                size, cudaGetErrorString(err));
        return NULL;
    }

    g_alloc_count++;
    g_alloc_bytes += (int64_t)size;

    /* Track for diagnostics */
    g_track[g_track_head % MAX_TRACKED].ptr    = ptr;
    g_track[g_track_head % MAX_TRACKED].size   = size;
    g_track[g_track_head % MAX_TRACKED].device = device;
    g_track_head++;

    return ptr;
}

/* ----------------------------------------------------------------
 * free: called by PyTorch when a tensor or cache block is released.
 * Synchronous Calls (guide line 496): cudaStreamSynchronize ensures
 * all work on the stream is complete before the memory is freed.
 * Skipping this can cause use-after-free on async operations.
 * ---------------------------------------------------------------- */
__declspec(dllexport)
void umc_free(void* ptr, size_t size, int device, cudaStream_t stream)
{
    if (!ptr) return;

    /* Synchronize the stream before freeing. This is the critical
     * ordering: any pending kernels that read/write this pointer
     * must finish first. Events (guide line 465) could be used for
     * finer-grained ordering, but stream sync is safest for now. */
    if (stream != NULL) {
        cudaError_t err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            g_error_count++;
            fprintf(stderr, "[UMC_ALLOC] cudaStreamSynchronize failed: %s\n",
                    cudaGetErrorString(err));
            /* Proceed with free anyway -- leaking is better than
             * crashing, but log the error. */
        } else {
            g_sync_count++;
        }
    }

    cudaError_t err = cudaFree(ptr);
    if (err != cudaSuccess) {
        g_error_count++;
        fprintf(stderr, "[UMC_ALLOC] cudaFree(%p) failed: %s\n",
                ptr, cudaGetErrorString(err));
        return;
    }

    g_free_count++;

    /* Remove from track ring */
    for (int i = 0; i < MAX_TRACKED; i++) {
        if (g_track[i].ptr == ptr) {
            g_track[i].ptr    = NULL;
            g_track[i].size   = 0;
            break;
        }
    }
}

/* ----------------------------------------------------------------
 * Diagnostics exports (not part of CUDAPluggableAllocator contract,
 * but useful for testing and debugging).
 * ---------------------------------------------------------------- */
__declspec(dllexport)
void umc_alloc_stats(int64_t* out_alloc_count, int64_t* out_free_count,
                     int64_t* out_alloc_bytes, int64_t* out_sync_count,
                     int64_t* out_error_count)
{
    if (out_alloc_count)  *out_alloc_count  = g_alloc_count;
    if (out_free_count)   *out_free_count   = g_free_count;
    if (out_alloc_bytes)  *out_alloc_bytes  = g_alloc_bytes;
    if (out_sync_count)   *out_sync_count   = g_sync_count;
    if (out_error_count)  *out_error_count  = g_error_count;
}

__declspec(dllexport)
int umc_alloc_get_error_count(void)
{
    return (int)g_error_count;
}

/* DLL entry point for diagnostics */
BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpvReserved)
{
    (void)hinstDLL;
    (void)lpvReserved;
    if (fdwReason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinstDLL);
    }
    return TRUE;
}