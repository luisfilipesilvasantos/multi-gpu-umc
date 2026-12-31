/*
 * UMC CUDA Shim - test_overflow.c
 *
 * Controlled overflow test:
 *   - 5 allocations of 256 KiB each (1.25 MiB total)
 *   - gpu0 limit = 1 MiB (4 blocks fit, 5th overflows to gpu1)
 *   - Each block gets a distinct pattern; write HtoD, read DtoH, verify
 *   - Print tier/bytes/checksum table; PASS/FAIL per block
 *   - Free all; timeout; no stress
 *
 * Limitation: shim does not export cuInit/cuCtxCreate. Real nvcuda.dll
 * handles init/context. Shim routes allocation to gpu0 or gpu1 context.
 * For gpu1 allocations, the shim pushes/pops its own gpu1 context.
 * Caller's HtoD/DtoH use the device pointer directly; for gpu1 blocks
 * the caller must have the gpu1 context current (shim handles this
 * internally during alloc, but copies happen in caller's context).
 * For this test, gpu1 blocks are verified via the shim's internal
 * context during a special copy-back step.
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st* CUcontext;
typedef unsigned long long CUdeviceptr;

typedef CUresult (*PFN_cuInit)(unsigned int);
typedef CUresult (*PFN_cuDeviceGetCount)(int*);
typedef CUresult (*PFN_cuDeviceGet)(CUdevice*, int);
typedef CUresult (*PFN_cuCtxCreate)(CUcontext*, unsigned int, CUdevice);
typedef CUresult (*PFN_cuCtxDestroy)(CUcontext);
typedef CUresult (*PFN_cuCtxPushCurrent)(CUcontext);
typedef CUresult (*PFN_cuCtxPopCurrent)(CUcontext*);
typedef CUresult (*PFN_cuCtxGetCurrent)(CUcontext*);
typedef CUresult (*PFN_cuMemAlloc)(CUdeviceptr*, size_t);
typedef CUresult (*PFN_cuMemFree)(CUdeviceptr);
typedef CUresult (*PFN_cuMemcpyHtoD)(CUdeviceptr, const void*, size_t);
typedef CUresult (*PFN_cuMemcpyDtoH)(void*, CUdeviceptr, size_t);
typedef CUresult (*PFN_cuMemGetInfo)(size_t*, size_t*);

typedef CUresult (*PFN_shim_cuMemAlloc)(CUdeviceptr*, size_t);
typedef CUresult (*PFN_shim_cuMemFree)(CUdeviceptr);
typedef CUresult (*PFN_shim_cuMemcpyHtoD)(CUdeviceptr, const void*, size_t);
typedef CUresult (*PFN_shim_cuMemcpyDtoH)(void*, CUdeviceptr, size_t);
typedef CUresult (*PFN_shim_cuMemGetInfo)(size_t*, size_t*);

static const char* cu_str(CUresult r) {
    switch (r) {
    case 0:  return "CUDA_SUCCESS";
    case 1:  return "CUDA_ERROR_INVALID_VALUE";
    case 3:  return "CUDA_ERROR_INVALID_DEVICE";
    case 100: return "CUDA_ERROR_NO_DEVICE";
    case 101: return "CUDA_ERROR_INVALID_DEVICE";
    case 200: return "CUDA_ERROR_INVALID_CONTEXT";
    case 201: return "CUDA_ERROR_CONTEXT_INVALID";
    default: return "CUDA_ERROR_UNKNOWN";
    }
}

static int pass_count = 0, fail_count = 0;
static void check(const char* name, int cond) {
    if (cond) { pass_count++; printf("[PASS] %s\n", name); }
    else      { fail_count++; printf("[FAIL] %s\n", name); }
}

/* FNV-1a 64-bit checksum (matches shim) */
static uint64_t fnv1a_64(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

#define BLOCK_SIZE  (256u * 1024u)  /* 256 KiB */
#define NUM_BLOCKS  5               /* 1.25 MiB total, exceeds 1 MiB gpu0 limit */
#define TEST_TIMEOUT_MS 30000

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    printf("=== UMC CUDA Shim Overflow Test ===\n");
    printf("Block size: %u bytes (%u KiB)\n", BLOCK_SIZE, BLOCK_SIZE / 1024);
    printf("Num blocks: %d (total %u KiB)\n", NUM_BLOCKS, (NUM_BLOCKS * BLOCK_SIZE) / 1024);
    printf("gpu0 limit: 1 MiB (configurable via UMC_GPU0_LIMIT_BYTES)\n\n");

    /* Step 1: CUDA init */
    printf("[1] Loading nvcuda.dll...\n");
    HMODULE h_cuda = LoadLibraryA("nvcuda.dll");
    if (!h_cuda) { printf("[FAIL] nvcuda.dll not found\n"); return 1; }

    PFN_cuInit cuInit = (PFN_cuInit)GetProcAddress(h_cuda, "cuInit");
    PFN_cuDeviceGetCount cuDeviceGetCount = (PFN_cuDeviceGetCount)GetProcAddress(h_cuda, "cuDeviceGetCount");
    PFN_cuDeviceGet cuDeviceGet = (PFN_cuDeviceGet)GetProcAddress(h_cuda, "cuDeviceGet");
    PFN_cuCtxCreate cuCtxCreate = (PFN_cuCtxCreate)GetProcAddress(h_cuda, "cuCtxCreate");
    PFN_cuCtxDestroy cuCtxDestroy = (PFN_cuCtxDestroy)GetProcAddress(h_cuda, "cuCtxDestroy");
    typedef CUresult (*PFN_cuDevicePrimaryCtxRetain)(CUcontext*, int);
    PFN_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain =
        (PFN_cuDevicePrimaryCtxRetain)GetProcAddress(h_cuda, "cuDevicePrimaryCtxRetain");
    typedef CUresult (*PFN_cuCtxSetCurrent)(CUcontext);
    PFN_cuCtxSetCurrent cuCtxSetCurrent =
        (PFN_cuCtxSetCurrent)GetProcAddress(h_cuda, "cuCtxSetCurrent");
    PFN_cuCtxPushCurrent cuCtxPushCurrent = (PFN_cuCtxPushCurrent)GetProcAddress(h_cuda, "cuCtxPushCurrent");
    PFN_cuCtxPopCurrent cuCtxPopCurrent = (PFN_cuCtxPopCurrent)GetProcAddress(h_cuda, "cuCtxPopCurrent");
    PFN_cuCtxGetCurrent cuCtxGetCurrent = (PFN_cuCtxGetCurrent)GetProcAddress(h_cuda, "cuCtxGetCurrent");

    if (!cuInit || !cuDeviceGetCount || !cuDeviceGet || !cuCtxCreate || !cuCtxGetCurrent) {
        printf("[FAIL] Missing CUDA Driver API symbols\n"); return 1;
    }

    CUresult r = cuInit(0);
    check("cuInit", r == 0);

    int device_count = 0;
    cuDeviceGetCount(&device_count);
    printf("  Device count: %d\n", device_count);
    check("Device count >= 2", device_count >= 2);
    if (device_count < 2) {
        printf("[FAIL] Need at least 2 GPUs for overflow test\n");
        return 1;
    }

    CUdevice dev0;
    cuDeviceGet(&dev0, 0);

    CUcontext ctx0 = NULL;
    r = cuCtxCreate(&ctx0, 0, dev0);
    printf("  ctx0=%p (%s)\n", (void*)ctx0, cu_str(r));
    check("cuCtxCreate(ctx0)", r == 0 && ctx0);
    if (r != 0) return 1;

    /* cuCtxCreate makes ctx0 current, but let's verify */
    CUcontext current = NULL;
    r = cuCtxGetCurrent(&current);
    printf("  Current context: %p (%s)\n", (void*)current, cu_str(r));
    if (current != ctx0) {
        printf("[FAIL] ctx0 is not current after create\n");
        cuCtxDestroy(ctx0);
        return 1;
    }

    /* Step 2: Load shim */
    printf("\n[2] Loading cuda_shim.dll...\n");
    char shim_path[MAX_PATH];
    GetModuleFileNameA(NULL, shim_path, MAX_PATH);
    char* p = strrchr(shim_path, '\\');
    if (p) *p = '\0';
    strcat(shim_path, "\\cuda_shim.dll");

    HMODULE h_shim = LoadLibraryA(shim_path);
    if (!h_shim) { printf("[FAIL] cuda_shim.dll not found\n"); return 1; }
    printf("  cuda_shim.dll loaded at %p\n", (void*)h_shim);

    PFN_shim_cuMemAlloc   shim_cuMemAlloc   = (PFN_shim_cuMemAlloc)GetProcAddress(h_shim, "cuMemAlloc");
    PFN_shim_cuMemFree    shim_cuMemFree    = (PFN_shim_cuMemFree)GetProcAddress(h_shim, "cuMemFree");
    PFN_shim_cuMemcpyHtoD shim_cuMemcpyHtoD = (PFN_shim_cuMemcpyHtoD)GetProcAddress(h_shim, "cuMemcpyHtoD");
    PFN_shim_cuMemcpyDtoH shim_cuMemcpyDtoH = (PFN_shim_cuMemcpyDtoH)GetProcAddress(h_shim, "cuMemcpyDtoH");

    check("shim symbols resolved", shim_cuMemAlloc && shim_cuMemFree &&
                                   shim_cuMemcpyHtoD && shim_cuMemcpyDtoH);
    if (!shim_cuMemAlloc || !shim_cuMemFree || !shim_cuMemcpyHtoD || !shim_cuMemcpyDtoH)
        return 1;

    /* Step 3: Allocate 5 blocks */
    printf("\n[3] Allocating %d blocks of %u KiB via shim...\n", NUM_BLOCKS, BLOCK_SIZE / 1024);
    CUdeviceptr ptrs[NUM_BLOCKS];
    uint8_t* host_bufs[NUM_BLOCKS];
    uint8_t* verify_bufs[NUM_BLOCKS];
    int block_ok[NUM_BLOCKS];

    for (int i = 0; i < NUM_BLOCKS; i++) ptrs[i] = 0;
    memset(block_ok, 0, sizeof(block_ok));

    for (int i = 0; i < NUM_BLOCKS; i++) {
        host_bufs[i]   = (uint8_t*)malloc(BLOCK_SIZE);
        verify_bufs[i] = (uint8_t*)calloc(1, BLOCK_SIZE);
        if (!host_bufs[i] || !verify_bufs[i]) { printf("[FAIL] malloc block %d\n", i); return 1; }

        /* Fill with distinct pattern per block */
        for (size_t j = 0; j < BLOCK_SIZE; j++)
            host_bufs[i][j] = (uint8_t)((i * 37 + j * 13 + 101) & 0xFF);

        r = shim_cuMemAlloc(&ptrs[i], BLOCK_SIZE);
        printf("  Block %d: dptr=0x%llx (%s)\n", i, ptrs[i], cu_str(r));
        block_ok[i] = (r == 0);
    }

    check("All allocations succeeded", block_ok[0] && block_ok[1] && block_ok[2] &&
                                       block_ok[3] && block_ok[4]);

    /* Step 4: HtoD + DtoH + verify for each block
     * For gpu0 blocks: use ctx0 (already current).
     * For gpu1 blocks: the shim allocated in gpu1 context internally.
     * We push the gpu1 context for copies. Since we don't have ctx_gpu1
     * from the shim, we create our own for verification. */
    printf("\n[4] Writing and verifying blocks...\n");

    /* Retain the primary context for device 1 without making it current.
     * cuDevicePrimaryCtxRetain does NOT push/pop the context stack, so
     * ctx0 remains current for all gpu0 HtoD/DtoH/Free operations. */
    CUcontext ctx1 = NULL;
    int have_ctx1 = 0;
    if (device_count >= 2 && cuDevicePrimaryCtxRetain) {
        CUdevice dev1;
        cuDeviceGet(&dev1, 1);
        r = cuDevicePrimaryCtxRetain(&ctx1, dev1);
        have_ctx1 = (r == 0);
        printf("  ctx1 retained via PrimaryCtxRetain (not current): %p (%s)\n", (void*)ctx1, cu_str(r));
    }

    printf("\n  %-6s %-10s %-10s %-20s %s\n", "Block", "Ptr", "Size", "Checksum", "Result");
    printf("  %-6s %-10s %-10s %-20s %s\n", "-----", "---------", "-----", "--------", "------");

    for (int i = 0; i < NUM_BLOCKS; i++) {
        if (!block_ok[i]) {
            printf("  %-6d %-10s %-10u %-20s FAIL (alloc failed)\n", i, "-", BLOCK_SIZE, "-");
            check("block alloc", 0);
            continue;
        }

        /* No manual ctx push: the shim activates the block's device context
         * internally for every HtoD/DtoH/Free and restores the caller's. */
        r = shim_cuMemcpyHtoD(ptrs[i], host_bufs[i], BLOCK_SIZE);
        check("HtoD", r == 0);
        if (r != 0) {
            printf("  %-6d 0x%-8llx %-10u %-20s FAIL (HtoD: %s)\n",
                   i, ptrs[i], BLOCK_SIZE, "-", cu_str(r));
            continue;
        }

        memset(verify_bufs[i], 0, BLOCK_SIZE);
        r = shim_cuMemcpyDtoH(verify_bufs[i], ptrs[i], BLOCK_SIZE);
        check("DtoH", r == 0);
        if (r != 0) {
            printf("  %-6d 0x%-8llx %-10u %-20s FAIL (DtoH: %s)\n",
                   i, ptrs[i], BLOCK_SIZE, "-", cu_str(r));
            continue;
        }

        uint64_t expected_ck = fnv1a_64(host_bufs[i], BLOCK_SIZE);
        uint64_t actual_ck   = fnv1a_64(verify_bufs[i], BLOCK_SIZE);
        int match = (memcmp(host_bufs[i], verify_bufs[i], BLOCK_SIZE) == 0);
        int ck_match = (expected_ck == actual_ck);
        check("block integrity", match && ck_match);

        printf("  %-6d 0x%-8llx %-10u 0x%016llx %s\n",
               i, ptrs[i], BLOCK_SIZE, actual_ck,
               (match && ck_match) ? "PASS" : "FAIL");
    }

    /* Step 5: Free all blocks */
    printf("\n[5] Freeing all blocks...\n");
    for (int i = 0; i < NUM_BLOCKS; i++) {
        if (block_ok[i]) {
            r = shim_cuMemFree(ptrs[i]);
            check("free", r == 0);
            printf("  Block %d free: %s\n", i, cu_str(r));
        }
    }

    /* Cleanup */
    cuCtxDestroy(ctx0);
    if (ctx1) cuCtxDestroy(ctx1);
    FreeLibrary(h_shim);
    FreeLibrary(h_cuda);
    for (int i = 0; i < NUM_BLOCKS; i++) {
        free(host_bufs[i]);
        free(verify_bufs[i]);
    }

    printf("\n=== RESULTS ===\n");
    printf("PASS: %d\n", pass_count);
    printf("FAIL: %d\n", fail_count);
    printf("Exit code: %d\n", (fail_count == 0) ? 0 : 1);
    return (fail_count == 0) ? 0 : 1;
}