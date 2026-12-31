/*
 * UMC CUDA Shim - test_shim.c
 *
 * Minimal controlled test:
 *   1. Load nvcuda.dll, init CUDA, create context
 *   2. Load cuda_shim.dll by local path, resolve 5 intercepted symbols
 *   3. Small alloc via shim, HtoD/DtoH copy, checksum verify, free
 *   4. Print numbers, PASS/FAIL
 *
 * Shim does NOT export cuInit/cuCtxCreate - real nvcuda.dll handles
 * init/context. Shim used only for the 5 allocation/copy calls.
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

static int pass_count = 0;
static int fail_count = 0;

static void check(const char* name, int cond) {
    if (cond) { pass_count++; printf("[PASS] %s\n", name); }
    else      { fail_count++; printf("[FAIL] %s\n", name); }
}

#define TEST_DATA_SIZE 256  /* 256 bytes - small, controlled */
#define TEST_TIMEOUT_MS 30000

int main(int argc, char** argv) {
    printf("=== UMC CUDA Shim Test ===\n");
    printf("Test data size: %d bytes\n", TEST_DATA_SIZE);
    printf("Timeout: %d ms\n\n", TEST_TIMEOUT_MS);

    /* ---- Step 1: Load nvcuda.dll and init CUDA ---- */
    printf("[1] Loading nvcuda.dll and initializing CUDA...\n");
    HMODULE h_cuda = LoadLibraryA("nvcuda.dll");
    if (!h_cuda) {
        printf("[FAIL] nvcuda.dll not found (CUDA not installed?)\n");
        return 1;
    }
    printf("  nvcuda.dll loaded at %p\n", (void*)h_cuda);

    PFN_cuInit cuInit = (PFN_cuInit)GetProcAddress(h_cuda, "cuInit");
    PFN_cuDeviceGetCount cuDeviceGetCount = (PFN_cuDeviceGetCount)GetProcAddress(h_cuda, "cuDeviceGetCount");
    PFN_cuDeviceGet cuDeviceGet = (PFN_cuDeviceGet)GetProcAddress(h_cuda, "cuDeviceGet");
    PFN_cuCtxCreate cuCtxCreate = (PFN_cuCtxCreate)GetProcAddress(h_cuda, "cuCtxCreate");
    PFN_cuCtxDestroy cuCtxDestroy = (PFN_cuCtxDestroy)GetProcAddress(h_cuda, "cuCtxDestroy");
    PFN_cuCtxPushCurrent cuCtxPushCurrent = (PFN_cuCtxPushCurrent)GetProcAddress(h_cuda, "cuCtxPushCurrent");
    PFN_cuCtxPopCurrent cuCtxPopCurrent = (PFN_cuCtxPopCurrent)GetProcAddress(h_cuda, "cuCtxPopCurrent");

    if (!cuInit || !cuDeviceGetCount || !cuDeviceGet || !cuCtxCreate) {
        printf("[FAIL] Missing CUDA Driver API symbols\n");
        return 1;
    }

    CUresult r = cuInit(0);
    printf("  cuInit: %d (%s)\n", r, cu_str(r));
    check("cuInit success", r == 0);

    int device_count = 0;
    r = cuDeviceGetCount(&device_count);
    printf("  cuDeviceGetCount: %d, count=%d (%s)\n", r, device_count, cu_str(r));
    check("cuDeviceGetCount success", r == 0 && device_count > 0);

    if (device_count == 0) { printf("[FAIL] No CUDA devices\n"); return 1; }

    CUdevice dev0;
    r = cuDeviceGet(&dev0, 0);
    printf("  cuDeviceGet(0): %d, dev=%d (%s)\n", r, dev0, cu_str(r));
    check("cuDeviceGet success", r == 0);

    CUcontext ctx = NULL;
    r = cuCtxCreate(&ctx, 0, dev0);
    printf("  cuCtxCreate: %d, ctx=%p (%s)\n", r, (void*)ctx, cu_str(r));
    check("cuCtxCreate success", r == 0 && ctx != NULL);

    if (r != 0 || !ctx) { printf("[FAIL] Cannot create CUDA context\n"); return 1; }

    /* cuCtxCreate makes the context current in this thread; do NOT push again */
    printf("  (skipping cuCtxPushCurrent - cuCtxCreate already made it current)\n");

    /* ---- Step 2: Load cuda_shim.dll ---- */
    printf("\n[2] Loading cuda_shim.dll (intercepted symbols)...\n");
    char shim_path[MAX_PATH];
    GetModuleFileNameA(NULL, shim_path, MAX_PATH);
    /* shim is co-located in same directory as test exe (build/) */
    char* p = strrchr(shim_path, '\\');
    if (p) *p = '\0';
    strcat(shim_path, "\\cuda_shim.dll");
    printf("  Expected path: %s\n", shim_path);

    HMODULE h_shim = LoadLibraryA(shim_path);
    if (!h_shim) {
        printf("[FAIL] cuda_shim.dll not found at %s\n", shim_path);
        cuCtxDestroy(ctx);
        return 1;
    }
    printf("  cuda_shim.dll loaded at %p\n", (void*)h_shim);

    PFN_shim_cuMemAlloc    shim_cuMemAlloc    = (PFN_shim_cuMemAlloc)GetProcAddress(h_shim, "cuMemAlloc");
    PFN_shim_cuMemFree     shim_cuMemFree     = (PFN_shim_cuMemFree)GetProcAddress(h_shim, "cuMemFree");
    PFN_shim_cuMemcpyHtoD  shim_cuMemcpyHtoD  = (PFN_shim_cuMemcpyHtoD)GetProcAddress(h_shim, "cuMemcpyHtoD");
    PFN_shim_cuMemcpyDtoH  shim_cuMemcpyDtoH  = (PFN_shim_cuMemcpyDtoH)GetProcAddress(h_shim, "cuMemcpyDtoH");
    PFN_shim_cuMemGetInfo  shim_cuMemGetInfo  = (PFN_shim_cuMemGetInfo)GetProcAddress(h_shim, "cuMemGetInfo");

    check("shim cuMemAlloc resolved", shim_cuMemAlloc != NULL);
    check("shim cuMemFree resolved",  shim_cuMemFree != NULL);
    check("shim cuMemcpyHtoD resolved", shim_cuMemcpyHtoD != NULL);
    check("shim cuMemcpyDtoH resolved", shim_cuMemcpyDtoH != NULL);
    check("shim cuMemGetInfo resolved", shim_cuMemGetInfo != NULL);

    if (!shim_cuMemAlloc || !shim_cuMemFree || !shim_cuMemcpyHtoD || !shim_cuMemcpyDtoH) {
        printf("[FAIL] Missing shim symbols\n");
        cuCtxDestroy(ctx);
        return 1;
    }

    /* ---- Step 3: Allocate, copy, verify, free ---- */
    printf("\n[3] Testing allocation and data transfer...\n");

    unsigned char* host_src = (unsigned char*)malloc(TEST_DATA_SIZE);
    unsigned char* host_dst = (unsigned char*)calloc(1, TEST_DATA_SIZE);
    if (!host_src || !host_dst) { printf("[FAIL] malloc failed\n"); return 1; }

    /* Fill with known pattern */
    for (int i = 0; i < TEST_DATA_SIZE; i++) host_src[i] = (unsigned char)(i * 7 + 13);
    printf("  Host buffer filled: %d bytes\n", TEST_DATA_SIZE);
    printf("  First 8 bytes: ");
    for (int i = 0; i < 8; i++) printf("%02x ", host_src[i]);
    printf("\n");

    CUdeviceptr dptr = 0;
    r = shim_cuMemAlloc(&dptr, TEST_DATA_SIZE);
    printf("  shim cuMemAlloc(%d): %d, dptr=0x%llx (%s)\n", TEST_DATA_SIZE, r, dptr, cu_str(r));
    check("shim cuMemAlloc success", r == 0 && dptr != 0);

    if (r != 0) { free(host_src); free(host_dst); cuCtxDestroy(ctx); return 1; }

    r = shim_cuMemcpyHtoD(dptr, host_src, TEST_DATA_SIZE);
    printf("  shim cuMemcpyHtoD: %d (%s)\n", r, cu_str(r));
    check("shim cuMemcpyHtoD success", r == 0);

    memset(host_dst, 0, TEST_DATA_SIZE);
    r = shim_cuMemcpyDtoH(host_dst, dptr, TEST_DATA_SIZE);
    printf("  shim cuMemcpyDtoH: %d (%s)\n", r, cu_str(r));
    check("shim cuMemcpyDtoH success", r == 0);

    int bytes_match = (memcmp(host_src, host_dst, TEST_DATA_SIZE) == 0);
    printf("  Byte comparison: %s\n", bytes_match ? "MATCH" : "MISMATCH");
    check("Data integrity (HtoD+DtoH roundtrip)", bytes_match);

    r = shim_cuMemFree(dptr);
    printf("  shim cuMemFree: %d (%s)\n", r, cu_str(r));
    check("shim cuMemFree success", r == 0);

    /* ---- Step 4: Cleanup ---- */
    printf("\n[4] Cleanup...\n");
    cuCtxDestroy(ctx);
    FreeLibrary(h_shim);
    FreeLibrary(h_cuda);
    free(host_src);
    free(host_dst);

    /* ---- Results ---- */
    printf("\n=== RESULTS ===\n");
    printf("PASS: %d\n", pass_count);
    printf("FAIL: %d\n", fail_count);
    printf("Exit code: %d\n", (fail_count == 0) ? 0 : 1);

    return (fail_count == 0) ? 0 : 1;
}