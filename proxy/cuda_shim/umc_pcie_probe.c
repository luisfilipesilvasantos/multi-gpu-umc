/* umc_pcie_probe.c - PCIe bandwidth probe (D2H/H2D per GPU)
 * gpu0=RTX5060Ti PCIe Gen3 x8 bus07, gpu1=RTX3060 Gen2 x4 bus06 (nvidia-smi inverted)
 */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st* CUcontext;
typedef struct CUstream_st* CUstream;
typedef struct CUevent_st* CUevent;
typedef unsigned long long CUdeviceptr;

#define CUDA_SUCCESS 0

typedef CUresult (*PFN_cuInit)(unsigned);
typedef CUresult (*PFN_cuDeviceGetCount)(int*);
typedef CUresult (*PFN_cuDeviceGetName)(char*, int, CUdevice);
typedef CUresult (*PFN_cuDeviceGetAttribute)(int*, int, CUdevice);
typedef CUresult (*PFN_cuCtxCreate)(CUcontext*, unsigned, CUdevice);
typedef CUresult (*PFN_cuCtxDestroy)(CUcontext);
typedef CUresult (*PFN_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*PFN_cuMemAlloc)(CUdeviceptr*, size_t);
typedef CUresult (*PFN_cuMemFree)(CUdeviceptr);
typedef CUresult (*PFN_cuMemAllocHost)(void**, size_t);
typedef CUresult (*PFN_cuMemFreeHost)(void*);
typedef CUresult (*PFN_cuStreamCreate)(CUstream*, unsigned);
typedef CUresult (*PFN_cuStreamDestroy)(CUstream);
typedef CUresult (*PFN_cuStreamSynchronize)(CUstream);
typedef CUresult (*PFN_cuEventCreate)(CUevent*, unsigned);
typedef CUresult (*PFN_cuEventDestroy)(CUevent);
typedef CUresult (*PFN_cuEventRecord)(CUevent, CUstream);
typedef CUresult (*PFN_cuEventSynchronize)(CUevent);
typedef CUresult (*PFN_cuEventElapsedTime)(float*, CUevent, CUevent);
typedef CUresult (*PFN_cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult (*PFN_cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream);
typedef CUresult (*PFN_cuDeviceCanAccessPeer)(int*, CUdevice, CUdevice);

#define N_SIZES 10
#define N_REPS  5

static const uint64_t sizes[N_SIZES] = {
    16ULL, 64ULL, 256ULL, 1024ULL, 4096ULL,
    16384ULL, 65536ULL, 262144ULL, 1048576ULL, 4194304ULL
};

static FARPROC gpa2(HMODULE h, const char* name) {
    FARPROC p = GetProcAddress(h, name);
    if (!p) {
        char v2[64];
        snprintf(v2, sizeof(v2), "%s_v2", name);
        p = GetProcAddress(h, v2);
    }
    return p;
}

static PFN_cuInit                 cuInit_fn;
static PFN_cuDeviceGetCount       cuDeviceGetCount_fn;
static PFN_cuDeviceGetName        cuDeviceGetName_fn;
static PFN_cuDeviceGetAttribute   cuDeviceGetAttribute_fn;
static PFN_cuCtxCreate            cuCtxCreate_fn;
static PFN_cuCtxDestroy           cuCtxDestroy_fn;
static PFN_cuCtxSetCurrent        cuCtxSetCurrent_fn;
static PFN_cuMemAlloc             cuMemAlloc_fn;
static PFN_cuMemFree              cuMemFree_fn;
static PFN_cuMemAllocHost         cuMemAllocHost_fn;
static PFN_cuMemFreeHost          cuMemFreeHost_fn;
static PFN_cuStreamCreate         cuStreamCreate_fn;
static PFN_cuStreamDestroy        cuStreamDestroy_fn;
static PFN_cuStreamSynchronize    cuStreamSynchronize_fn;
static PFN_cuEventCreate          cuEventCreate_fn;
static PFN_cuEventDestroy         cuEventDestroy_fn;
static PFN_cuEventRecord          cuEventRecord_fn;
static PFN_cuEventSynchronize     cuEventSynchronize_fn;
static PFN_cuEventElapsedTime     cuEventElapsedTime_fn;
static PFN_cuMemcpyHtoDAsync      cuMemcpyHtoDAsync_fn;
static PFN_cuMemcpyDtoHAsync      cuMemcpyDtoHAsync_fn;
static PFN_cuDeviceCanAccessPeer cuDeviceCanAccessPeer_fn;

static uint32_t simple_checksum(const uint8_t* data, size_t nbytes) {
    uint32_t sum = 0;
    for (size_t i = 0; i < nbytes; i++) sum = sum * 31u + data[i];
    return sum;
}

static float median_f(float* v, int n) {
    float tmp[16];
    for (int i = 0; i < n; i++) tmp[i] = v[i];
    for (int i = 0; i < n - 1; i++)
        for (int j = i + 1; j < n; j++)
            if (tmp[j] < tmp[i]) { float t = tmp[i]; tmp[i] = tmp[j]; tmp[j] = t; }
    return (n % 2) ? tmp[n / 2] : (tmp[n / 2 - 1] + tmp[n / 2]) * 0.5f;
}

int main(void) {
    HMODULE h = LoadLibraryA("C:\\Windows\\System32\\nvcuda.dll");
    if (!h) { fprintf(stderr, "FAIL: cannot load nvcuda.dll\n"); return 1; }

    cuInit_fn                  = (PFN_cuInit)                  gpa2(h, "cuInit");
    cuDeviceGetCount_fn        = (PFN_cuDeviceGetCount)        gpa2(h, "cuDeviceGetCount");
    cuDeviceGetName_fn         = (PFN_cuDeviceGetName)         gpa2(h, "cuDeviceGetName");
    cuDeviceGetAttribute_fn    = (PFN_cuDeviceGetAttribute)    gpa2(h, "cuDeviceGetAttribute");
    cuCtxCreate_fn             = (PFN_cuCtxCreate)             gpa2(h, "cuCtxCreate");
    cuCtxDestroy_fn            = (PFN_cuCtxDestroy)            gpa2(h, "cuCtxDestroy");
    cuCtxSetCurrent_fn         = (PFN_cuCtxSetCurrent)         gpa2(h, "cuCtxSetCurrent");
    cuMemAlloc_fn              = (PFN_cuMemAlloc)              gpa2(h, "cuMemAlloc");
    cuMemFree_fn               = (PFN_cuMemFree)               gpa2(h, "cuMemFree");
    cuMemAllocHost_fn          = (PFN_cuMemAllocHost)          gpa2(h, "cuMemAllocHost");
    cuMemFreeHost_fn           = (PFN_cuMemFreeHost)           gpa2(h, "cuMemFreeHost");
    cuStreamCreate_fn          = (PFN_cuStreamCreate)          gpa2(h, "cuStreamCreate");
    cuStreamDestroy_fn         = (PFN_cuStreamDestroy)         gpa2(h, "cuStreamDestroy");
    cuStreamSynchronize_fn     = (PFN_cuStreamSynchronize)     gpa2(h, "cuStreamSynchronize");
    cuEventCreate_fn           = (PFN_cuEventCreate)           gpa2(h, "cuEventCreate");
    cuEventDestroy_fn          = (PFN_cuEventDestroy)          gpa2(h, "cuEventDestroy");
    cuEventRecord_fn           = (PFN_cuEventRecord)           gpa2(h, "cuEventRecord");
    cuEventSynchronize_fn      = (PFN_cuEventSynchronize)      gpa2(h, "cuEventSynchronize");
    cuEventElapsedTime_fn      = (PFN_cuEventElapsedTime)      gpa2(h, "cuEventElapsedTime");
    cuMemcpyHtoDAsync_fn       = (PFN_cuMemcpyHtoDAsync)       gpa2(h, "cuMemcpyHtoDAsync");
    cuMemcpyDtoHAsync_fn       = (PFN_cuMemcpyDtoHAsync)       gpa2(h, "cuMemcpyDtoHAsync");
    cuDeviceCanAccessPeer_fn   = (PFN_cuDeviceCanAccessPeer)   gpa2(h, "cuDeviceCanAccessPeer");

    if (!cuInit_fn || !cuDeviceGetCount_fn || !cuMemAlloc_fn || !cuStreamCreate_fn ||
        !cuEventCreate_fn || !cuEventSynchronize_fn || !cuEventElapsedTime_fn) {
        fprintf(stderr, "FAIL: missing required CUDA symbols\n");
        return 1;
    }

    if (cuInit_fn(0) != CUDA_SUCCESS) { fprintf(stderr, "FAIL: cuInit\n"); return 1; }

    int ndev = 0;
    if (cuDeviceGetCount_fn(&ndev) != CUDA_SUCCESS) { fprintf(stderr, "FAIL: cuDeviceGetCount\n"); return 1; }

    printf("gpu,dir,bytes,median_us,GBs\n");

    for (int g = 0; g < ndev; g++) {
        char name[256] = {0};
        if (cuDeviceGetName_fn) cuDeviceGetName_fn(name, sizeof(name), g);

        int busid = 0;
        if (cuDeviceGetAttribute_fn) cuDeviceGetAttribute_fn(&busid, 47, g);

        fprintf(stderr, "GPU %d: %s bus=%d\n", g, name, busid);

        CUcontext ctx = NULL;
        if (cuCtxCreate_fn(&ctx, 0, g) != CUDA_SUCCESS) {
            fprintf(stderr, "FAIL: cuCtxCreate gpu%d\n", g);
            return 1;
        }
        if (cuCtxSetCurrent_fn) cuCtxSetCurrent_fn(ctx);

        CUstream stream = NULL;
        if (cuStreamCreate_fn(&stream, 0) != CUDA_SUCCESS) { fprintf(stderr, "FAIL: stream gpu%d\n", g); return 1; }

        CUevent ev_start = NULL, ev_stop = NULL;
        if (cuEventCreate_fn(&ev_start, 0) != CUDA_SUCCESS) { fprintf(stderr, "FAIL: ev_start gpu%d\n", g); return 1; }
        if (cuEventCreate_fn(&ev_stop, 0)  != CUDA_SUCCESS) { fprintf(stderr, "FAIL: ev_stop gpu%d\n", g); return 1; }

        for (int s = 0; s < N_SIZES; s++) {
            uint64_t nbytes = sizes[s];

            CUdeviceptr dptr = 0;
            if (cuMemAlloc_fn(&dptr, nbytes) != CUDA_SUCCESS) { fprintf(stderr, "FAIL: alloc d gpu%d sz=%llu\n", g, (unsigned long long)nbytes); return 1; }

            void* hbuf = NULL;
            if (cuMemAllocHost_fn(&hbuf, nbytes) != CUDA_SUCCESS) { fprintf(stderr, "FAIL: allocHost gpu%d sz=%llu\n", g, (unsigned long long)nbytes); return 1; }

            for (size_t i = 0; i < nbytes; i++)
                ((uint8_t*)hbuf)[i] = (uint8_t)(i & 0xFF);

            uint32_t src_ck = simple_checksum((const uint8_t*)hbuf, nbytes);

            /* warmup H2D */
            if (cuMemcpyHtoDAsync_fn(dptr, hbuf, nbytes, stream) != CUDA_SUCCESS) { fprintf(stderr, "FAIL: warmup H2D gpu%d\n", g); return 1; }
            cuStreamSynchronize_fn(stream);

            /* warmup D2H */
            if (cuMemcpyDtoHAsync_fn(hbuf, dptr, nbytes, stream) != CUDA_SUCCESS) { fprintf(stderr, "FAIL: warmup D2H gpu%d\n", g); return 1; }
            cuStreamSynchronize_fn(stream);

            /* H2D benchmark */
            float h2d_t[N_REPS];
            for (int r = 0; r < N_REPS; r++) {
                cuEventRecord_fn(ev_start, stream);
                if (cuMemcpyHtoDAsync_fn(dptr, hbuf, nbytes, stream) != CUDA_SUCCESS) { fprintf(stderr, "FAIL: H2D gpu%d rep%d\n", g, r); return 1; }
                cuEventRecord_fn(ev_stop, stream);
                cuEventSynchronize_fn(ev_stop);
                if (cuEventElapsedTime_fn(&h2d_t[r], ev_start, ev_stop) != CUDA_SUCCESS) { fprintf(stderr, "FAIL: elapsed H2D gpu%d\n", g); return 1; }
            }
            float h2d_med_ms = median_f(h2d_t, N_REPS);
            float h2d_med_us = h2d_med_ms * 1000.0f;

            /* checksum verify H2D: copy back and compare */
            if (cuMemcpyDtoHAsync_fn(hbuf, dptr, nbytes, stream) != CUDA_SUCCESS) { fprintf(stderr, "FAIL: verify D2H gpu%d\n", g); return 1; }
            cuStreamSynchronize_fn(stream);
            uint32_t dst_ck = simple_checksum((const uint8_t*)hbuf, nbytes);
            if (dst_ck != src_ck) {
                fprintf(stderr, "FAIL: checksum mismatch H2D gpu%d size=%llu src=%u dst=%u\n", g, (unsigned long long)nbytes, src_ck, dst_ck);
                return 1;
            }

            /* D2H benchmark */
            float d2h_t[N_REPS];
            for (int r = 0; r < N_REPS; r++) {
                cuEventRecord_fn(ev_start, stream);
                if (cuMemcpyDtoHAsync_fn(hbuf, dptr, nbytes, stream) != CUDA_SUCCESS) { fprintf(stderr, "FAIL: D2H gpu%d rep%d\n", g, r); return 1; }
                cuEventRecord_fn(ev_stop, stream);
                cuEventSynchronize_fn(ev_stop);
                if (cuEventElapsedTime_fn(&d2h_t[r], ev_start, ev_stop) != CUDA_SUCCESS) { fprintf(stderr, "FAIL: elapsed D2H gpu%d\n", g); return 1; }
            }
            float d2h_med_ms = median_f(d2h_t, N_REPS);
            float d2h_med_us = d2h_med_ms * 1000.0f;

            double h2d_gbs = (nbytes / (h2d_med_ms / 1000.0)) / 1e9;
            double d2h_gbs = (nbytes / (d2h_med_ms / 1000.0)) / 1e9;

            printf("%d,H2D,%llu,%.1f,%.2f\n", g, (unsigned long long)nbytes, h2d_med_us, h2d_gbs);
            printf("%d,D2H,%llu,%.1f,%.2f\n", g, (unsigned long long)nbytes, d2h_med_us, d2h_gbs);

            cuMemFree_fn(dptr);
            cuMemFreeHost_fn(hbuf);
        }

        cuEventDestroy_fn(ev_start);
        cuEventDestroy_fn(ev_stop);
        cuStreamDestroy_fn(stream);
        cuCtxDestroy_fn(ctx);
    }

    FreeLibrary(h);
    printf("DONE\n");
    return 0;
}