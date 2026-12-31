/*
 * UMC umc_prefetch_test.c
 *
 * 404 concept: 64 logical blocks, block=16384 words32 = 64KiB,
 * mapa tier/heat/next_use; migracao gpu1(3060)->pinned double buffer->gpu0(5060Ti),
 * copy streams separadas, evento fino por bloco, prefetch bloco i+1 enquanto
 * computo simulado bloco i (checksum CPU do bloco actual ~ trabalho fixo),
 * espera fina so evento do bloco necessario, verify exacto destino antes
 * libertar origem (exactness gate, mismatch=FAIL exit nonzero).
 *
 * Modos:
 *   A: sem prefetch (copia+espera+computo serial)
 *   B: prefetch double-buffer
 *   C: agrupado (1 copia fisica 4MiB D2H + 1 H2D, mapa logico mantido)
 *
 * CSV: modo,bytes,total_ms,wait_ms,compute_ms,checksum_ok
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
typedef struct CUstream_st* CUstream;
typedef struct CUevent_st* CUevent;
typedef unsigned long long CUdeviceptr;

typedef CUresult (*PFN_cuInit)(unsigned);
typedef CUresult (*PFN_cuDeviceGetCount)(int*);
typedef CUresult (*PFN_cuDeviceGet)(CUdevice*,int);
typedef CUresult (*PFN_cuDeviceGetName)(char*,int,CUdevice);
typedef CUresult (*PFN_cuCtxCreate)(CUcontext*,unsigned,CUdevice);
typedef CUresult (*PFN_cuCtxDestroy)(CUcontext);
typedef CUresult (*PFN_cuCtxPushCurrent)(CUcontext);
typedef CUresult (*PFN_cuCtxPopCurrent)(CUcontext*);
typedef CUresult (*PFN_cuCtxSynchronize)(void);
typedef CUresult (*PFN_cuMemAlloc)(CUdeviceptr*,size_t);
typedef CUresult (*PFN_cuMemFree)(CUdeviceptr);
typedef CUresult (*PFN_cuMemAllocHost)(void**,size_t);
typedef CUresult (*PFN_cuMemFreeHost)(void*);
typedef CUresult (*PFN_cuStreamCreate)(CUstream*,unsigned);
typedef CUresult (*PFN_cuStreamDestroy)(CUstream);
typedef CUresult (*PFN_cuStreamSynchronize)(CUstream);
typedef CUresult (*PFN_cuEventCreate)(CUevent*,unsigned);
typedef CUresult (*PFN_cuEventRecord)(CUevent,CUstream);
typedef CUresult (*PFN_cuEventSynchronize)(CUevent);
typedef CUresult (*PFN_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*PFN_cuEventDestroy)(CUevent);
typedef CUresult (*PFN_cuMemcpyHtoDAsync)(CUdeviceptr,const void*,size_t,CUstream);
typedef CUresult (*PFN_cuMemcpyDtoHAsync)(void*,CUdeviceptr,size_t,CUstream);
typedef CUresult (*PFN_cuStreamWaitEvent)(CUstream,CUevent,unsigned);

static PFN_cuInit               cuInit_fn;
static PFN_cuDeviceGetCount     cuDeviceGetCount_fn;
static PFN_cuDeviceGet          cuDeviceGet_fn;
static PFN_cuDeviceGetName      cuDeviceGetName_fn;
static PFN_cuCtxCreate          cuCtxCreate_fn;
static PFN_cuCtxDestroy         cuCtxDestroy_fn;
static PFN_cuCtxPushCurrent     cuCtxPushCurrent_fn;
static PFN_cuCtxPopCurrent      cuCtxPopCurrent_fn;
static PFN_cuCtxSynchronize     cuCtxSynchronize_fn;
static PFN_cuMemAlloc           cuMemAlloc_fn;
static PFN_cuMemFree            cuMemFree_fn;
static PFN_cuMemAllocHost       cuMemAllocHost_fn;
static PFN_cuMemFreeHost        cuMemFreeHost_fn;
static PFN_cuStreamCreate       cuStreamCreate_fn;
static PFN_cuStreamDestroy      cuStreamDestroy_fn;
static PFN_cuStreamSynchronize  cuStreamSynchronize_fn;
static PFN_cuEventCreate        cuEventCreate_fn;
static PFN_cuEventDestroy       cuEventDestroy_fn;
static PFN_cuEventRecord        cuEventRecord_fn;
static PFN_cuEventSynchronize   cuEventSynchronize_fn;
static PFN_cuCtxSetCurrent      cuCtxSetCurrent_fn;
static PFN_cuMemcpyHtoDAsync    cuMemcpyHtoDAsync_fn;
static PFN_cuMemcpyDtoHAsync    cuMemcpyDtoHAsync_fn;
static PFN_cuStreamWaitEvent    cuStreamWaitEvent_fn;

#define CUDA_SUCCESS 0

#define WORD_SIZE    4u
#define BLOCK_WORDS  16384u
#define NUM_BLOCKS   64u
#define BLOCK_BYTES  (BLOCK_WORDS * WORD_SIZE)
#define TOTAL_BYTES  (NUM_BLOCKS * BLOCK_BYTES)

static uint64_t fnv1a64(const void* d, size_t len) {
    const uint8_t* p = (const uint8_t*)d;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

/* Fill block with deterministic pattern based on block index. */
static void fill_block(uint32_t* buf, unsigned block_idx) {
    uint32_t base = (block_idx + 1) * 0xDEADBEEF;
    for (unsigned i = 0; i < BLOCK_WORDS; i++)
        buf[i] = base + i * 7u;
}

static FARPROC gpa2(HMODULE h, const char* name) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%s_v2", name);
    FARPROC p = GetProcAddress(h, buf);
    if (p) return p;
    snprintf(buf, sizeof(buf), "%s_v3", name);
    p = GetProcAddress(h, buf);
    if (p) return p;
    return GetProcAddress(h, name);
}

static int load_cuda(void) {
    HMODULE h = LoadLibraryA("C:\\Windows\\System32\\nvcuda.dll");
    if (!h) { fprintf(stderr,"[FAIL] LoadLibraryA nvcuda.dll err=%lu\n", GetLastError()); return 0; }
     cuInit_fn               = (PFN_cuInit)GetProcAddress(h, "cuInit");
    cuDeviceGetCount_fn     = (PFN_cuDeviceGetCount)GetProcAddress(h, "cuDeviceGetCount");
    cuDeviceGet_fn          = (PFN_cuDeviceGet)GetProcAddress(h, "cuDeviceGet");
    cuDeviceGetName_fn      = (PFN_cuDeviceGetName)GetProcAddress(h, "cuDeviceGetName");
    cuCtxCreate_fn          = (PFN_cuCtxCreate)gpa2(h, "cuCtxCreate");
    cuCtxDestroy_fn         = (PFN_cuCtxDestroy)GetProcAddress(h, "cuCtxDestroy");
    cuCtxPushCurrent_fn     = (PFN_cuCtxPushCurrent)GetProcAddress(h, "cuCtxPushCurrent_v2");
    cuCtxPopCurrent_fn      = (PFN_cuCtxPopCurrent)GetProcAddress(h, "cuCtxPopCurrent_v2");
    cuCtxSynchronize_fn     = (PFN_cuCtxSynchronize)GetProcAddress(h, "cuCtxSynchronize");
    cuMemAlloc_fn           = (PFN_cuMemAlloc)gpa2(h, "cuMemAlloc");
    cuMemFree_fn            = (PFN_cuMemFree)GetProcAddress(h, "cuMemFree");
    cuMemAllocHost_fn       = (PFN_cuMemAllocHost)gpa2(h, "cuMemAllocHost");
    cuMemFreeHost_fn        = (PFN_cuMemFreeHost)GetProcAddress(h, "cuMemFreeHost");
    cuStreamCreate_fn       = (PFN_cuStreamCreate)GetProcAddress(h, "cuStreamCreate");
    cuStreamDestroy_fn      = (PFN_cuStreamDestroy)GetProcAddress(h, "cuStreamDestroy_v2");
    cuStreamSynchronize_fn  = (PFN_cuStreamSynchronize)GetProcAddress(h, "cuStreamSynchronize");
    cuEventCreate_fn        = (PFN_cuEventCreate)GetProcAddress(h, "cuEventCreate");
    cuEventDestroy_fn       = (PFN_cuEventDestroy)GetProcAddress(h, "cuEventDestroy_v2");
    cuEventRecord_fn        = (PFN_cuEventRecord)GetProcAddress(h, "cuEventRecord");
    cuEventSynchronize_fn   = (PFN_cuEventSynchronize)GetProcAddress(h, "cuEventSynchronize");
    cuCtxSetCurrent_fn      = (PFN_cuCtxSetCurrent)gpa2(h, "cuCtxSetCurrent");
    cuMemcpyHtoDAsync_fn    = (PFN_cuMemcpyHtoDAsync)GetProcAddress(h, "cuMemcpyHtoDAsync_v2");
    cuMemcpyDtoHAsync_fn    = (PFN_cuMemcpyDtoHAsync)GetProcAddress(h, "cuMemcpyDtoHAsync_v2");
    cuStreamWaitEvent_fn    = (PFN_cuStreamWaitEvent)GetProcAddress(h, "cuStreamWaitEvent");
    if (!cuInit_fn || !cuDeviceGetCount_fn || !cuDeviceGet_fn || !cuDeviceGetName_fn ||
        !cuCtxCreate_fn || !cuCtxDestroy_fn || !cuCtxSynchronize_fn ||
        !cuMemAlloc_fn || !cuMemFree_fn || !cuMemAllocHost_fn || !cuMemFreeHost_fn ||
        !cuStreamCreate_fn || !cuStreamDestroy_fn || !cuStreamSynchronize_fn ||
        !cuEventCreate_fn || !cuEventDestroy_fn || !cuEventRecord_fn ||
        !cuEventSynchronize_fn || !cuCtxSetCurrent_fn ||
        !cuMemcpyHtoDAsync_fn || !cuMemcpyDtoHAsync_fn || !cuStreamWaitEvent_fn) {
        fprintf(stderr,"[FAIL] missing CUDA symbols\n"); return 0;
    }
    return 1;
}

typedef struct {
    int tier;
    double heat;
    unsigned long long next_use;
} BlockMeta;

static BlockMeta block_map[NUM_BLOCKS];
static CUdeviceptr dev_gpu1[NUM_BLOCKS];
static CUdeviceptr dev_gpu0[NUM_BLOCKS];
static CUdeviceptr dev_gpu1_total, dev_gpu0_total;
static CUstream stream_copy_gpu1;
static CUstream stream_copy_gpu0;
static CUevent events[NUM_BLOCKS];
static void* pinned_double[2];

static double now_ms(void) {
    LARGE_INTEGER freq, t;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart * 1000.0;
}

static int verify_block(CUcontext ctx, unsigned block_idx, void* expected) {
    CUdeviceptr src = dev_gpu0[block_idx];
    uint32_t* verify_buf = (uint32_t*)malloc(BLOCK_BYTES);
    if (!verify_buf) return 0;

    if (cuMemcpyDtoHAsync_fn(verify_buf, src, BLOCK_BYTES, stream_copy_gpu0) != CUDA_SUCCESS) {
        free(verify_buf);
        return 0;
    }
    cuStreamSynchronize_fn(stream_copy_gpu0);

    uint32_t* exp = (uint32_t*)expected;
    for (unsigned i = 0; i < BLOCK_WORDS; i++)
        if (exp[i] != verify_buf[i]) {
            free(verify_buf);
            return 0;
        }
    free(verify_buf);
    return 1;
}

static int mode_a_serial(void) {
    uint32_t* buf = (uint32_t*)pinned_double[0];
    double total_start = now_ms();
    double wait_ms = 0, compute_ms = 0;
    int checksum_ok = 1;

    for (unsigned i = 0; i < NUM_BLOCKS; i++) {
        double t0 = now_ms();

        /* DtoH: dev_gpu1[i] -> pinned buf */
        if (cuMemcpyDtoHAsync_fn(buf, dev_gpu1[i], BLOCK_BYTES, stream_copy_gpu0) != CUDA_SUCCESS)
            return -1;
        cuStreamSynchronize_fn(stream_copy_gpu0);

        /* HtoD: pinned buf -> dev_gpu0[i] */
        if (cuMemcpyHtoDAsync_fn(dev_gpu0[i], buf, BLOCK_BYTES, stream_copy_gpu0) != CUDA_SUCCESS)
            return -1;
        cuStreamSynchronize_fn(stream_copy_gpu0);
        double t1 = now_ms();
        wait_ms += t1 - t0;

        uint64_t checksum = fnv1a64(buf, BLOCK_BYTES);
        double t2 = now_ms();
        compute_ms += t2 - t1;

        if (!verify_block(0, i, buf)) checksum_ok = 0;
    }

    double total_end = now_ms();
    double total_ms = total_end - total_start;

    printf("A,%u,%.3f,%.3f,%.3f,%d\n", TOTAL_BYTES, total_ms, wait_ms, compute_ms, checksum_ok);
    return checksum_ok ? 0 : 1;
}

static int mode_b_prefetch(void) {
    uint32_t* buf0 = (uint32_t*)pinned_double[0];
    uint32_t* buf1 = (uint32_t*)pinned_double[1];
    double total_start = now_ms();
    double wait_ms = 0, compute_ms = 0;
    int checksum_ok = 1;

    /* Prefetch block 0: DtoH dev_gpu1[0] -> buf0 */
    if (cuMemcpyDtoHAsync_fn(buf0, dev_gpu1[0], BLOCK_BYTES, stream_copy_gpu0) != CUDA_SUCCESS)
        return -1;
    cuEventRecord_fn(events[0], stream_copy_gpu0);

    for (unsigned i = 0; i < NUM_BLOCKS; i++) {
        uint32_t* cur_buf  = (i & 1) ? buf1 : buf0;
        uint32_t* next_buf = (i & 1) ? buf0 : buf1;

        /* Compute (checksum) block i */
        double t1 = now_ms();
        uint64_t checksum = fnv1a64(cur_buf, BLOCK_BYTES);
        double t2 = now_ms();
        compute_ms += t2 - t1;

        /* Start DtoH for block i+1 on stream_copy_gpu0 (overlaps with compute) */
        if (i + 1 < NUM_BLOCKS) {
            double t3 = now_ms();
            if (cuMemcpyDtoHAsync_fn(next_buf, dev_gpu1[i + 1], BLOCK_BYTES, stream_copy_gpu0) != CUDA_SUCCESS)
                return -1;
            cuEventRecord_fn(events[i + 1], stream_copy_gpu0);
            double t4 = now_ms();
            wait_ms += t4 - t3;
        }

        /* Wait for DtoH of current block i */
        double t_wait_start = now_ms();
        cuEventSynchronize_fn(events[i]);
        double t_wait_end = now_ms();
        wait_ms += t_wait_end - t_wait_start;

        /* HtoD current block i -> dev_gpu0[i] */
        double t_h2d = now_ms();
        if (cuMemcpyHtoDAsync_fn(dev_gpu0[i], cur_buf, BLOCK_BYTES, stream_copy_gpu0) != CUDA_SUCCESS)
            return -1;
        cuStreamSynchronize_fn(stream_copy_gpu0);
        double t_h2d_end = now_ms();
        wait_ms += t_h2d_end - t_h2d;

        if (!verify_block(0, i, cur_buf)) checksum_ok = 0;
    }

    double total_end = now_ms();
    double total_ms = total_end - total_start;

    printf("B,%u,%.3f,%.3f,%.3f,%d\n", TOTAL_BYTES, total_ms, wait_ms, compute_ms, checksum_ok);
    return checksum_ok ? 0 : 1;
}

static int mode_c_grouped(CUcontext ctx_gpu1, CUcontext ctx_gpu0, int inject_fail) {
    void* big_pin = NULL;
    CUresult rc = cuMemAllocHost_fn(&big_pin, TOTAL_BYTES);
    if (rc != CUDA_SUCCESS) { fprintf(stderr,"[ERROR] mode_c allocHost rc=%d\n", rc); return -1; }
    uint32_t* big_buf = (uint32_t*)big_pin;

    double total_start = now_ms();
    double wait_ms = 0, compute_ms = 0;
    int checksum_ok = 1;

    for (unsigned i = 0; i < NUM_BLOCKS; i++)
        fill_block(big_buf + i * BLOCK_WORDS, i);

    /* DtoH from dev_gpu1_total: use ctx_gpu1 with its own stream */
    cuCtxSetCurrent_fn(ctx_gpu1);
    CUstream s1 = NULL;
    if (cuStreamCreate_fn(&s1, 0)) { fprintf(stderr,"[ERROR] mode_c stream s1\n"); cuMemFreeHost_fn(big_pin); return -1; }

    double t0 = now_ms();
    if (cuMemcpyDtoHAsync_fn(big_buf, dev_gpu1_total, TOTAL_BYTES, s1) != CUDA_SUCCESS) {
        fprintf(stderr,"[ERROR] mode_c DtoH\n"); cuStreamDestroy_fn(s1); cuMemFreeHost_fn(big_pin); return -1;
    }
    cuStreamSynchronize_fn(s1);
    double t1 = now_ms();
    wait_ms += t1 - t0;

    double t_compute_start = now_ms();
    uint64_t checksum = fnv1a64(big_buf, TOTAL_BYTES);
    (void)checksum;
    double t_compute_end = now_ms();
    compute_ms += t_compute_end - t_compute_start;

    double t_h2d_start = now_ms();
    /* HtoD to dev_gpu0_total: switch to ctx_gpu0 with its own stream */
    cuCtxSetCurrent_fn(ctx_gpu0);
    CUstream s0 = NULL;
    if (cuStreamCreate_fn(&s0, 0)) { fprintf(stderr,"[ERROR] mode_c stream s0\n"); cuStreamDestroy_fn(s1); cuMemFreeHost_fn(big_pin); return -1; }
    if (cuMemcpyHtoDAsync_fn(dev_gpu0_total, big_buf, TOTAL_BYTES, s0) != CUDA_SUCCESS) {
        fprintf(stderr,"[ERROR] mode_c HtoD\n"); cuStreamDestroy_fn(s1); cuStreamDestroy_fn(s0); cuMemFreeHost_fn(big_pin); return -1;
    }
    cuStreamSynchronize_fn(s0);
    double t_h2d_end = now_ms();
    wait_ms += t_h2d_end - t_h2d_start;

    /* Verify full readback on ctx_gpu0 */
    void* verify_pin = NULL;
    CUresult rc_v = cuMemAllocHost_fn(&verify_pin, TOTAL_BYTES);
    fprintf(stderr,"[DBG] verify alloc rc=%d\n", rc_v);
    uint32_t* verify_buf = (uint32_t*)verify_pin;
    if (rc_v != CUDA_SUCCESS) { fprintf(stderr,"[ERROR] mode_c verify allocHost\n"); cuStreamDestroy_fn(s1); cuStreamDestroy_fn(s0); cuMemFreeHost_fn(big_pin); return -1; }
    CUresult rc_d = cuMemcpyDtoHAsync_fn(verify_buf, dev_gpu0_total, TOTAL_BYTES, s0);
    fprintf(stderr,"[DBG] verify DtoH rc=%d\n", rc_d);
    if (rc_d != CUDA_SUCCESS) {
        fprintf(stderr,"[ERROR] mode_c verify DtoH\n"); cuMemFreeHost_fn(verify_pin); cuStreamDestroy_fn(s1); cuStreamDestroy_fn(s0); cuMemFreeHost_fn(big_pin); return -1;
    }
    CUresult rc_s = cuStreamSynchronize_fn(s0);
    fprintf(stderr,"[DBG] verify sync rc=%d\n", rc_s);
    if (inject_fail) verify_buf[8192] ^= 0xFFFFFFFFu;
    for (unsigned i = 0; i < TOTAL_BYTES / 4; i++)
        if (verify_buf[i] != big_buf[i]) { checksum_ok = 0; break; }
    cuMemFreeHost_fn(verify_pin);

    cuStreamDestroy_fn(s1);
    cuStreamDestroy_fn(s0);

    double total_end = now_ms();
    double total_ms = total_end - total_start;

    printf("C,%u,%.3f,%.3f,%.3f,%d\n", TOTAL_BYTES, total_ms, wait_ms, compute_ms, checksum_ok);
    cuMemFreeHost_fn(big_pin);
    return checksum_ok ? 0 : 1;
}

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    int inject_fail = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--inject-fail")) inject_fail = 1;
    }

    if (!load_cuda()) { fprintf(stderr,"[FAIL] CUDA load\n"); return 1; }
    if (cuInit_fn(0))   { fprintf(stderr,"[FAIL] cuInit\n");    return 1; }

    int ndev = 0;
    cuDeviceGetCount_fn(&ndev);
    if (ndev < 2) { fprintf(stderr,"[FAIL] need >=2 GPUs\n"); return 1; }

    char n0[256]={0}, n1[256]={0};
    CUdevice d0, d1;
    cuDeviceGet_fn(&d0, 0); cuDeviceGetName_fn(n0, 256, d0);
    cuDeviceGet_fn(&d1, 1); cuDeviceGetName_fn(n1, 256, d1);
    printf("GPU0: %s\nGPU1: %s\n", n0, n1);
    printf("\n");
    fflush(stdout);

    int g3060 = -1, g5060 = -1;
    for (int i = 0; i < ndev; i++) {
        char nm[256]={0}; CUdevice d;
        cuDeviceGet_fn(&d, i); cuDeviceGetName_fn(nm, 256, d);
        if (strstr(nm, "3060")) g3060 = i;
        if (strstr(nm, "5060")) g5060 = i;
    }
    if (g3060 < 0 || g5060 < 0) {
        fprintf(stderr,"[FAIL] cannot identify GPUs\n"); return 1;
    }
    printf("3060=gpu%d  5060Ti=gpu%d\n\n", g3060, g5060);
    fflush(stdout);

    CUcontext ctx_gpu1 = NULL, ctx_gpu0 = NULL;
    CUresult cr = cuCtxCreate_fn(&ctx_gpu1, 0, g3060);
    if (cr) { fprintf(stderr,"[ERROR] cuCtxCreate gpu1 code=%d\n", cr); return 1; }
    cr = cuCtxCreate_fn(&ctx_gpu0, 0, g5060);
    if (cr) { fprintf(stderr,"[ERROR] cuCtxCreate gpu0 code=%d\n", cr); cuCtxDestroy_fn(ctx_gpu1); return 1; }

    cuCtxSetCurrent_fn(ctx_gpu1);
    if (cuMemAlloc_fn(&dev_gpu1_total, TOTAL_BYTES)) { fprintf(stderr,"[ERROR] alloc dev_gpu1_total\n"); return 1; }
    for (unsigned i = 0; i < NUM_BLOCKS; i++) dev_gpu1[i] = dev_gpu1_total + i * BLOCK_BYTES;

    cuCtxSetCurrent_fn(ctx_gpu0);
    if (cuMemAlloc_fn(&dev_gpu0_total, TOTAL_BYTES)) { fprintf(stderr,"[ERROR] alloc dev_gpu0_total\n"); return 1; }
    for (unsigned i = 0; i < NUM_BLOCKS; i++) dev_gpu0[i] = dev_gpu0_total + i * BLOCK_BYTES;

    if (cuStreamCreate_fn(&stream_copy_gpu1, 0)) { fprintf(stderr,"[ERROR] create stream_copy_gpu1\n"); return 1; }
    if (cuStreamCreate_fn(&stream_copy_gpu0, 0)) { fprintf(stderr,"[ERROR] create stream_copy_gpu0\n"); return 1; }

    for (unsigned i = 0; i < NUM_BLOCKS; i++) {
        if (cuEventCreate_fn(&events[i], 0)) { fprintf(stderr,"[ERROR] create event[%u]\n", i); return 1; }
        block_map[i].tier = 1;
        block_map[i].heat = 0.5;
        block_map[i].next_use = i;
    }

    if (cuMemAllocHost_fn(&pinned_double[0], BLOCK_BYTES)) { fprintf(stderr,"[ERROR] alloc pinned[0]\n"); return 1; }
    if (cuMemAllocHost_fn(&pinned_double[1], BLOCK_BYTES)) { fprintf(stderr,"[ERROR] alloc pinned[1]\n"); return 1; }

    /* Seed dev_gpu1 with pattern via HtoD (outside timing, sync per block) */
    {
        uint32_t* seed_buf = (uint32_t*)pinned_double[0];
        cuCtxSetCurrent_fn(ctx_gpu1);
        for (unsigned i = 0; i < NUM_BLOCKS; i++) {
            fill_block(seed_buf, i);
            if (cuMemcpyHtoDAsync_fn(dev_gpu1_total + i * BLOCK_BYTES, seed_buf, BLOCK_BYTES, stream_copy_gpu1) != CUDA_SUCCESS) {
                fprintf(stderr,"[ERROR] seed gpu1[%u]\n", i); return 1;
            }
            cuStreamSynchronize_fn(stream_copy_gpu1);
        }
    }

    printf("mode,bytes,total_ms,wait_ms,compute_ms,checksum_ok\n");
    fflush(stdout);

    int fail_count = 0;

    int r = mode_a_serial();
    if (r != 0) fail_count++;

    r = mode_b_prefetch();
    if (r != 0) fail_count++;

    r = mode_c_grouped(ctx_gpu1, ctx_gpu0, inject_fail);
    if (r != 0) fail_count++;

    cuMemFreeHost_fn(pinned_double[0]);
    cuMemFreeHost_fn(pinned_double[1]);
    for (unsigned i = 0; i < NUM_BLOCKS; i++) cuEventDestroy_fn(events[i]);
    cuCtxSetCurrent_fn(ctx_gpu1); cuMemFree_fn(dev_gpu1_total);
    cuCtxSetCurrent_fn(ctx_gpu0); cuMemFree_fn(dev_gpu0_total);
    cuStreamDestroy_fn(stream_copy_gpu1);
    cuStreamDestroy_fn(stream_copy_gpu0);
    cuCtxDestroy_fn(ctx_gpu0);
    cuCtxDestroy_fn(ctx_gpu1);

    printf("\nFAIL: %d\n", fail_count);
    fflush(stdout);
    return fail_count > 0 ? 1 : 0;
}