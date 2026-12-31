/*
 * UMC bench_block_words.c  (corrected)
 *
 * Real cross-GPU pipeline benchmark:
 *   known pattern -> pinned src -> H2D(src stream) -> event ->
 *   cuStreamWaitEvent -> H2D(dst stream) into dst dev mem ->
 *   D2H(dst stream) into pinned verify buffer -> byte-compare gate.
 *
 * Double-buffered pinned source: two buffers so the next copy can be
 * issued while the current one is still in flight on the streams.
 * Timing: QueryPerformanceCounter starts before the first enqueue and
 * stops only after the final D2H streams + ctx are synchronized.
 *
 * CSV: direction,chunk_words,chunk_bytes,total_bytes,copies,ms,GB/s,checksum_ok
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
#define TOTAL_TARGET (4u*1024u*1024u)
#define MAX_COPIES   4096u

static const unsigned chunk_words_list[] = {
    1,4,7,16,64,256,1024,4096,16384,65536
};
#define NUM_CHUNKS ((int)(sizeof(chunk_words_list)/sizeof(chunk_words_list[0])))

static uint64_t fnv1a64(const void* d, size_t len) {
    const uint8_t* p = (const uint8_t*)d;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

/* Fill pinned buffer with a known deterministic pattern (same for all copies). */
static void fill_pattern(uint32_t* buf, unsigned words) {
    for (unsigned i = 0; i < words; i++)
        buf[i] = (uint32_t)(i * 7u + 0xA5A5u);
}

static FARPROC gpa2(HMODULE h, const char* name) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%s_v2", name);
    FARPROC p = GetProcAddress(h, buf);
    if (p) { fprintf(stderr,"[info] %s -> %s_v2\n", name, name); return p; }
    snprintf(buf, sizeof(buf), "%s_v3", name);
    p = GetProcAddress(h, buf);
    if (p) { fprintf(stderr,"[info] %s -> %s_v3\n", name, name); return p; }
    p = GetProcAddress(h, name);
    if (p) fprintf(stderr,"[info] %s -> %s (base)\n", name, name);
    return p;
}

static int load_cuda(void) {
    HMODULE h = LoadLibraryA("C:\\Windows\\System32\\nvcuda.dll");
    if (!h) { fprintf(stderr,"[FAIL] LoadLibraryA nvcuda.dll err=%lu\n", GetLastError()); return 0; }
    char modpath[260] = {0};
    GetModuleFileNameA(h, modpath, sizeof(modpath));
    fprintf(stderr, "[info] nvcuda.dll loaded from: %s\n", modpath);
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

/*
 * bench_direction:
 *   pinned[i%2] -> H2D(stream_src) -> record event ->
 *   cuStreamWaitEvent(dst_stream, event) -> H2D(dst_stream) into dptr_dst ->
 *   D2H(stream_dst) dptr_dst -> pinned_verify -> sync -> byte-compare.
 * Returns 1 on all-ok, 0 on mismatch. Fills out_* with timing.
 */
static int bench_direction(
    int src_gpu, int dst_gpu,
    unsigned chunk_words,
    unsigned* out_copies,
    uint64_t* out_total_bytes,
    double* out_ms,
    long long* out_ticks_delta,
    long long* out_freq,
    int* out_checksum_ok)
{
    unsigned chunk_bytes = chunk_words * WORD_SIZE;

    unsigned copies = TOTAL_TARGET / chunk_bytes;
    if (copies < 1) copies = 1;
    if (copies > MAX_COPIES) copies = MAX_COPIES;
    uint64_t total_bytes = (uint64_t)copies * chunk_bytes;

    *out_copies = copies;
    *out_total_bytes = total_bytes;
    *out_checksum_ok = 0;

    CUdevice dev_src, dev_dst;
    CUcontext ctx_src = NULL, ctx_dst = NULL;
    CUstream stream_src = NULL, stream_dst = NULL;
    CUevent ev = NULL;
    CUdeviceptr dptr_src = 0, dptr_dst = 0;
    void *pinned[2] = {NULL, NULL};
    void *pinned_verify = NULL;

    fprintf(stderr, "[debug] allocating ctx/streams...\n"); fflush(stderr);
    if (cuDeviceGet_fn(&dev_src, src_gpu)) { fprintf(stderr,"[debug] cuDeviceGet src fail\n"); return 0; }
    fprintf(stderr, "[debug] dev_src=%d (src_gpu=%d)\n", dev_src, src_gpu); fflush(stderr);
    if (cuDeviceGet_fn(&dev_dst, dst_gpu)) { fprintf(stderr,"[debug] cuDeviceGet dst fail\n"); return 0; }
    fprintf(stderr, "[debug] dev_dst=%d (dst_gpu=%d)\n", dev_dst, dst_gpu); fflush(stderr);
    CUresult cr = cuCtxCreate_fn(&ctx_src, 0, dev_src);
    if (cr) { fprintf(stderr,"[ERROR] cuCtxCreate src code=%d\n", cr); return 0; }
    cr = cuCtxCreate_fn(&ctx_dst, 0, dev_dst);
    if (cr) { fprintf(stderr,"[ERROR] cuCtxCreate dst code=%d\n", cr); cuCtxDestroy_fn(ctx_src); return 0; }
    fprintf(stderr, "[info] ctx_src=%p ctx_dst=%p pushing current\n", (void*)ctx_src, (void*)ctx_dst); fflush(stderr);
    CUresult sret = cuCtxPushCurrent_fn(ctx_src);
    if (sret) { fprintf(stderr,"[ERROR] cuCtxPushCurrent(ctx_src) code=%d\n", sret); cuCtxDestroy_fn(ctx_dst); cuCtxDestroy_fn(ctx_src); return 0; }
    if (cuStreamCreate_fn(&stream_src, 0)) goto fail;
    if (cuStreamCreate_fn(&stream_dst, 0)) goto fail_dst;
    if (cuEventCreate_fn(&ev, 0)) goto fail_dst;
    fprintf(stderr, "[debug] cuMemAlloc_fn=%p dptr_src size=%llu\n", (void*)cuMemAlloc_fn, (unsigned long long)total_bytes); fflush(stderr);
    CUresult rc = cuMemAlloc_fn(&dptr_src, total_bytes);
    if (rc) { fprintf(stderr,"[ERROR] cuMemAlloc dptr_src FAIL code=%d\n", rc); goto fail_ev; }
    cuCtxSetCurrent_fn(ctx_dst);
    fprintf(stderr, "[debug] cuMemAlloc dptr_dst (ctx_dst)\n"); fflush(stderr);
    if (cuMemAlloc_fn(&dptr_dst, total_bytes)) { fprintf(stderr,"[ERROR] cuMemAlloc dptr_dst FAIL err=%d\n", cuCtxSynchronize_fn()); goto fail_dsrc; }
    cuCtxSetCurrent_fn(ctx_src);
    fprintf(stderr, "[debug] cuMemAllocHost pinned[0] size=%u\n", chunk_bytes); fflush(stderr);
    if (cuMemAllocHost_fn(&pinned[0], chunk_bytes)) { fprintf(stderr,"[debug] cuMemAllocHost pinned[0] FAIL\n"); goto fail_ddst; }
    fprintf(stderr, "[debug] cuMemAllocHost pinned[1]\n"); fflush(stderr);
    if (cuMemAllocHost_fn(&pinned[1], chunk_bytes)) { fprintf(stderr,"[debug] cuMemAllocHost pinned[1] FAIL\n"); goto fail_p1; }
    fprintf(stderr, "[debug] cuMemAllocHost pinned_verify\n"); fflush(stderr);
    if (cuMemAllocHost_fn(&pinned_verify, chunk_bytes)) { fprintf(stderr,"[debug] cuMemAllocHost pinned_verify FAIL\n"); goto fail_p0; }
    fprintf(stderr, "[debug] all allocs ok, filling pattern\n"); fflush(stderr);

    /* Fill both pinned buffers with the known deterministic pattern. */
    fill_pattern((uint32_t*)pinned[0], chunk_words);
    fill_pattern((uint32_t*)pinned[1], chunk_words);

    /* Fill device src buffer with pattern for first chunk (warm-up). */
    cuCtxSetCurrent_fn(ctx_src);
    cuMemcpyHtoDAsync_fn(dptr_src, pinned[0], chunk_bytes, stream_src);
    cuStreamSynchronize_fn(stream_src);

    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    fprintf(stderr, "[debug] QPF freq=%lld\n", (long long)freq.QuadPart); fflush(stderr);
    int checksum_ok = 0;

    /* Start clock before first enqueue. */
    QueryPerformanceCounter(&t0);
    fprintf(stderr, "[debug] t0=%lld\n", (long long)t0.QuadPart); fflush(stderr);

    for (unsigned c = 0; c < copies; c++) {
        unsigned slot = c & 1u;
        uint32_t *src_buf = (uint32_t*)pinned[slot];

        /* H2D: pinned -> dptr_src on src stream. */
        cuMemcpyHtoDAsync_fn(dptr_src, src_buf, chunk_bytes, stream_src);
        /* Event marks src copy complete. */
        cuEventRecord_fn(ev, stream_src);

        /* Cross-context ordering: dst stream waits for the event. */
        cuCtxSetCurrent_fn(ctx_dst);
        if (cuStreamWaitEvent_fn(stream_dst, ev, 0) != CUDA_SUCCESS) {
            cuEventSynchronize_fn(ev);
        }

        /* H2D: dptr_src -> dptr_dst on dst stream (the real cross-GPU move). */
        cuMemcpyHtoDAsync_fn(dptr_dst, dptr_src, chunk_bytes, stream_dst);

        /* D2H: dptr_dst -> pinned_verify on dst stream. */
        cuMemcpyDtoHAsync_fn(pinned_verify, dptr_dst, chunk_bytes, stream_dst);
    }

    /* Wait for ALL work to finish before stopping the clock and verifying. */
    cuStreamSynchronize_fn(stream_dst);
    cuStreamSynchronize_fn(stream_src);
    cuCtxSynchronize_fn();

    QueryPerformanceCounter(&t1);
    long long delta = (long long)(t1.QuadPart - t0.QuadPart);
    fprintf(stderr, "[debug] t1=%lld delta=%lld freq=%lld\n", (long long)t1.QuadPart, delta, (long long)freq.QuadPart); fflush(stderr);
    *out_ticks_delta = delta;
    *out_freq = (long long)freq.QuadPart;
    *out_ms = (double)delta * 1000.0 / (double)freq.QuadPart;

     /* Verify: last written copy (src pattern for copy copies-1) vs verify buffer. */
    {
        unsigned last = (copies - 1) & 1u;
        uint32_t *expect = (uint32_t*)pinned[last];
        uint32_t *got    = (uint32_t*)pinned_verify;
        checksum_ok = 1;
        for (unsigned i = 0; i < chunk_words; i++) {
            if (expect[i] != got[i]) {
                checksum_ok = 0;
                break;
            }
        }
    }
    *out_checksum_ok = checksum_ok;

fail_p0:
    cuMemFreeHost_fn(pinned[0]);
fail_p1:
    cuMemFreeHost_fn(pinned[1]);
fail_ddst:
    cuMemFree_fn(dptr_dst);
fail_dsrc:
    cuMemFree_fn(dptr_src);
fail_ev:
    cuEventDestroy_fn(ev);
fail_dst:
    cuStreamDestroy_fn(stream_dst);
fail:
    cuStreamDestroy_fn(stream_src);
    cuCtxDestroy_fn(ctx_dst);
    cuCtxDestroy_fn(ctx_src);
    return checksum_ok;
}

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    /* Optional argv: [chunk_words] [direction]
     *   chunk_words: single value (e.g. 4096); omit = run all
     *   direction:   0=3060to5060Ti  1=5060TiTo3060  2=both (default) */
    unsigned force_chunk_words = 0;
    int force_direction = 2; /* both */
    if (argc >= 2) {
        force_chunk_words = (unsigned)atoi(argv[1]);
        if (force_chunk_words == 0) {
            fprintf(stderr, "[FAIL] invalid chunk_words: %s\n", argv[1]);
            return 1;
        }
    }
    if (argc >= 3) {
        force_direction = atoi(argv[2]);
        if (force_direction < 0 || force_direction > 2) {
            fprintf(stderr, "[FAIL] invalid direction: %s (use 0,1 or 2)\n", argv[2]);
            return 1;
        }
    }

    printf("=== UMC bench_block_words (corrected) ===\n");
    printf("Word32=4B  target~4MiB/config\n");
    if (force_chunk_words) printf("single_chunk_words=%u\n", force_chunk_words);
    if (force_direction != 2) printf("direction_filter=%d\n", force_direction);
    printf("\n");
    fflush(stdout);

    fprintf(stderr, "[step] init\n"); fflush(stderr);
    if (!load_cuda()) { fprintf(stderr,"[FAIL] CUDA load\n"); return 1; }
    if (cuInit_fn(0))   { fprintf(stderr,"[FAIL] cuInit\n");    return 1; }
    fprintf(stderr, "[step] cuInit ok\n"); fflush(stderr);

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

    printf("direction,chunk_words,chunk_bytes,total_bytes,copies,ms,GB/s,checksum_ok,ticks_delta,freq\n");
    fflush(stdout);

    int fail_count = 0;

    for (int ci = 0; ci < NUM_CHUNKS; ci++) {
        unsigned cw = chunk_words_list[ci];
        if (force_chunk_words && cw != force_chunk_words) continue;
        unsigned cb = cw * WORD_SIZE;

        /* Direction 0: 3060 -> 5060Ti */
        if (force_direction == 0 || force_direction == 2) {
            unsigned cp=0; uint64_t tb=0; double ms=0; int ok=0;
            long long tdelta=0, tfreq=0;
            bench_direction(g3060, g5060, cw, &cp, &tb, &ms, &tdelta, &tfreq, &ok);
            double gbps = (ms > 0.0) ? ((double)tb / ms / 1.0e6) : 0.0;
            printf("3060->5060Ti,%u,%u,%llu,%u,%.3f,%.4f,%d,%lld,%lld\n",
                   cw, cb, (unsigned long long)tb, cp, ms, gbps, ok, tdelta, tfreq);
            fflush(stdout);
            if (!ok) fail_count++;
        }

        /* Direction 1: 5060Ti -> 3060 */
        if (force_direction == 1 || force_direction == 2) {
            unsigned cp=0; uint64_t tb=0; double ms=0; int ok=0;
            long long tdelta=0, tfreq=0;
            bench_direction(g5060, g3060, cw, &cp, &tb, &ms, &tdelta, &tfreq, &ok);
            double gbps = (ms > 0.0) ? ((double)tb / ms / 1.0e6) : 0.0;
            printf("5060Ti->3060,%u,%u,%llu,%u,%.3f,%.4f,%d,%lld,%lld\n",
                   cw, cb, (unsigned long long)tb, cp, ms, gbps, ok, tdelta, tfreq);
            fflush(stdout);
            if (!ok) fail_count++;
        }
    }

    printf("\nFAIL: %d\n", fail_count);
    fflush(stdout);
    return fail_count > 0 ? 1 : 0;
}