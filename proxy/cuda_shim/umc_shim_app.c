/* umc_shim_app.c - test harness for cuda_shim.dll
 * UMC_SHIM_MODE=off -> real nvcuda.dll (System32)
 * UMC_SHIM_MODE=on  -> proxy/cuda_shim/build/cuda_shim.dll
 */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef struct CUctx_st *CUctx;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef int CUresult;
typedef enum { CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 4 } CUfunction_attribute;

static LARGE_INTEGER g_qpc_freq;
static double qpc_hz(void) {
    static int init = 0;
    if (!init) { QueryPerformanceFrequency(&g_qpc_freq); init = 1; }
    return (double)g_qpc_freq.QuadPart;
}

typedef int  (WINAPI *PFN_cuInit)(unsigned int);
typedef int  (WINAPI *PFN_cuDeviceGetCount)(int*);
typedef int  (WINAPI *PFN_cuMemAlloc_v2)(void**, size_t);
typedef int  (WINAPI *PFN_cuMemFree_v2)(void*);
typedef int  (WINAPI *PFN_cuMemcpyHtoD_v2)(void*, const void*, size_t);
typedef int  (WINAPI *PFN_cuMemcpyDtoH_v2)(void*, void*, size_t);
typedef int  (WINAPI *PFN_cuCtxCreate_v2)(CUctx*, unsigned int, int);
typedef int  (WINAPI *PFN_cuCtxPushCurrent_v2)(CUctx);
typedef int  (WINAPI *PFN_cuCtxSetCurrent)(CUctx);
typedef int  (WINAPI *PFN_cuDeviceGet)(int*, int);
typedef int  (WINAPI *PFN_umc_migrate_async)(int, int, size_t, int);
typedef int  (WINAPI *PFN_umc_migrate_wait)(int);

typedef struct {
    HMODULE          hmod;
    PFN_cuInit       cuInit;
    PFN_cuDeviceGetCount cuDeviceGetCount;
    PFN_cuMemAlloc_v2 cuMemAlloc_v2;
    PFN_cuMemFree_v2 cuMemFree_v2;
    PFN_cuMemcpyHtoD_v2 cuMemcpyHtoD_v2;
    PFN_cuMemcpyDtoH_v2 cuMemcpyDtoH_v2;
    HMODULE          hmod_ctx;
    PFN_cuCtxCreate_v2 cuCtxCreate_v2;
    PFN_cuCtxPushCurrent_v2 cuCtxPushCurrent_v2;
    PFN_cuCtxSetCurrent cuCtxSetCurrent;
    PFN_cuDeviceGet  cuDeviceGet;
    PFN_umc_migrate_async umc_migrate_async;
    PFN_umc_migrate_wait  umc_migrate_wait;
} cuda_api;

static double qpc_ms(LARGE_INTEGER a, LARGE_INTEGER b) {
    return ((double)(b.QuadPart - a.QuadPart) * 1000.0) / qpc_hz();
}

static int cmp_dbl(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static double median5(double v[]) {
    qsort(v, 5, sizeof(double), cmp_dbl);
    return v[2];
}

static cuda_api load_api(const char* path) {
    cuda_api api = {0};
    api.hmod = LoadLibraryA(path);
    if (!api.hmod) {
        fprintf(stderr, "FAIL: LoadLibraryA(%s) err=%lu\n", path, GetLastError());
        return api;
    }
    fprintf(stderr, "[dbg] loaded %s err=%lu\n", path, GetLastError());

    /* cuInit and cuDeviceGetCount: always from real nvcuda.dll */
    api.hmod_ctx = LoadLibraryA("C:\\Windows\\System32\\nvcuda.dll");
    if (!api.hmod_ctx) {
        fprintf(stderr, "FAIL: LoadLibraryA(nvcuda.dll) err=%lu\n", GetLastError());
        FreeLibrary(api.hmod); api.hmod = NULL; return api;
    }
    api.cuInit           = (PFN_cuInit)           GetProcAddress(api.hmod_ctx, "cuInit");
    api.cuDeviceGetCount = (PFN_cuDeviceGetCount) GetProcAddress(api.hmod_ctx, "cuDeviceGetCount");
    api.cuCtxCreate_v2      = (PFN_cuCtxCreate_v2)      GetProcAddress(api.hmod_ctx, "cuCtxCreate_v2");
    api.cuCtxPushCurrent_v2 = (PFN_cuCtxPushCurrent_v2) GetProcAddress(api.hmod_ctx, "cuCtxPushCurrent_v2");
    api.cuCtxSetCurrent     = (PFN_cuCtxSetCurrent)     GetProcAddress(api.hmod_ctx, "cuCtxSetCurrent");
    api.cuDeviceGet         = (PFN_cuDeviceGet)         GetProcAddress(api.hmod_ctx, "cuDeviceGet");

    /* memory ops: prefer shim, fall back to v1 names */
    api.cuMemAlloc_v2    = (PFN_cuMemAlloc_v2)    GetProcAddress(api.hmod, "cuMemAlloc_v2");
    api.cuMemFree_v2     = (PFN_cuMemFree_v2)     GetProcAddress(api.hmod, "cuMemFree_v2");
    api.cuMemcpyHtoD_v2  = (PFN_cuMemcpyHtoD_v2)  GetProcAddress(api.hmod, "cuMemcpyHtoD_v2");
    api.cuMemcpyDtoH_v2  = (PFN_cuMemcpyDtoH_v2)  GetProcAddress(api.hmod, "cuMemcpyDtoH_v2");
    if (!api.cuMemAlloc_v2)   api.cuMemAlloc_v2   = (PFN_cuMemAlloc_v2)   GetProcAddress(api.hmod, "cuMemAlloc");
    if (!api.cuMemFree_v2)    api.cuMemFree_v2    = (PFN_cuMemFree_v2)    GetProcAddress(api.hmod, "cuMemFree");
    if (!api.cuMemcpyHtoD_v2) api.cuMemcpyHtoD_v2 = (PFN_cuMemcpyHtoD_v2) GetProcAddress(api.hmod, "cuMemcpyHtoD");
    if (!api.cuMemcpyDtoH_v2) api.cuMemcpyDtoH_v2 = (PFN_cuMemcpyDtoH_v2) GetProcAddress(api.hmod, "cuMemcpyDtoH");

    api.umc_migrate_async = (PFN_umc_migrate_async) GetProcAddress(api.hmod, "umc_migrate_async");
    api.umc_migrate_wait  = (PFN_umc_migrate_wait)  GetProcAddress(api.hmod, "umc_migrate_wait");

    if (!api.cuInit || !api.cuDeviceGetCount || !api.cuMemAlloc_v2 ||
        !api.cuMemFree_v2 || !api.cuMemcpyHtoD_v2 || !api.cuMemcpyDtoH_v2) {
        fprintf(stderr, "FAIL: missing exports in %s (cuInit=%p devcount=%p alloc=%p free=%p htoD=%p dtoH=%p)\n",
            path, api.cuInit, api.cuDeviceGetCount, api.cuMemAlloc_v2,
            api.cuMemFree_v2, api.cuMemcpyHtoD_v2, api.cuMemcpyDtoH_v2);
        FreeLibrary(api.hmod_ctx); api.hmod_ctx = NULL;
        FreeLibrary(api.hmod); api.hmod = NULL;
        return api;
    }
    return api;
}

int main(int argc, char** argv) {
    const char* mode = getenv("UMC_SHIM_MODE");
    if (!mode) mode = "off";

    char dll_path[512];
    if (strcmp(mode, "on") == 0) {
        strcpy(dll_path, "C:\\Users\\luisf\\driver-umc\\proxy\\cuda_shim\\build\\cuda_shim.dll");
    } else {
        strcpy(dll_path, "C:\\Windows\\System32\\nvcuda.dll");
    }

    fprintf(stdout, "mode=%s dll=%s\n", mode, dll_path);

    cuda_api api = load_api(dll_path);
    if (!api.hmod) { fprintf(stderr, "FAIL: cannot load %s\n", dll_path); return 1; }

    int r;
    r = api.cuInit(0);
    if (r != 0) { fprintf(stderr, "FAIL: cuInit=%d\n", r); return 1; }

    int devcount = 0;
    r = api.cuDeviceGetCount(&devcount);
    if (r != 0) { fprintf(stderr, "FAIL: cuDeviceGetCount=%d\n", r); return 1; }
    if (devcount < 1) { fprintf(stderr, "FAIL: devcount=%d\n", devcount); return 1; }

    int dev = 0;
    if (api.cuDeviceGet) {
        r = api.cuDeviceGet(&dev, 0);
        if (r != 0) { fprintf(stderr, "FAIL: cuDeviceGet=%d\n", r); return 1; }
    }

    CUctx ctx = NULL;
    if (api.cuCtxCreate_v2) {
        r = api.cuCtxCreate_v2(&ctx, 0, dev);
        if (r != 0) { fprintf(stderr, "FAIL: cuCtxCreate_v2=%d\n", r); return 1; }
        if (api.cuCtxSetCurrent) {
            r = api.cuCtxSetCurrent(ctx);
            if (r != 0) fprintf(stderr, "WARN: cuCtxSetCurrent=%d\n", r);
        }
    }

    const char* inject_test = getenv("UMC_APP_INJECT_TEST");
    if (inject_test && inject_test[0] == '1') {
        size_t sz = 1048576;
        void* dptr = NULL;
        r = api.cuMemAlloc_v2(&dptr, sz);
        if (r != 0) { fprintf(stderr, "FAIL: alloc=%d\n", r); return 1; }
        unsigned char* hptr = (unsigned char*)malloc(sz);
        if (!hptr) { fprintf(stderr, "FAIL: malloc\n"); return 1; }
        for (size_t j = 0; j < sz; j++) hptr[j] = (unsigned char)(j & 0xFF);

        r = api.cuMemcpyHtoD_v2(dptr, hptr, sz);
        if (r != 0) { fprintf(stderr, "FAIL: htod=%d\n", r); return 1; }

        SetEnvironmentVariableA("UMC_INJECT_FAIL", "1");
        r = api.cuMemcpyDtoH_v2(hptr, dptr, sz);
        int inject_rc = r;
        printf("inject_rc=%d\n", inject_rc);
        if (inject_rc == 0) { printf("FAIL: expected error\n"); return 1; }

        SetEnvironmentVariableA("UMC_INJECT_FAIL", NULL);
        memset(hptr, 0, sz);
        r = api.cuMemcpyDtoH_v2(hptr, dptr, sz);
        int readback_ok = (r == 0);
        int retry_ok = 1;
        for (size_t j = 0; readback_ok && j < sz; j++)
            if (hptr[j] != (unsigned char)(j & 0xFF)) { readback_ok = 0; break; }
        for (int t = 0; readback_ok && t < 3; t++) {
            memset(hptr, 0, sz);
            r = api.cuMemcpyDtoH_v2(hptr, dptr, sz);
            for (size_t j = 0; r == 0 && j < sz; j++)
                if (hptr[j] != (unsigned char)(j & 0xFF)) { retry_ok = 0; break; }
        }
        printf("readback_ok=%d,retry_ok=%d\n", readback_ok, retry_ok);

        _putenv("UMC_INJECT_FAIL=");
        api.cuMemFree_v2(dptr);
        free(hptr);
        return (readback_ok && retry_ok) ? 0 : 1;
    }

    /* ---- UMC_APP_KERNEL_TEST=1 ---- */
    const char* kernel_test = getenv("UMC_APP_KERNEL_TEST");
    if (kernel_test && kernel_test[0] == '1') {
        /* alloc 4 MiB via shim with limit=1 -> must route to gpu1 */
        SetEnvironmentVariableA("UMC_VRAM_LIMIT_BYTES", "1");
        void* d1 = NULL;
        r = api.cuMemAlloc_v2(&d1, 4194304);
        if (r != 0) { fprintf(stderr, "FAIL: kernel alloc1=%d\n", r); return 1; }

        uint32_t* hsrc = (uint32_t*)malloc(4194304);
        if (!hsrc) { fprintf(stderr, "FAIL: malloc hsrc\n"); return 1; }
        for (size_t i = 0; i < 4194304/4; i++) hsrc[i] = (uint32_t)i;

        if (!(getenv("UMC_APP_ROUNDTRIP_TEST") && getenv("UMC_APP_ROUNDTRIP_TEST")[0] == '1')) {
            r = api.cuMemcpyHtoD_v2(d1, hsrc, 4194304);
            if (r != 0) { fprintf(stderr, "FAIL: kernel htod1=%d\n", r); return 1; }
        }

        /* clear limit -> next alloc goes to gpu0 */
        SetEnvironmentVariableA("UMC_VRAM_LIMIT_BYTES", "");
        void* d0 = NULL;
        r = api.cuMemAlloc_v2(&d0, 4194304);
        if (r != 0) { fprintf(stderr, "FAIL: kernel alloc0=%d\n", r); return 1; }

        LARGE_INTEGER th, te;
        int mig_mode = 0;
        double migrate_ms = 0.0, wait_ms = 0.0;
        if (getenv("UMC_APP_ROUNDTRIP_TEST") && getenv("UMC_APP_ROUNDTRIP_TEST")[0] == '1') {
            /* roundtrip: demote gpu0->gpu1 wait, promote gpu1->gpu0 wait; skip normal migration */
            if (!api.umc_migrate_async || !api.umc_migrate_wait) {
                fprintf(stderr, "FAIL: umc_migrate_async/wait not found in shim\n");
                return 1;
            }
            r = api.cuMemcpyHtoD_v2(d0, hsrc, 4194304);
            if (r != 0) { fprintf(stderr, "FAIL: roundtrip htod0=%d\n", r); return 1; }
            LARGE_INTEGER r0, r1, r2, r3, r4, r5;
            QueryPerformanceCounter(&r0);
            int slot_d = api.umc_migrate_async(0, 1, 4194304, 2);
            if (slot_d < 0) { fprintf(stderr, "FAIL: demote_async=%d\n", slot_d); return 1; }
            QueryPerformanceCounter(&r1);
            r = api.umc_migrate_wait(slot_d);
            QueryPerformanceCounter(&r2);
            if (r != 0) { fprintf(stderr, "FAIL: demote_wait=%d\n", r); return 1; }
            /* d0 was demoted to gpu1; clear limit and alloc fresh d0 on gpu0 */
            SetEnvironmentVariableA("UMC_VRAM_LIMIT_BYTES", "");
            api.cuMemAlloc_v2(&d0, 4194304);
            QueryPerformanceCounter(&r3);
            int slot_p = api.umc_migrate_async(1, 0, 4194304, 2);
            if (slot_p < 0) { fprintf(stderr, "FAIL: promote_async=%d\n", slot_p); return 1; }
            QueryPerformanceCounter(&r4);
            r = api.umc_migrate_wait(slot_p);
            QueryPerformanceCounter(&r5);
            if (r != 0) { fprintf(stderr, "FAIL: promote_wait=%d\n", r); return 1; }
            double demote_submit_ms  = qpc_ms(r0, r1);
            double demote_wait_ms    = qpc_ms(r1, r2);
            double promote_submit_ms = qpc_ms(r3, r4);
            double promote_wait_ms   = qpc_ms(r4, r5);
            double roundtrip_ms      = qpc_ms(r0, r5);
            printf("ROUNDTRIP demote_submit=%.3f demote_wait=%.3f promote_submit=%.3f promote_wait=%.3f roundtrip=%.3f ms\n",
                   demote_submit_ms, demote_wait_ms, promote_submit_ms, promote_wait_ms, roundtrip_ms);
        } else {
        /* migrate gpu1 -> gpu0 via shim async API */
        const char* smode = getenv("UMC_MIGRATE_MODE");
        mig_mode = smode ? atoi(smode) : 0;
        if (!api.umc_migrate_async || !api.umc_migrate_wait) {
            fprintf(stderr, "FAIL: umc_migrate_async/wait not found in shim\n");
            return 1;
        }
        LARGE_INTEGER tm, tw, tk;
        QueryPerformanceCounter(&tm);
        int slot0 = api.umc_migrate_async(1, 0, 4194304, mig_mode);
        if (slot0 < 0) { fprintf(stderr, "FAIL: umc_migrate_async=%d\n", slot0); return 1; }
        QueryPerformanceCounter(&tw);
        r = api.umc_migrate_wait(slot0);
        QueryPerformanceCounter(&th);
        if (r != 0) { fprintf(stderr, "FAIL: umc_migrate_wait=%d\n", r); return 1; }
        migrate_ms = qpc_ms(tm, tw);
        wait_ms = qpc_ms(tw, th);
        }

        /* real PTX kernel on gpu0 via nvcuda.dll */
        HMODULE h_real = LoadLibraryA("C:\\Windows\\System32\\nvcuda.dll");
        if (!h_real) { fprintf(stderr, "FAIL: load nvcuda.dll\n"); return 1; }

        typedef int (WINAPI *PFN_cuModuleLoadDataEx)(CUmodule*, const void*, unsigned, unsigned*, void*);
        typedef int (WINAPI *PFN_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
        typedef int (WINAPI *PFN_cuLaunchKernel)(CUfunction,
            unsigned, unsigned, unsigned,
            unsigned, unsigned, unsigned,
            unsigned, CUstream, void**, void**);
        typedef int (WINAPI *PFN_cuCtxSynchronize)(void);

        PFN_cuModuleLoadDataEx  pLoadDataEx  = (PFN_cuModuleLoadDataEx)  GetProcAddress(h_real, "cuModuleLoadDataEx");
        PFN_cuModuleGetFunction pGetFunc     = (PFN_cuModuleGetFunction) GetProcAddress(h_real, "cuModuleGetFunction");
        PFN_cuLaunchKernel      pLaunch      = (PFN_cuLaunchKernel)      GetProcAddress(h_real, "cuLaunchKernel");
        PFN_cuCtxSynchronize    pSync        = (PFN_cuCtxSynchronize)    GetProcAddress(h_real, "cuCtxSynchronize");
        if (!pLoadDataEx || !pGetFunc || !pLaunch) { fprintf(stderr, "FAIL: kernel exports\n"); FreeLibrary(h_real); return 1; }

        /* PTX: add1(ptr, n) — idx=ctaid.x*256+tid.x, if idx<n: load/add1/store */
        static const char ptx[] =
            ".version 6.0\n"
            ".target sm_70\n"
            ".address_size 64\n"
            ".visible .entry add1(\n"
            "  .param .u64 ptr,\n"
            "  .param .u32 n\n"
            ")\n"
            "{\n"
            "  .reg .u32 %r<5>;\n"
            "  .reg .u64 %rd<3>;\n"
            "  .reg .pred %p<2>;\n"
            "  ld.param.u64 %rd1, [ptr];\n"
            "  ld.param.u32 %r1, [n];\n"
            "  mov.u32 %r2, %ctaid.x;\n"
            "  mov.u32 %r3, %tid.x;\n"
            "  mad.lo.u32 %r2, %r2, 256, %r3;\n"
            "  setp.ge.u32 %p1, %r2, %r1;\n"
            "  @%p1 bra END;\n"
            "  mad.lo.u32 %r3, %r2, 4, 0;\n"
            "  cvta.to.global.u64 %rd1, %rd1;\n"
            "  cvt.u64.u32 %rd2, %r3;\n"
            "  add.u64 %rd1, %rd1, %rd2;\n"
            "  ld.global.u32 %r1, [%rd1];\n"
            "  add.u32 %r1, %r1, 1;\n"
            "  st.global.u32 [%rd1], %r1;\n"
            "END:\n"
            "  ret;\n"
            "}\n";

         CUmodule mod = NULL;
        static char jit_log[2048];
        memset(jit_log, 0, sizeof(jit_log));
        static unsigned jit_opts[2];
        static void* jit_vals[2];
        jit_opts[0] = 5;  /* CU_JIT_ERROR_LOG_BUFFER */
        jit_vals[0] = jit_log;
        jit_opts[1] = 6;  /* CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES */
        jit_vals[1] = (void*)2048;
        r = pLoadDataEx(&mod, ptx, 2, jit_opts, jit_vals);
        if (r != 0) {
            fprintf(stderr, "FAIL: cuModuleLoadDataEx=%d\n", r);
            if (jit_log[0]) fprintf(stderr, "JIT_LOG:\n%s\n", jit_log);
            FreeLibrary(h_real);
            return 1;
        }

        CUfunction func = NULL;
        r = pGetFunc(&func, mod, "add1");
        if (r != 0 || !func) { fprintf(stderr, "FAIL: cuModuleGetFunction=%d\n", r); FreeLibrary(h_real); return 1; }

        uint32_t n = 4194304/4;
        void* args[2] = { &d0, &n };

        r = pLaunch(func, 4096, 1, 1, 256, 1, 1, 0, (CUstream)0, args, NULL);
        if (r != 0) { fprintf(stderr, "FAIL: cuLaunchKernel=%d\n", r); FreeLibrary(h_real); return 1; }

        if (pSync) {
            r = pSync();
            if (r != 0) fprintf(stderr, "WARN: cuCtxSynchronize=%d\n", r);
        }
        QueryPerformanceCounter(&te);
        double kernel_ms = qpc_ms(th, te);

        uint32_t* hmid = (uint32_t*)malloc(4194304);
        if (!hmid) { fprintf(stderr, "FAIL: malloc hmid\n"); return 1; }
        r = api.cuMemcpyDtoH_v2(hmid, d0, 4194304);
        if (r != 0) { fprintf(stderr, "FAIL: kernel final dtoh=%d\n", r); return 1; }

        int exact_ok = 1;
        size_t mismatches = 0;
        for (size_t i = 0; i < 4194304/4; i++)
            if (hmid[i] != hsrc[i] + 1) { exact_ok = 0; mismatches++; if (mismatches <= 3) fprintf(stderr, "[dbg] i=%zu hmid=%u expected=%u\n", i, hmid[i], hsrc[i]+1); }
        fprintf(stderr, "[dbg] mismatches=%zu total=%zu\n", mismatches, 4194304/4);

        printf("mode=%d,migrate_ms=%.4f,wait_ms=%.4f,kernel_ms=%.4f,exact_ok=%d\n",
               mig_mode, migrate_ms, wait_ms, kernel_ms, exact_ok);

        api.cuMemFree_v2(d0);
        api.cuMemFree_v2(d1);
        free(hsrc); free(hmid);
        FreeLibrary(h_real);
        return exact_ok ? 0 : 1;
    }
    /* ---- end UMC_APP_KERNEL_TEST ---- */

    const size_t sizes[] = {65536, 1048576, 4194304};
    const int NS = 3;

    fprintf(stdout, "mode,size,phase,median_ms\n");

    int fail = 0;
    static const char* phases[] = {"alloc", "htod", "dtoh", "free", "verify_cpu"};

    for (int i = 0; i < NS; i++) {
        size_t sz = sizes[i];
        void *dptr = NULL;
        double sa[5], sh[5], sd[5], sf[5], sv[5];

        for (int rep = 0; rep < 5; rep++) {
            LARGE_INTEGER t0, t1;
            void* dp = NULL;
            QueryPerformanceCounter(&t0);
            r = api.cuMemAlloc_v2(&dp, sz);
            if (r != 0) { fprintf(stderr, "FAIL: cuMemAlloc_v2(%zu)=%d\n", sz, r); return 1; }
            QueryPerformanceCounter(&t1);
            sa[rep] = qpc_ms(t0, t1);
            r = api.cuMemFree_v2(dp);
            if (r != 0) { fprintf(stderr, "FAIL: cuMemFree_v2=%d\n", r); return 1; }
        }

        r = api.cuMemAlloc_v2(&dptr, sz);
        if (r != 0) { fprintf(stderr, "FAIL: cuMemAlloc_v2(%zu)=%d\n", sz, r); return 1; }
        unsigned char* hptr = (unsigned char*)malloc(sz);
        if (!hptr) { fprintf(stderr, "FAIL: malloc(%zu)\n", sz); return 1; }
        for (size_t j = 0; j < sz; j++) hptr[j] = (unsigned char)(j & 0xFF);

        for (int rep = 0; rep < 5; rep++) {
            LARGE_INTEGER t0, t1;
            QueryPerformanceCounter(&t0);
            r = api.cuMemcpyHtoD_v2(dptr, hptr, sz);
            if (r != 0) { fprintf(stderr, "FAIL: HtoD rep%d=%d\n", rep, r); return 1; }
            QueryPerformanceCounter(&t1);
            sh[rep] = qpc_ms(t0, t1);
        }

        for (int rep = 0; rep < 5; rep++) {
            LARGE_INTEGER t0, t1;
            memset(hptr, 0, sz);
            QueryPerformanceCounter(&t0);
            r = api.cuMemcpyDtoH_v2(hptr, dptr, sz);
            if (r != 0) { fprintf(stderr, "FAIL: DtoH rep%d=%d\n", rep, r); return 1; }
            QueryPerformanceCounter(&t1);
            sd[rep] = qpc_ms(t0, t1);
        }

        int checksum_ok = 1;
        for (int rep = 0; rep < 5; rep++) {
            LARGE_INTEGER t0, t1;
            QueryPerformanceCounter(&t0);
            int ok = 1;
            for (size_t j = 0; j < sz; j++)
                if (hptr[j] != (unsigned char)(j & 0xFF)) { ok = 0; break; }
            QueryPerformanceCounter(&t1);
            sv[rep] = qpc_ms(t0, t1);
            if (!ok) checksum_ok = 0;
        }

        LARGE_INTEGER f0, f1;
        QueryPerformanceCounter(&f0);
        r = api.cuMemFree_v2(dptr);
        if (r != 0) { fprintf(stderr, "FAIL: cuMemFree_v2=%d\n", r); return 1; }
        QueryPerformanceCounter(&f1);
        sf[0] = qpc_ms(f0, f1);

        double meds[] = {median5(sa), median5(sh), median5(sd), sf[0], median5(sv)};
        for (int p = 0; p < 5; p++)
            fprintf(stdout, "%d,%zu,%s,%.4f\n", i, sz, phases[p], meds[p]);
        if (!checksum_ok) fail = 1;
        free(hptr);
    }

    return fail ? 1 : 0;
}
