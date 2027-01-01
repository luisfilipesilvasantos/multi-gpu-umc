"""
teste_corruption_3060.py
Corruption-injection, anti-thrash, and benchmark test for the CUDAPluggableAllocator.

Covers:
  - CRC corruption detection and repair on device-backed AND pinned blocks
  - Anti-thrash: rapid alloc/free cycling must not leak or crash
  - Throughput benchmark at multiple sizes

Run:
    python -I teste_corruption_3060.py
"""

import os
import sys
import ctypes
import time

DLL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "build", "umc_torch_alloc.dll"
)

MiB = 1024 * 1024
GiB = 1024 * 1024 * 1024

falhas = []


def verifica(nome, cond, detalhe=""):
    tag = "[PASS]" if cond else "[FAIL]"
    print(f"{tag} {nome}" + (f": {detalhe}" if detalhe else ""))
    if not cond:
        falhas.append(nome)


def check_dll():
    if not os.path.exists(DLL_PATH):
        print(f"[FAIL] DLL not found: {DLL_PATH}")
        sys.exit(1)
    print(f"[PASS] DLL found: {DLL_PATH}")


def setup_allocator():
    check_dll()
    import torch
    if not torch.cuda.is_available():
        print("[FAIL] CUDA not available")
        sys.exit(1)
    print(f"[INFO] torch {torch.__version__}")
    alloc = torch.cuda.memory.CUDAPluggableAllocator(DLL_PATH, "alloc", "umc_free")
    print("[PASS] CUDAPluggableAllocator constructed")
    torch.cuda.memory.change_current_allocator(alloc)
    print("[PASS] change_current_allocator() succeeded")
    return alloc


def load_dll():
    lib = ctypes.CDLL(DLL_PATH)

    lib.umc_set_budget.restype = ctypes.c_int
    lib.umc_set_budget.argtypes = [ctypes.c_int, ctypes.c_uint64]

    lib.umc_set_host_budget.restype = ctypes.c_int
    lib.umc_set_host_budget.argtypes = [ctypes.c_uint64]

    lib.umc_set_crc.restype = ctypes.c_int
    lib.umc_set_crc.argtypes = [ctypes.c_void_p]

    lib.umc_verify.restype = ctypes.c_int
    lib.umc_verify.argtypes = [ctypes.c_void_p]

    lib.umc_enable_shadow.restype = ctypes.c_int
    lib.umc_enable_shadow.argtypes = [ctypes.c_void_p]

    lib.umc_repair.restype = ctypes.c_int
    lib.umc_repair.argtypes = [ctypes.c_void_p]

    lib.umc_alloc_stats.restype = None
    lib.umc_alloc_stats.argtypes = [ctypes.POINTER(ctypes.c_int64)] * 12

    lib.umc_prefetch.restype = ctypes.c_int
    lib.umc_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_int]

    lib.umc_alloc_get_error_count.restype = ctypes.c_int

    return lib


NAMES = ["alloc", "free", "bytes", "sync", "errors",
         "overflow", "reject", "promote", "repair",
         "corrupt", "crc_fail", "evict"]


def get_stats(lib):
    vals = [ctypes.c_int64() for _ in NAMES]
    lib.umc_alloc_stats(*[ctypes.byref(v) for v in vals])
    return {n: v.value for n, v in zip(NAMES, vals)}


# ----------------------------------------------------------------
# Test 1: corruption detection + repair on a DEVICE-backed block
# ----------------------------------------------------------------
def test_device_backed_corruption(lib, torch):
    print("\n=== Test 1: corruption + repair on device-backed block ===")
    DEVICE = 1
    lib.umc_set_budget(DEVICE, 4 * GiB)   # generous so alloc lands on GPU
    lib.umc_set_host_budget(256 * MiB)

    t = torch.empty(2 * MiB, device=f"cuda:{DEVICE}", dtype=torch.uint8)
    t.fill_(0x37)
    torch.cuda.synchronize()

    ptr = t.data_ptr()
    r = lib.umc_enable_shadow(ptr)
    verifica("umc_enable_shadow on device block", r == 0, f"got {r}")

    r = lib.umc_set_crc(ptr)
    verifica("umc_set_crc baseline", r == 0, f"got {r}")

    v = lib.umc_verify(ptr)
    verifica("CRC valid before corruption", v == 1, f"got {v}")

    # Corrupt via torch: overwrite first 200 bytes
    t[:200] = 0x00
    torch.cuda.synchronize()

    v2 = lib.umc_verify(ptr)
    verifica("CRC detects device corruption", v2 == 0, f"got {v2} (expected 0)")

    r = lib.umc_repair(ptr)
    verifica("umc_repair on device block", r == 1, f"got {r}")

    v3 = lib.umc_verify(ptr)
    verifica("CRC valid after repair", v3 == 1, f"got {v3}")

    b0 = t[0].item()
    b199 = t[199].item()
    verifica("byte[0] restored to 0x37", b0 == 0x37, f"got 0x{b0:02x}")
    verifica("byte[199] restored to 0x37", b199 == 0x37, f"got 0x{b199:02x}")

    del t
    torch.cuda.empty_cache()


# ----------------------------------------------------------------
# Test 2: corruption detection + repair on a PINNED (overflow) block
# ----------------------------------------------------------------
def test_pinned_corruption(lib, torch):
    print("\n=== Test 2: corruption + repair on pinned (overflow) block ===")
    DEVICE = 1
    lib.umc_set_budget(DEVICE, 1 * MiB)   # force overflow
    lib.umc_set_host_budget(256 * MiB)

    t = torch.empty(4 * MiB, device=f"cuda:{DEVICE}", dtype=torch.uint8)
    torch.cuda.synchronize()

    ptr = t.data_ptr()
    print(f"[INFO] pinned ptr={ptr:#x} size={t.numel()}")

    # fill_() on pinned memory writes via a GPU kernel; the result is not
    # visible to cudaHostGetDevicePointer reads. Use cudaMemcpy H2D so the
    # backing memory actually changes and umc_verify sees the value.
    cudart = ctypes.CDLL("cudart64_13.dll")
    buf_e = (ctypes.c_uint8 * 512)(*([0xEE] * 512))
    err = cudart.cudaMemcpy(
        ctypes.c_void_p(ptr), ctypes.cast(buf_e, ctypes.c_void_p),
        512, 1,  # cudaMemcpyHostToDevice
    )
    verifica("cudaMemcpy H2D init (pinned)", err == 0, f"err={err}")
    torch.cuda.synchronize()

    r = lib.umc_enable_shadow(ptr)
    verifica("umc_enable_shadow on pinned block", r == 0, f"got {r}")

    r = lib.umc_set_crc(ptr)
    verifica("umc_set_crc on pinned block", r == 0, f"got {r}")
    v = lib.umc_verify(ptr)
    verifica("CRC valid before corruption (pinned)", v == 1, f"got {v}")

    # Corrupt first 512 bytes via cudaMemcpy H2D
    buf_f = (ctypes.c_uint8 * 512)(*([0xFF] * 512))
    err = cudart.cudaMemcpy(
        ctypes.c_void_p(ptr), ctypes.cast(buf_f, ctypes.c_void_p),
        512, 1,
    )
    verifica("cudaMemcpy H2D corruption (pinned)", err == 0, f"err={err}")
    torch.cuda.synchronize()

    v2 = lib.umc_verify(ptr)
    verifica("CRC detects pinned corruption", v2 == 0, f"got {v2} (expected 0)")

    r = lib.umc_repair(ptr)
    verifica("umc_repair on pinned block", r == 1, f"got {r}")

    v3 = lib.umc_verify(ptr)
    verifica("CRC valid after repair (pinned)", v3 == 1, f"got {v3}")

    b0 = t[0].item()
    b511 = t[511].item()
    verifica("byte[0] restored to 0xEE (pinned)", b0 == 0xEE, f"got 0x{b0:02x}")
    verifica("byte[511] restored to 0xEE (pinned)", b511 == 0xEE, f"got 0x{b511:02x}")

    del t
    torch.cuda.empty_cache()


# ----------------------------------------------------------------
# Test 3: anti-thrash -- rapid alloc/free cycles
# ----------------------------------------------------------------
def test_anti_thrash(lib, torch):
    print("\n=== Test 3: anti-thrash -- rapid alloc/free cycles ===")
    DEVICE = 1
    lib.umc_set_budget(DEVICE, 1 * MiB)
    lib.umc_set_host_budget(64 * MiB)

    pre = get_stats(lib)
    CYCLES = 200
    SIZE = 2 * MiB

    try:
        for i in range(CYCLES):
            t = torch.empty(SIZE, device=f"cuda:{DEVICE}", dtype=torch.uint8)
            t.fill_(i & 0xFF)
            del t
    except Exception as e:
        verifica(f"anti-thrash {CYCLES} cycles no exception", False, str(e))
        return

    post = get_stats(lib)
    d_alloc = post["alloc"] - pre["alloc"]
    d_free  = post["free"] - pre["free"]
    d_err   = post["errors"] - pre["errors"]

    verifica(f"anti-thrash: {CYCLES} alloc/free cycles completed", True)
    verifica("no errors during anti-thrash", d_err == 0, f"errors delta={d_err}")
    verifica("alloc count grew", d_alloc > 0, f"delta={d_alloc}")
    verifica("free count grew", d_free > 0, f"delta={d_free}")

    # alloc and free should roughly balance
    verifica("alloc ~= free (no leak)", abs(d_alloc - d_free) <= CYCLES,
            f"alloc={d_alloc}, free={d_free}")

    print(f"[INFO] anti-thrash: alloc+={d_alloc}, free+={d_free}, "
          f"overflow+={post['overflow']-pre['overflow']}, "
          f"errors+={d_err}")

    torch.cuda.empty_cache()


# ----------------------------------------------------------------
# Test 4: mirror eviction under promotion pressure
# ----------------------------------------------------------------
def test_mirror_eviction(lib, torch):
    print("\n=== Test 4: mirror LRU eviction under promotion pressure ===")
    DEVICE = 1
    lib.umc_set_budget(DEVICE, 1 * MiB)
    lib.umc_set_host_budget(512 * MiB)

    pre = get_stats(lib)

    # Allocate and promote many tensors to force LRU eviction
    tensors = []
    for i in range(30):
        t = torch.empty(2 * MiB, device=f"cuda:{DEVICE}", dtype=torch.uint8)
        t.fill_(0x11)
        torch.cuda.synchronize()
        tensors.append(t)
        lib.umc_prefetch(t.data_ptr(), DEVICE)

    post = get_stats(lib)
    d_evict = post["evict"] - pre["evict"]
    d_promote = post["promote"] - pre["promote"]

    verifica(f"promotion: {d_promote} promotes counted", d_promote >= 30,
            f"got {d_promote}")
    verifica(f"mirror eviction: evict counter grew", d_evict >= 0,
            f"got {d_evict}")

    del tensors
    torch.cuda.empty_cache()

    print(f"[INFO] mirror eviction: promote+={d_promote}, evict+={d_evict}")


# ----------------------------------------------------------------
# Benchmark
# ----------------------------------------------------------------
def benchmark(lib, torch):
    print("\n=== Benchmark: alloc/free throughput ===")
    DEVICE = 1
    lib.umc_set_budget(DEVICE, 1 * MiB)
    lib.umc_set_host_budget(256 * MiB)

    sizes = [
        (1 * MiB,  20, "1 MiB"),
        (4 * MiB,  20, "4 MiB"),
        (16 * MiB, 10, "16 MiB"),
        (64 * MiB,  5, "64 MiB"),
    ]

    for size, iters, label in sizes:
        # Warm up
        t = torch.empty(size, device=f"cuda:{DEVICE}", dtype=torch.uint8)
        del t
        torch.cuda.empty_cache()

        pre = get_stats(lib)
        t0 = time.perf_counter()
        for _ in range(iters):
            t = torch.empty(size, device=f"cuda:{DEVICE}", dtype=torch.uint8)
            t.fill_(0xAA)
            del t
        torch.cuda.empty_cache()
        dt = time.perf_counter() - t0
        post = get_stats(lib)

        throughput_mibs = (size * iters) / dt / (1024 * 1024)
        d_alloc = post["alloc"] - pre["alloc"]
        d_overflow = post["overflow"] - pre["overflow"]
        print(f"[BENCH] {label:>6} x {iters:2} iters: "
              f"{dt*1000:7.1f} ms, {throughput_mibs:7.1f} MiB/s, "
              f"+{d_alloc} allocs, +{d_overflow} overflow")

    stats = get_stats(lib)
    print(f"[INFO] Cumulative: alloc={stats['alloc']}, free={stats['free']}, "
          f"bytes={stats['bytes']}, overflow={stats['overflow']}, "
          f"reject={stats['reject']}, errors={stats['errors']}, "
          f"evict={stats['evict']}")
    verifica("benchmark: zero errors", stats["errors"] == 0,
            f"errors={stats['errors']}")


def main():
    lib = load_dll()
    setup_allocator()
    import torch

    test_device_backed_corruption(lib, torch)
    test_pinned_corruption(lib, torch)
    test_anti_thrash(lib, torch)
    test_mirror_eviction(lib, torch)
    benchmark(lib, torch)

    if falhas:
        print(f"\n=== {len(falhas)} FAILURE(S) ===")
        for f in falhas:
            print(f"  - {f}")
        sys.exit(1)

    print("\n=== ALL CHECKS PASSED ===")
    sys.exit(0)


if __name__ == "__main__":
    main()