"""
teste_pool_multi_gpu.py
Multi-GPU load harness: calibration, concurrent load, dynamic placement,
CRC verification, leak checks.

Risk Category 2: isolated process, real GPUs, no system/driver effects.
"""

import ctypes
import hashlib
import os
import time
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

DLL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "build", "umc_torch_alloc.dll"
)

MiB = 1024 * 1024

falhas = []


def verifica(nome, cond, detalhe=""):
    tag = "[PASS]" if cond else "[FAIL]"
    print(f"{tag} {nome}" + (f": {detalhe}" if detalhe else ""))
    if not cond:
        falhas.append(nome)


# ----------------------------------------------------------------
# DLL helpers
# ----------------------------------------------------------------
NAMES = ["alloc", "free", "bytes", "sync", "errors",
         "overflow", "reject", "promote", "repair",
         "corrupt", "crc_fail", "evict"]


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
    return lib


def get_stats(lib):
    vals = [ctypes.c_int64() for _ in NAMES]
    lib.umc_alloc_stats(*[ctypes.byref(v) for v in vals])
    return {n: v.value for n, v in zip(NAMES, vals)}


# ----------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------
def calibrate_device(device, sizes_mib=(1, 4, 16), reps=5):
    """Measure H2D bandwidth (MiB/s) and latency (ms) for a device."""
    import torch
    results = {}
    for size_mib in sizes_mib:
        nbytes = size_mib * MiB
        # allocate host buffer
        host = torch.empty(nbytes, dtype=torch.uint8, device="cpu")
        host.fill_(0x42)
        torch.cuda.synchronize()

        # measure H2D (host -> device)
        dev = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{device}")
        times = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dev.copy_(host, non_blocking=False)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)  # ms

        mean_ms = sum(times) / len(times)
        bw_mibs = size_mib / (mean_ms / 1000) if mean_ms > 0 else 0
        results[size_mib] = {"mean_ms": mean_ms, "bw_mibs": bw_mibs}
        print(f"  cuda:{device} {size_mib:>2} MiB H2D: "
              f"mean={mean_ms:.2f} ms, bw={bw_mibs:.1f} MiB/s")

    # aggregate bandwidth from largest measurement
    agg = max(r["bw_mibs"] for r in results.values())
    return agg, results


# ----------------------------------------------------------------
# Load phases
# ----------------------------------------------------------------
def phase_concurrent_load(lib, torch, device0, device1, budget0_mib,
                           budget1_mib, host_budget_mib):
    """Allocate tensors on both devices, verify placement and CRC."""
    print("\n=== Phase: concurrent load on both devices ===")
    lib.umc_set_budget(device0, budget0_mib * MiB)
    lib.umc_set_budget(device1, budget1_mib * MiB)
    lib.umc_set_host_budget(host_budget_mib * MiB)

    print(f"[INFO] budgets: gpu{device0}={budget0_mib} MiB, "
          f"gpu{device1}={budget1_mib} MiB, host={host_budget_mib} MiB")

    pre = get_stats(lib)

    # allocate tensors: half on each device
    allocated = []
    crc_pointers = []
    fill_val = 0xCD
    for i in range(8):
        dev = i % 2
        nbytes = (i + 1) * 1024  # 1KiB .. 8KiB
        t = torch.empty(nbytes, device=f"cuda:{device0 if dev == 0 else device1}",
                        dtype=torch.uint8)
        t.fill_(fill_val)
        allocated.append((t, nbytes, dev))
        ptr = t.data_ptr()
        r = lib.umc_enable_shadow(ptr)
        if r == 0:
            crc_pointers.append((ptr, nbytes, fill_val))

    torch.cuda.synchronize()
    print(f"[INFO] allocated {len(allocated)} tensors, "
          f"shadow enabled on {len(crc_pointers)}")

    post = get_stats(lib)
    d_alloc = post["alloc"] - pre["alloc"]
    d_err = post["errors"] - pre["errors"]
    print(f"[INFO] stats delta: alloc+={d_alloc}, errors+={d_err}")

    verifica("concurrent load: errors == 0", d_err == 0, f"errors+={d_err}")
    verifica("concurrent load: alloc increased", d_alloc >= len(allocated),
              f"alloc delta={d_alloc}, tensors={len(allocated)}")

    return allocated, crc_pointers


def phase_calibration_rebalance(lib, torch, device0, device1,
                                  bw0, bw1, total_mb):
    """Use calibration to decide placement, then place and verify."""
    print("\n=== Phase: calibration-driven placement ===")

    # faster device gets WEIGHT tensors
    if bw0 >= bw1:
        fast, slow = device0, device1
        fast_name, slow_name = f"cuda:{device0}", f"cuda:{device1}"
    else:
        fast, slow = device1, device0
        fast_name, slow_name = f"cuda:{device1}", f"cuda:{device0}"

    ratio = bw0 / bw1 if bw1 > 0 else 1.0
    print(f"[INFO] bandwidth: gpu{device0}={bw0:.1f}, gpu{device1}={bw1:.1f} MiB/s")
    print(f"[INFO] ratio={ratio:.2f}; fast={fast_name}")

    # place: 70% on fast, 30% on slow (or proportional to bandwidth)
    fast_pct = 0.5 + 0.5 * (ratio / (1 + ratio)) if ratio > 0 else 0.5
    fast_mb = total_mb * fast_pct
    slow_mb = total_mb - fast_mb

    print(f"[INFO] placement: fast={fast_mb:.1f} MiB ({fast_pct*100:.0f}%), "
          f"slow={slow_mb:.1f} MiB ({(1-fast_pct)*100:.0f}%)")

    # allocate a chunk on each device per placement
    chunk = 256 * MiB
    placed = 0
    placed_fast = 0.0
    placed_slow = 0.0
    tensors = []
    while placed < total_mb * MiB:
        if placed_fast < fast_mb:
            alloc_sz = min(chunk, int(fast_mb * MiB - placed_fast))
            if alloc_sz <= 0:
                break
            t = torch.empty(alloc_sz, device=fast_name, dtype=torch.uint8)
            t.fill_(0xBB)
            tensors.append((t, alloc_sz, fast))
            placed_fast += alloc_sz
            placed += alloc_sz
        elif placed_slow < slow_mb:
            alloc_sz = min(chunk, int(slow_mb * MiB - placed_slow))
            if alloc_sz <= 0:
                break
            t = torch.empty(alloc_sz, device=slow_name, dtype=torch.uint8)
            t.fill_(0xCC)
            tensors.append((t, alloc_sz, slow))
            placed_slow += alloc_sz
            placed += alloc_sz
        else:
            break

    torch.cuda.synchronize()
    print(f"[INFO] placed {len(tensors)} tensors: "
          f"fast={placed_fast/MiB:.1f} MiB, slow={placed_slow/MiB:.1f} MiB")

    verifica("calibration placement: fast+tensors > 0", len(tensors) > 0)
    verifica("calibration placement: fast allocated", placed_fast > 0)
    verifica("calibration placement: slow allocated", placed_slow > 0)

    return tensors


def phase_crc_check(lib, torch, tensors):
    """Enable shadow+CRC on placed tensors, corrupt, detect, repair, verify."""
    print("\n=== Phase: CRC corruption + repair on placed tensors ===")
    tested = 0
    for t, nbytes, dev in tensors[:4]:  # test first 4 tensors
        ptr = t.data_ptr()
        r = lib.umc_enable_shadow(ptr)
        if r != 0:
            print(f"[WARN] enable_shadow failed on ptr={ptr:#x} (r={r})")
            continue
        r = lib.umc_set_crc(ptr)
        if r != 0:
            print(f"[WARN] set_crc failed on ptr={ptr:#x} (r={r})")
            continue

        v = lib.umc_verify(ptr)
        verifica(f"CRC valid before corruption (tensor {tested})", v == 1)

        # corrupt 128 bytes via cudaMemcpy H2D
        cudart = ctypes.CDLL("cudart64_13.dll")
        corrupt_buf = (ctypes.c_uint8 * 128)(*([0xFF] * 128))
        err = cudart.cudaMemcpy(
            ctypes.c_void_p(ptr),
            ctypes.cast(corrupt_buf, ctypes.c_void_p),
            128, 1,  # cudaMemcpyHostToDevice
        )
        torch.cuda.synchronize()
        verifica(f"cudaMemcpy corruption ok (tensor {tested})", err == 0)

        v2 = lib.umc_verify(ptr)
        verifica(f"CRC detects corruption (tensor {tested})", v2 == 0)

        r = lib.umc_repair(ptr)
        verifica(f"umc_repair (tensor {tested})", r == 1)

        v3 = lib.umc_verify(ptr)
        verifica(f"CRC valid after repair (tensor {tested})", v3 == 1)

        tested += 1

    verifica("CRC: at least 1 tensor tested", tested > 0)
    return tested


def phase_free_and_verify(lib, torch, tensors):
    """Free all tensors, check no leaks."""
    print("\n=== Phase: free all, verify no leaks ===")
    del tensors
    torch.cuda.empty_cache()

    post = get_stats(lib)
    print(f"[INFO] final stats: alloc={post['alloc']}, free={post['free']}, "
          f"errors={post['errors']}, overflow={post['overflow']}, "
          f"reject={post['reject']}")

    verifica("final: errors == 0", post["errors"] == 0,
              f"errors={post['errors']}")
    verifica("final: alloc ~= free (no leak)",
              abs(post["alloc"] - post["free"]) <= 8,
              f"alloc={post['alloc']}, free={post['free']}, "
              f"delta={post['alloc'] - post['free']}")


# ----------------------------------------------------------------
# Main
# ----------------------------------------------------------------
def main():
    print("=" * 60)
    print("teste_pool_multi_gpu.py — Multi-GPU load + calibration harness")
    print("=" * 60)

    import torch

    # setup allocator FIRST, before any CUDA operations
    print("\n=== Setup: CUDAPluggableAllocator ===")
    alloc = torch.cuda.memory.CUDAPluggableAllocator(
        DLL_PATH, "alloc", "umc_free")
    torch.cuda.memory.change_current_allocator(alloc)
    print("[PASS] change_current_allocator() succeeded")

    if not torch.cuda.is_available():
        print("[FAIL] CUDA not available")
        sys.exit(1)

    ndev = torch.cuda.device_count()
    print(f"[INFO] torch {torch.__version__}, device_count={ndev}")
    if ndev < 2:
        print("[FAIL] need >= 2 devices")
        sys.exit(1)

    device0 = 0  # RTX 5060 Ti
    device1 = 1  # RTX 3060
    name0 = torch.cuda.get_device_name(device0)
    name1 = torch.cuda.get_device_name(device1)
    print(f"[INFO] cuda:{device0} = {name0}")
    print(f"[INFO] cuda:{device1} = {name1}")

    lib = load_dll()

    # ---- Step 1: calibration ----
    print("\n=== Phase: calibration (H2D bandwidth) ===")
    bw0, cal0 = calibrate_device(device0, sizes_mib=(1, 4), reps=3)
    bw1, cal1 = calibrate_device(device1, sizes_mib=(1, 4), reps=3)

    verifica("calibration: gpu0 bandwidth > 0", bw0 > 0, f"bw={bw0:.1f} MiB/s")
    verifica("calibration: gpu1 bandwidth > 0", bw1 > 0, f"bw={bw1:.1f} MiB/s")

    # ---- Step 2: concurrent load ----
    # budgets: small enough to force overflow/host-tier usage
    budget0_mib = 512
    budget1_mib = 256
    host_budget_mib = 256

    allocated, crc_ptrs = phase_concurrent_load(
        lib, torch, device0, device1, budget0_mib, budget1_mib, host_budget_mib)

    # ---- Step 3: calibration-driven placement ----
    total_mb = 128  # total MiB to place
    placed_tensors = phase_calibration_rebalance(
        lib, torch, device0, device1, bw0, bw1, total_mb)

    # ---- cleanup concurrent load tensors (before free-verify) ----
    del allocated
    torch.cuda.empty_cache()

    # ---- Step 4: CRC check on placed tensors ----
    tested = phase_crc_check(lib, torch, placed_tensors)

    # ---- Step 5: free and verify ----
    phase_free_and_verify(lib, torch, placed_tensors)

    # final stats
    final = get_stats(lib)
    print(f"\n[INFO] FINAL stats: {final}")
    verifica("final cumulative: errors == 0", final["errors"] == 0)
    verifica("final cumulative: no leak (|alloc-free|<=8)",
              abs(final["alloc"] - final["free"]) <= 8,
              f"alloc={final['alloc']}, free={final['free']}")

    if falhas:
        print(f"\n=== {len(falhas)} FAILURE(S) ===")
        for f in falhas:
            print(f"  - {f}")
        sys.exit(1)

    print("\n=== ALL CHECKS PASSED ===")
    sys.exit(0)


if __name__ == "__main__":
    main()