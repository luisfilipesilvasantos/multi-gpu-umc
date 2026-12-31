"""
teste_torch_alloc.py
Tests CUDAPluggableAllocator with umc_torch_alloc.dll.

Run:
    python -I teste_torch_alloc.py

Expects:
    proxy/cuda_shim/build/umc_torch_alloc.dll to exist.
"""

import os
import sys
import ctypes
import torch

DLL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "proxy", "cuda_shim", "build", "umc_torch_alloc.dll"
)

def check_dll():
    if not os.path.exists(DLL_PATH):
        print(f"[FAIL] DLL not found: {DLL_PATH}")
        print("       Run build_torch_alloc.bat first.")
        sys.exit(1)
    print(f"[PASS] DLL found: {DLL_PATH}")

def test_allocator():
    check_dll()

    if not torch.cuda.is_available():
        print("[FAIL] CUDA not available")
        sys.exit(1)

    print(f"[INFO] torch {torch.__version__}")

    # Register allocator BEFORE any CUDA context init (get_device_name
    # etc. would trigger context creation, locking the default allocator)
    try:
        alloc = torch.cuda.memory.CUDAPluggableAllocator(
            DLL_PATH, "alloc", "umc_free"
        )
        print("[PASS] CUDAPluggableAllocator constructed")
    except Exception as e:
        print(f"[FAIL] CUDAPluggableAllocator init failed: {e}")
        sys.exit(1)

    torch.cuda.memory.change_current_allocator(alloc)
    print("[PASS] change_current_allocator() succeeded")

    # Now safe to query devices (context already created by our allocator)
    print(f"[INFO] device_count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"[INFO] cuda:{i} -> {torch.cuda.get_device_name(i)}")

    # Allocate a 4 MiB tensor on cuda:0
    SIZE_4MIB = 4 * 1024 * 1024  # 4194304 bytes
    DEVICE = 0

    try:
        t = torch.empty(SIZE_4MIB, device=f"cuda:{DEVICE}", dtype=torch.uint8)
        print(f"[PASS] Allocated 4 MiB tensor on cuda:{DEVICE}")
        print(f"[INFO] tensor.shape={t.shape}, dtype={t.dtype}")
        print(f"[INFO] tensor.device={t.device}")
    except Exception as e:
        print(f"[FAIL] Tensor allocation failed: {e}")
        sys.exit(1)

    # Verify size
    actual_bytes = t.numel() * t.element_size()
    if actual_bytes != SIZE_4MIB:
        print(f"[FAIL] Size mismatch: expected {SIZE_4MIB}, got {actual_bytes}")
        sys.exit(1)
    print(f"[PASS] Size exact: {actual_bytes} bytes == 4 MiB")

    # Free and verify
    del t
    torch.cuda.empty_cache()
    print("[PASS] empty_cache() called")

    # Try to get DLL stats via ctypes (diagnostics export)
    try:
        lib = ctypes.CDLL(DLL_PATH)
        lib.umc_alloc_stats.restype = None
        lib.umc_alloc_stats.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.umc_alloc_get_error_count.restype = ctypes.c_int

        alloc_count = ctypes.c_int64()
        free_count = ctypes.c_int64()
        alloc_bytes = ctypes.c_int64()
        sync_count = ctypes.c_int64()
        error_count = ctypes.c_int64()

        lib.umc_alloc_stats(
            ctypes.byref(alloc_count),
            ctypes.byref(free_count),
            ctypes.byref(alloc_bytes),
            ctypes.byref(sync_count),
            ctypes.byref(error_count),
        )
        err = lib.umc_alloc_get_error_count()

        print(f"[INFO] DLL stats: alloc={alloc_count.value}, free={free_count.value},")
        print(f"       bytes={alloc_bytes.value}, sync={sync_count.value}, errors={err}")

        if err != 0:
            print(f"[FAIL] DLL reported {err} CUDA errors")
            sys.exit(1)
        print("[PASS] No CUDA errors from DLL")

    except Exception as e:
        print(f"[WARN] Could not read DLL stats: {e}")
        print("       (DLL may not export diagnostics functions)")

    print()
    print("=== ALL CHECKS PASSED ===")
    sys.exit(0)


if __name__ == "__main__":
    test_allocator()