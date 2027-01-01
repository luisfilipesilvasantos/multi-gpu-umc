"""
teste_app_controlada.py
Controlled end-to-end proof: content detection -> header-only placement
plan -> UMC-path allocation -> CRC corruption detect/repair -> checksum
equality -> free-all with no leaks.

Reuses:
  - fixture builder pattern from teste_model_fmt.py
  - allocator/ctypes pattern from teste_corruption_3060.py
  - umc_model_fmt.detect + umc_model_loader.load_plan from src/

Run:
    C:\\Users\\luisf\\scoop\\apps\\python\\current\\python.exe -I teste_app_controlada.py
"""

import ctypes
import json
import os
import struct
import tempfile
import hashlib
import shutil

import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import umc_model_fmt as fmt
import umc_model_loader as loader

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
# Realistic transformer-like fixture
# ----------------------------------------------------------------
REAL_TENSORS = [
    # name, dtype, shape
    ("model.layers.0.self_attn.q_proj.weight",   "F16", [2048, 2048]),
    ("model.layers.0.self_attn.k_proj.weight",   "F16", [2048, 512]),
    ("model.layers.0.self_attn.v_proj.weight",   "F16", [2048, 512]),
    ("model.layers.0.mlp.up_proj.weight",        "F16", [2048, 6144]),
    ("model.layers.0.mlp.down_proj.weight",      "F16", [6144, 2048]),
    ("model.layers.1.self_attn.q_proj.weight",   "F16", [2048, 2048]),
    ("model.layers.1.self_attn.k_proj.weight",   "F16", [2048, 512]),
    ("model.layers.1.mlp.up_proj.weight",        "F16", [2048, 6144]),
    ("model.layers.1.mlp.down_proj.weight",      "F16", [6144, 2048]),
    ("model.norm.weight",                        "F32", [2048]),
    ("lm_head.weight",                           "F16", [32000, 2048]),
]


def _make_safetensors(tmpdir, name="umc_fixture.safetensors"):
    # Keep the fixture well under fmt.MAX_HEADER_BYTES (16 MiB): _open_checked
    # size-checks the whole file before any probe reads it.
    tensors = {}
    offset = 0
    for tname, dtype, shape in REAL_TENSORS:
        small = [max(1, d // 64) for d in shape]
        prod = 1
        for d in small:
            prod *= d
        nbytes = {"F16": 2, "F32": 4}.get(dtype, 4) * prod
        tensors[tname] = {
            "dtype": dtype,
            "shape": small,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header = dict(tensors)
    header["__metadata__"] = {"format": "safetensors", "name": "umc_fixture"}
    raw = json.dumps(header).encode("utf-8")
    pad = (8 - len(raw) % 8) % 8
    raw_padded = raw + b" " * pad

    path = os.path.join(tmpdir, name)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw_padded)))
        f.write(raw_padded)
        f.write(b"\x00" * offset)  # placeholder data region
    return path


# ----------------------------------------------------------------
# DLL helpers (same pattern as teste_corruption_3060.py)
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
# Steps
# ----------------------------------------------------------------
def step1_detect_and_plan(tmpdir):
    print("\n=== Step 1: content detection + header-only load_plan ===")
    path = _make_safetensors(tmpdir)
    size = os.path.getsize(path)
    print(f"[INFO] fixture: {path}")
    print(f"[INFO] fixture size: {size} bytes")

    r = fmt.detect(path)
    verifica("detect: format == SAFETENSORS",
              r.format == fmt.ModelFormat.SAFETENSORS, f"got {r.format!r}")
    verifica("detect: header_ok", r.header_ok is True)
    verifica("detect: n_tensors == 11",
              r.meta.get("n_tensors") == 11, f"got {r.meta.get('n_tensors')}")
    verifica("detect: F16 present in dtypes", "F16" in r.meta.get("dtypes", []))
    verifica("detect: F32 present in dtypes", "F32" in r.meta.get("dtypes", []))

    caps = {"gpu0": 15900, "gpu1": 12000, "ram": 8192}
    plan = loader.load_plan(path, caps)
    print(f"[INFO] total_mb: {plan['total_mb']}")
    print(f"[INFO] n_tensors: {plan['n_tensors']}")
    print(f"[INFO] used_by_tier: {plan['used_by_tier']}")

    verifica("load_plan: n_tensors == 11", plan["n_tensors"] == 11)
    verifica("load_plan: total_mb > 0", plan["total_mb"] > 0)

    tiers_used = set(t["tier"] for t in plan["plan"])
    verifica("load_plan: at least one tier used", len(tiers_used) >= 1,
              f"tiers={tiers_used}")

    kv_like = [t for t in plan["plan"]
               if "kv" in t["name"].lower() or "cache" in t["name"].lower()]
    # none of our fixtures are kv-named; check no false positives
    verifica("load_plan: no KV_CACHE false positives",
              all(t["class"] != "KV_CACHE" for t in plan["plan"]
                  if "kv" not in t["name"].lower() and "cache" not in t["name"].lower()))

    # print placement table
    print("\nPlacement table:")
    print(f"  {'tier':<8} {'class':<16} {'dtype':<6} {'size_mb':>10}  name")
    for t in plan["plan"]:
        print(f"  {t['tier']:<8} {t['class']:<16} {t['dtype']:<6} "
              f"{t['size_mb']:>10.2f}  {t['name']}")

    return path, plan


def step2_allocate_and_corrupt(lib, torch, plan):
    print("\n=== Step 2: UMC-path allocation + controlled CRC corruption ===")
    DEVICE = 1  # RTX 3060 (cuda:1 in PyTorch index space)
    lib.umc_set_budget(DEVICE, 2 * MiB)   # small budget: forces overflow path
    lib.umc_set_host_budget(256 * MiB)

    import torch as _t
    allocated = []
    original_bytes = {}
    target_ptr = None
    target_tensor = None

    # Allocate one tensor per plan entry (uint8 for simplicity of byte checks)
    for t in plan["plan"]:
        nbytes = int(t["size_mb"] * MiB)
        if nbytes < 1024:
            nbytes = 1024  # minimum meaningful size
        t_torch = _t.empty(nbytes, device=f"cuda:{DEVICE}", dtype=_t.uint8)
        fill_val = 0xAB if nbytes <= 1024 else 0xCD
        t_torch.fill_(fill_val)
        torch.cuda.synchronize()
        ptr = t_torch.data_ptr()
        allocated.append(t_torch)
        original_bytes[ptr] = (fill_val, nbytes)
        if t["class"] == "WEIGHT" and nbytes <= 1024 and target_ptr is None:
            target_ptr = ptr
            target_tensor = t_torch

    verifica("allocated: at least one tensor", len(allocated) > 0)
    print(f"[INFO] allocated {len(allocated)} tensors, target_ptr={target_ptr:#x}")

    pre = get_stats(lib)

    r = lib.umc_enable_shadow(target_ptr)
    verifica("umc_enable_shadow on target block", r == 0, f"got {r}")

    r = lib.umc_set_crc(target_ptr)
    verifica("umc_set_crc baseline", r == 0, f"got {r}")

    v = lib.umc_verify(target_ptr)
    verifica("CRC valid before corruption", v == 1, f"got {v}")

    # Corrupt first 256 bytes
    fill_val, nbytes = original_bytes[target_ptr]
    corrupt_buf = (ctypes.c_uint8 * 256)(*([0xFF] * 256))
    cudart = ctypes.CDLL("cudart64_13.dll")
    err = cudart.cudaMemcpy(
        ctypes.c_void_p(target_ptr), ctypes.cast(corrupt_buf, ctypes.c_void_p),
        256, 1,  # cudaMemcpyHostToDevice
    )
    verifica("cudaMemcpy H2D corruption", err == 0, f"err={err}")
    torch.cuda.synchronize()

    v2 = lib.umc_verify(target_ptr)
    verifica("CRC detects corruption", v2 == 0, f"got {v2} (expected 0)")

    r = lib.umc_repair(target_ptr)
    verifica("umc_repair", r == 1, f"got {r}")

    v3 = lib.umc_verify(target_ptr)
    verifica("CRC valid after repair", v3 == 1, f"got {v3}")

    # Byte-level checksum: read back via torch and compare
    b0 = target_tensor[0].item()
    b255 = target_tensor[255].item()
    verifica("byte[0] restored to 0xAB", b0 == 0xAB, f"got 0x{b0:02x}")
    verifica("byte[255] restored to 0xAB", b255 == 0xAB, f"got 0x{b255:02x}")

    # Full tensor SHA-256 must equal a fresh allocation with same fill
    cpu_copy = target_tensor.cpu().numpy().tobytes()
    sha = hashlib.sha256(cpu_copy).hexdigest()
    ref_bytes = bytes([0xAB] * nbytes)
    sha_ref = hashlib.sha256(ref_bytes).hexdigest()
    verifica("final checksum == original (SHA-256)", sha == sha_ref,
            f"sha={sha[:16]}... ref={sha_ref[:16]}...")

    post = get_stats(lib)
    d_alloc = post["alloc"] - pre["alloc"]
    d_free = post["free"] - pre["free"]
    d_err = post["errors"] - pre["errors"]
    print(f"[INFO] stats delta: alloc+={d_alloc}, free+={d_free}, errors+={d_err}")
    verifica("no errors during step 2", d_err == 0, f"errors delta={d_err}")

    return allocated


def step3_free_all(lib, torch):
    print("\n=== Step 3: free-all, no leaks ===")
    torch.cuda.empty_cache()
    post = get_stats(lib)

    d_err = post["errors"]
    print(f"[INFO] post-free stats: alloc={post['alloc']}, free={post['free']}, "
          f"errors={post['errors']}, overflow={post['overflow']}")

    verifica("no errors after free", d_err == 0, f"errors={d_err}")
    verifica("cumulative: errors == 0", post["errors"] == 0,
              f"errors={post['errors']}")
    verifica("cumulative: alloc ~= free (no leak)",
              abs(post["alloc"] - post["free"]) <= 8,
              f"alloc={post['alloc']}, free={post['free']}, "
              f"delta={post['alloc'] - post['free']}")


# ----------------------------------------------------------------
# Main
# ----------------------------------------------------------------
def main():
    tmpdir = tempfile.mkdtemp(prefix="umc_app_ctrl_")
    try:
        path, plan = step1_detect_and_plan(tmpdir)

        # allocator setup
        print("\n=== Setup: CUDAPluggableAllocator ===")
        import torch
        if not torch.cuda.is_available():
            print("[FAIL] CUDA not available")
            sys.exit(1)
        print(f"[INFO] torch {torch.__version__}")
        alloc = torch.cuda.memory.CUDAPluggableAllocator(
            DLL_PATH, "alloc", "umc_free")
        torch.cuda.memory.change_current_allocator(alloc)
        print("[PASS] change_current_allocator() succeeded")

        lib = load_dll()
        allocated = step2_allocate_and_corrupt(lib, torch, plan)
        del allocated  # drop references so PyTorch frees blocks via umc_free
        step3_free_all(lib, torch)

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if falhas:
        print(f"\n=== {len(falhas)} FAILURE(S) ===")
        for f in falhas:
            print(f"  - {f}")
        sys.exit(1)

    print("\n=== ALL CHECKS PASSED ===")
    sys.exit(0)


if __name__ == "__main__":
    main()