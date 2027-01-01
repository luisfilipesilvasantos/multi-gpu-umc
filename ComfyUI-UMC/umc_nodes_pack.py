"""
umc_nodes_pack.py
UMC ComfyUI node pack: allocator activation, placement plan, CRC/pool state.

No side effects on import: ComfyUI, torch and the UMC shim are resolved
lazily inside node calls; every module degrades to a clean stub if absent.

Install target (future, not done here): copy this file into
ComfyUI/custom_nodes/comfyui_umc/
"""

import ctypes
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_DLL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "build", "umc_torch_alloc.dll")


# ----------------------------------------------------------------
# Lazy resolution with clean fallbacks
# ----------------------------------------------------------------
def _resolve(path_entry, module_name):
    """Import module_name (or load path_entry); return None on failure."""
    try:
        if path_entry:
            sys.path.insert(0, path_entry)
        import importlib
        return importlib.import_module(module_name)
    except Exception:
        return None


class _NoTorch:
    """Stub for torch when unavailable: every CUDA op reports missing."""

    class cuda:
        @staticmethod
        def memory_allocated(device=0):
            return 0

        @staticmethod
        def empty_cache():
            return None

        @staticmethod
        def synchronize():
            return None

    class tensor:
        @staticmethod
        def zeros(*shape, **kwargs):
            return []

    class UMCAppModel:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("torch not available")


class _NoShim:
    """Stub for the UMC shim when the DLL is missing."""

    available = False
    reason = "umc_torch_alloc.dll not found"

    def umc_alloc_stats(self):
        return {}


def resolve_torch():
    return _resolve(None, "torch") or _NoTorch()


def resolve_comfyui():
    """ComfyUI root from COMFYUI_PATH env or sys.path; None if absent."""
    env = os.environ.get("COMFYUI_PATH")
    if env and os.path.isdir(env):
        return env
    for entry in sys.path:
        if os.path.isdir(os.path.join(entry, "comfy_extras")):
            return entry
    return None


def resolve_shim():
    """Load the UMC shim DLL; return a stub object when unavailable."""
    if not os.path.isfile(SHIM_DLL):
        return _NoShim()
    import ctypes
    lib = ctypes.CDLL(SHIM_DLL)
    for name, sig in (("umc_set_budget", [ctypes.c_int, ctypes.c_uint64]),
                      ("umc_set_host_budget", [ctypes.c_uint64]),
                      ("umc_enable_shadow", [ctypes.c_void_p]),
                      ("umc_set_crc", [ctypes.c_void_p]),
                      ("umc_verify", [ctypes.c_void_p]),
                      ("umc_repair", [ctypes.c_void_p])):
        fn = getattr(lib, name, None)
        if fn is None:
            return _NoShim()
        fn.restype = ctypes.c_int
        fn.argtypes = sig
    lib.umc_alloc_stats.restype = None
    lib.umc_alloc_stats.argtypes = [ctypes.POINTER(ctypes.c_int64)] * 12
    return lib


def _stats_dict(lib):
    vals = [ctypes.c_int64() for _ in NAMES]
    lib.umc_alloc_stats(*[ctypes.byref(v) for v in vals])
    return {n: v.value for n, v in zip(NAMES, vals)}


NAMES = ["alloc", "free", "bytes", "sync", "errors",
         "overflow", "reject", "promote", "repair",
         "corrupt", "crc_fail", "evict"]


# ----------------------------------------------------------------
# Nodes
# ----------------------------------------------------------------
class UMCActivateShim:
    """Activate the UMC torch allocator for the current process."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                "device0_mb": ("INT", {"default": 512, "min": 0, "max": 65536}),
                "device1_mb": ("INT", {"default": 256, "min": 0, "max": 65536}),
                "host_mb": ("INT", {"default": 256, "min": 0, "max": 1048576})}}

    RETURN_TYPES = ("BOOL", "STRING")
    RETURN_NAMES = ("active", "detail")
    FUNCTION = "activate"
    CATEGORY = "UMC"

    def activate(self, device0_mb, device1_mb, host_mb):
        torch = resolve_torch()
        if torch is _NoTorch or not hasattr(torch.cuda, "memory_allocated"):
            msg = "torch not available - shim not activated"
            return (False, msg)
        if not os.path.isfile(SHIM_DLL):
            return (False, "shim DLL missing: " + SHIM_DLL)
        try:
            lib = resolve_shim()
            if isinstance(lib, _NoShim):
                return (False, lib.reason)
            lib.umc_set_budget(0, device0_mb * 1024 * 1024)
            lib.umc_set_budget(1, device1_mb * 1024 * 1024)
            lib.umc_set_host_budget(host_mb * 1024 * 1024)
            alloc = torch.cuda.memory.CUDAPluggableAllocator(
                SHIM_DLL, "alloc", "umc_free")
            torch.cuda.memory.change_current_allocator(alloc)
            return (True, "allocator active; budgets gpu0=%dMiB gpu1=%dMiB host=%dMiB"
                    % (device0_mb, device1_mb, host_mb))
        except Exception as e:
            return (False, "activate failed: %r" % e)


class UMCPlacementPlan:
    """Dry-run placement plan from a safetensors header (no GPU work)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                "model_path": ("STRING", {"default": ""}),
                "gpu0_mb": ("INT", {"default": 0, "min": 0}),
                "gpu1_mb": ("INT", {"default": 0, "min": 0}),
                "ram_mb": ("INT", {"default": 0, "min": 0})}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "plan"
    CATEGORY = "UMC"

    def plan(self, model_path, gpu0_mb, gpu1_mb, ram_mb):
        if not model_path or not os.path.isfile(model_path):
            return ("invalid path: %r" % model_path,)
        loader = _resolve(os.path.join(REPO_ROOT, "src"), "umc_model_loader")
        if loader is None:
            return ("umc_model_loader not importable",)
        try:
            caps = {"gpu0": gpu0_mb, "gpu1": gpu1_mb, "ram": ram_mb}
            p = loader.load_plan(model_path, caps)
        except Exception as e:
            return ("plan failed: %r" % e,)
        lines = ["total_mb=%.2f n_tensors=%d used_by_tier=%s"
                 % (p.get("total_mb", 0), p.get("n_tensors", 0),
                    p.get("used_by_tier", {}))]
        for t in p.get("plan", [])[:20]:
            lines.append("  %s %s %s %.2fMB %s"
                         % (t.get("tier"), t.get("class"), t.get("dtype"),
                            t.get("size_mb", 0.0), t.get("name")))
        return ("\n".join(lines),)


class UMCPoolState:
    """Report UMC shim pool + CRC stats as a formatted string."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "state"
    CATEGORY = "UMC"

    def state(self):
        lib = resolve_shim()
        if isinstance(lib, _NoShim):
            return ("shim unavailable: " + lib.reason,)
        s = _stats_dict(lib)
        keys = ["alloc", "free", "bytes", "errors", "overflow", "reject",
                "repair", "corrupt", "crc_fail", "evict"]
        return (" ".join("%s=%d" % (k, s.get(k, 0)) for k in keys),)


NODE_CLASS_MAPPINGS = {
    "UMCActivateShim": UMCActivateShim,
    "UMCPlacementPlan": UMCPlacementPlan,
    "UMCPoolState": UMCPoolState,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "UMCActivateShim": "UMC Activate Shim",
    "UMCPlacementPlan": "UMC Placement Plan (dry-run)",
    "UMCPoolState": "UMC Pool State",
}