"""UMC v4 - Enforcement wrapper for torch.cuda.ipc_collect.

Wraps torch.cuda.ipc_collect with UMC telemetry (IPC_COLLECT tag).
Respects UMC_V4_DISABLE_CACHE_WRAPPING kill-switch.
Uses _safe_wrap_operation to never propagate exceptions.
"""
import torch

from umc_common import fmt_gb, log
from umc_wrapper_common import _safe_wrap_operation, cache_wrapping_disabled

_original_ipc_collect = torch.cuda.ipc_collect

_ipc_collect_count = 0


def _telemetry_ipc_collect():
    """Log IPC collect event with GPU state snapshot."""
    global _ipc_collect_count
    _ipc_collect_count += 1
    try:
        import umc_bridge_v3
        vfree, vtotal = umc_bridge_v3.virtual_view()
    except Exception:  # noqa: BLE001
        vfree, vtotal = None, None
    try:
        import torch.cuda
        gpu_id = torch.cuda.current_device()
    except Exception:  # noqa: BLE001
        gpu_id = 0
    log("IPC_COLLECT",
        "IPC cache collected #{} | cuda:{} | VRAM free: {} (virtual)".format(
            _ipc_collect_count, gpu_id,
            fmt_gb(vfree) if vfree is not None else "n/d"))


_fake_ipc_collect = _safe_wrap_operation(
    "IPC_COLLECT", _original_ipc_collect, _telemetry_ipc_collect)


def install_ipc_collect_wrap():
    """Install the ipc_collect wrapper unless kill-switch is set."""
    if cache_wrapping_disabled():
        log("IPC_COLLECT", "wrapping disabled via UMC_V4_DISABLE_CACHE_WRAPPING")
        return False
    torch.cuda.ipc_collect = _fake_ipc_collect
    log("IPC_COLLECT", "torch.cuda.ipc_collect wrapped")
    return True