"""UMC v4 - Enforcement wrapper for torch.cuda.empty_cache.

Wraps torch.cuda.empty_cache with UMC telemetry (CACHE_CLEAR tag).
Respects UMC_V4_DISABLE_CACHE_WRAPPING kill-switch.
Uses _safe_wrap_operation to never propagate exceptions.
"""
import torch

from umc_common import fmt_gb, log
from umc_wrapper_common import _safe_wrap_operation, cache_wrapping_disabled

_original_empty_cache = torch.cuda.empty_cache

_empty_cache_count = 0


def _telemetry_empty_cache():
    """Log cache clear event with VRAM state snapshot."""
    global _empty_cache_count
    _empty_cache_count += 1
    try:
        import umc_bridge_v3
        vfree, vtotal = umc_bridge_v3.virtual_view()
    except Exception:  # noqa: BLE001
        vfree, vtotal = None, None
    try:
        pfree = umc_bridge_v3.physical_free()
    except Exception:  # noqa: BLE001
        pfree = None
    log("CACHE_CLEAR",
        "cache cleared #{} | VRAM free: {} (virtual) / {} (physical)".format(
            _empty_cache_count,
            fmt_gb(vfree) if vfree is not None else "n/d",
            fmt_gb(pfree) if pfree is not None else "n/d"))


_fake_empty_cache = _safe_wrap_operation(
    "CACHE_CLEAR", _original_empty_cache, _telemetry_empty_cache)


def install_empty_cache_wrap():
    """Install the empty_cache wrapper unless kill-switch is set."""
    if cache_wrapping_disabled():
        log("CACHE_CLEAR", "wrapping disabled via UMC_V4_DISABLE_CACHE_WRAPPING")
        return False
    torch.cuda.empty_cache = _fake_empty_cache
    log("CACHE_CLEAR", "torch.cuda.empty_cache wrapped")
    return True