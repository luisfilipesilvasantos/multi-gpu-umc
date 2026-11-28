"""UMC v4 - Enforcement wrapper for comfy.model_management.unload_all_models.

Wraps unload_all_models with UMC telemetry (UNLOAD_ALL_MODELS / UNLOAD_ALL_POST).
Respects UMC_V4_DISABLE_CACHE_WRAPPING kill-switch.
Uses _safe_wrap_operation to never propagate exceptions.
"""
from umc_common import fmt_gb, log
from umc_wrapper_common import _safe_wrap_operation, cache_wrapping_disabled

_original_unload_all = None

_unload_all_count = 0


def _telemetry_unload_all_pre():
    """Log unload event with model inventory before unload."""
    global _unload_all_count
    _unload_all_count += 1
    models = []
    try:
        import comfy.model_management as mm
        for lm in mm.current_loaded_models:
            p = lm.model
            if p is None:
                continue
            name = type(getattr(p, "model", p)).__name__
            device = str(lm.device)
            size = lm.model_memory()
            models.append((name, device, size))
    except Exception:  # noqa: BLE001
        pass
    devices = sorted(set(d for _n, d, _s in models))
    log("UNLOAD_ALL_MODELS",
        "all models unloaded #{} | count: {} | devices: {} | types: {}".format(
            _unload_all_count, len(models), devices,
            [n for n, _d, _s in models]))


def _telemetry_unload_all_post():
    """Log VRAM state after unload."""
    try:
        import umc_bridge_v3
        vfree, _vtotal = umc_bridge_v3.virtual_view()
    except Exception:  # noqa: BLE001
        vfree = None
    log("UNLOAD_ALL_POST",
        "VRAM after unload: {} (virtual)".format(
            fmt_gb(vfree) if vfree is not None else "n/d"))


def _make_unload_wrapper(original_fn):
    """Build the wrapped unload_all_models with pre+post telemetry."""
    pre = _safe_wrap_operation("UNLOAD_ALL_MODELS", lambda *a, **k: None,
                               _telemetry_unload_all_pre)

    def wrapper(*args, **kwargs):
        pre()
        result = original_fn(*args, **kwargs)
        try:
            _telemetry_unload_all_post()
        except Exception as e:  # noqa: BLE001
            from umc_wrapper_common import _log_umc_error
            _log_umc_error("UNLOAD_ALL_POST", "{!r}".format(e))
        return result
    return wrapper


def install_unload_all_wrap(mm):
    """Install the unload_all_models wrapper on comfy.model_management.

    Args:
        mm: The comfy.model_management module.
    """
    global _original_unload_all
    if cache_wrapping_disabled():
        log("UNLOAD_ALL_MODELS", "wrapping disabled via UMC_V4_DISABLE_CACHE_WRAPPING")
        return False
    _original_unload_all = mm.unload_all_models
    mm.unload_all_models = _make_unload_wrapper(_original_unload_all)
    log("UNLOAD_ALL_MODELS", "comfy.model_management.unload_all_models wrapped")
    return True