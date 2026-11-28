"""UMC v4 - Shared helpers for enforcement wrappers.

Provides the common pattern used by all cache/unload wrappers:
- _safe_wrap_operation: try/except wrapper that logs errors and falls through
  to the original function, never propagating exceptions.
- UMC_V4_DISABLE_CACHE_WRAPPING kill-switch check.
"""
import os

from umc_common import log


def cache_wrapping_disabled():
    """Return True if UMC_V4_DISABLE_CACHE_WRAPPING is set (kill-switch)."""
    return bool(os.environ.get("UMC_V4_DISABLE_CACHE_WRAPPING"))


def _log_umc_error(tag, msg):
    """Log a UMC wrapper error with the given tag."""
    log(tag, "UMC wrap error: {}".format(msg))


def _safe_wrap_operation(tag, original_fn, telemetry_fn=None):
    """Wrap an operation with UMC telemetry, never propagating exceptions.

    Args:
        tag: Log tag for telemetry/error messages (e.g. "CACHE_CLEAR").
        original_fn: The original function to call.
        telemetry_fn: Optional callable invoked before original_fn for logging.
                      If it raises, the error is logged but original_fn still runs.

    Returns:
        A wrapper function that calls telemetry_fn (if provided) then original_fn.
    """
    def wrapper(*args, **kwargs):
        try:
            if telemetry_fn is not None:
                telemetry_fn()
        except Exception as e:  # noqa: BLE001
            _log_umc_error(tag, "{!r}".format(e))
        return original_fn(*args, **kwargs)
    return wrapper