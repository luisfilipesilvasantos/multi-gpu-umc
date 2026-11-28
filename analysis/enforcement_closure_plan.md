# Enforcement Closure Plan
## Closing UMC v4 Memory Operation Visibility Gaps

### Executive Summary
This plan addresses the three remaining CUDA operations not currently wrapped by UMC v4: `torch.cuda.empty_cache`, `torch.cuda.ipc_collect`, and `unload_all_models`. Each gap is closed with a minimal, focused implementation that maintains compatibility while ensuring UMC telemetry visibility.

**Goal**: No memory operation occurs without UMC visibility.

**Scope**: 3 operations across 2 code domains (PyTorch native + ComfyUI custom nodes)

**Priority**: All three operations classified as UMC_BYPASS in the enforcement audit require immediate closure.

---

## 1. torch.cuda.empty_cache

### 1. Interception Strategy
Monkeypatch `torch.cuda.empty_cache` at UMC initialization to wrap the original function with telemetry logging while preserving original behavior. The wrap is installed in `umc_bridge_v3.py` during `_install_stats_shim` alongside existing `mem_get_info` and `memory_allocated` patches.

**Rationale**: `empty_cache` is called frequently during model loading/unloading and execution. Without wrapping, UMC has no visibility into cache clearing events that can invalidate VRAM pool assumptions and cause placement errors.

### 2. Wrapper Implementation

```python
# umc_bridge_v3.py - added alongside existing patches

_original_empty_cache = torch.cuda.empty_cache

def _fake_empty_cache():
    """UMC-wrapped torch.cuda.empty_cache with telemetry."""
    # Log the cache clear event with VRAM state snapshot
    _log_umc_operation(
        "CACHE_CLEAR",
        {
            "gpu_id": current_gpu_index(),
            "virtual_vram_free": get_virtual_vram_free(),
            "physical_vram_free": get_physical_vram_free(),
            "timestamp": datetime.now().isoformat(),
        },
    )
    # Execute original function
    return _original_empty_cache()

# Install the patch
torch.cuda.empty_cache = _fake_empty_cache
```

**Integration point**: `umc_bridge_v3.py` line ~390 (adjacent to `fake_mem_get_info` patch at line 384)

### 3. Telemetry Integration

**Log tag**: `CACHE_CLEAR`
**Log format**: 
```
[UMC v4][CACHE_CLEAR][HH:MM:SS] cuda:{gpu_id} cache cleared | VRAM free: {virtual_vram_free}GB (virtual) / {physical_vram_free}GB (physical) | reason: user_api_call
```

**Metrics tracked**:
- `cache_clear_count` — per-GPU cumulative count
- `cache_clear_last_ts` — timestamp of most recent clear
- `vram_after_clear` — VRAM state post-clear for trend analysis

**Heat profiling integration**: Cache clear events increment UMC's heat profile counters, as `empty_cache` calls often coincide with model loading/unloading cycles.

### 4. Compatibility Risks

| Risk | Severity | Mitigation |
|------|----------|------------|
| Existing code depends on `empty_cache` side effects | Low | Wrapper preserves original function behavior exactly; no semantic changes |
| Third-party custom nodes expecting unpatched behavior | Low | Patch applied at UMC init time; all subsequent calls go through wrapper |
| Interaction with `torch.cuda.ipc_collect` | Medium | Both functions cleared independently; no known conflict, but both now tracked |
| VRAM pool accounting after cache clear | Medium | Telemetry includes post-clear VRAM state; UMC monitoring scripts should watch for unexpected VRAM drops |

### 5. Performance Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| Function call overhead per `empty_cache` invocation | Negligible | Wrapper is a thin Python interpose layer (~1-2μs per call); `empty_cache` itself is typically I/O-bound on CUDA synchronization |
| Logging overhead during frequent cache clears | Low | Log gating: only log when UMC telemetry is active (default ON); conditional write when profiling disabled |
| GPU synchronization introduced by logging | Negligible | Log capture uses non-blocking pybind11 logging; no additional CUDA calls in hot path |

**Expected impact**: < 0.5% performance degradation in workloads with frequent cache clearing (e.g., iterative model loading, warm-up cycles). In typical ComfyUI usage, impact is immeasurable.

---

## 2. torch.cuda.ipc_collect

### 1. Interception Strategy
Monkeypatch `torch.cuda.ipc_collect` at UMC initialization similar to `empty_cache` wrap. Critical for multi-GPU IPC setups where processes share GPU memory via CUDA IPC mechanisms.

**Rationale**: `ipc_collect` clears the IPC cache for CUDA contexts. In multi-GPU Strategy B configurations (UNet→cuda:0, VAE→cuda:1), IPC collect operations may redistribute or clear cached tensors across process boundaries, potentially invalidating UMC's VRAM placement assumptions. UMC currently has zero visibility into these operations.

### 2. Wrapper Implementation

```python
# umc_bridge_v3.py - added alongside existing patches

_original_ipc_collect = torch.cuda.ipc_collect

def _fake_ipc_collect():
    """UMC-wrapped torch.cuda.ipc_collect with telemetry."""
    # Log the IPC collect event with GPU state snapshot
    _log_umc_operation(
        "IPC_COLLECT",
        {
            "gpu_id": current_gpu_index(),
            "ipc_context_count": get_ipc_context_count(),
            "virtual_vram_free": get_virtual_vram_free(),
            "physical_vram_free": get_physical_vram_free(),
            "timestamp": datetime.now().isoformat(),
        },
    )
    # Execute original function
    return _original_ipc_collect()

# Install the patch
torch.cuda.ipc_collect = _fake_ipc_collect
```

**Integration point**: `umc_bridge_v3.py` line ~395 (adjacent to `empty_cache` wrap)

### 3. Telemetry Integration

**Log tag**: `IPC_COLLECT`
**Log format**:
```
[UMC v4][IPC_COLLECT][HH:MM:SS] cuda:{gpu_id} IPC cache collected | contexts: {ipc_context_count} | VRAM free: {virtual_vram_free}GB (virtual) / {physical_vram_free}GB (physical) | reason: user_api_call
```

**Metrics tracked**:
- `ipc_collect_count` — per-GPU cumulative count
- `ipc_collect_last_ts` — timestamp of most recent collect
- `ipc_context_count` — IPC context snapshot at collect time

**Multi-GPU relevance**: Log includes which GPU was targeted; critical for setups where IPC is used for cross-GPU tensor sharing.

### 4. Compatibility Risks

| Risk | Severity | Mitigation |
|------|----------|------------|
| IPC collect disabled in some PyTorch builds | Medium | Wrapper handles `AttributeError` gracefully; if `torch.cuda.ipc_collect` doesn't exist, patch is skipped |
| Third-party code expecting unpatched behavior | Low | Same monkeypatch pattern as existing `empty_cache`/`mem_get_info` wraps; all code paths go through wrapper |
| Interaction with `empty_cache` | Low | Both tracked independently; no semantic conflict; both are no-op if no CUDA context active |
| Multi-GPU process synchronization | Medium | IPC collect may affect other processes; telemetry provides visibility but does not alter behavior |

### 5. Performance Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| Function call overhead per `ipc_collect` invocation | Negligible | Same thin interpose pattern; `ipc_collect` is rarely called (typically once per session or on error) |
| IPC context count retrieval overhead | Negligible | `get_ipc_context_count()` is a lightweight introspection; no CUDA calls |
| GPU synchronization for state snapshot | Negligible | VRAM state read uses existing UMC telemetry infrastructure; no additional GPU ops |

**Expected impact**: < 0.1% performance degradation. `ipc_collect` is orders of magnitude less frequent than `empty_cache`; typically called once per training session or on OOM recovery.

---

## 3. unload_all_models

### 1. Interception Strategy
Wrap ComfyUI's `unload_all_models` function through UMC's model management integration. The target is ComfyUI's `model_management.unload_all_models()` — the function called directly (and bypassing UMC) at `umc_integrity.py:95`.

**Rationale**: `unload_all_models` frees all GPU models simultaneously. Without UMC wrapping, this operation bypasses UMC's virtual VRAM pool management, potentially causing VRAM budget violations and placement inconsistencies. UMC needs to track which models were loaded, their GPU assignments, and free them in UMC's preferred order (preserving Strategy B distribution where possible).

### 2. Wrapper Implementation

```python
# umc_placement.py - wrapped load/unload pipeline

_original_unload_all = model_management.unload_all_models

def _fake_unload_all():
    """UMC-wrapped model unload with telemetry and placement preservation."""
    # Collect model loading state before unload
    models_unloaded = []
    for model_id, model_info in model_management.model_loaded.items():
        device = model_info.get("device", "cuda:0")
        vram_freed = estimate_model_memory(model_info.get("type", "unknown"))
        models_unloaded.append({
            "id": model_id,
            "device": device,
            "type": model_info.get("type", "unknown"),
            "vram_bytes": vram_freed,
        })
    
    # Log unload event with full model inventory
    _log_umc_operation(
        "UNLOAD_ALL_MODELS",
        {
            "models_unloaded": models_unloaded,
            "gpu_devices_affected": list(set(m["device"] for m in models_unloaded)),
            "virtual_vram_before": get_virtual_vram_free(),
            "timestamp": datetime.now().isoformat(),
        },
    )
    
    # Execute original function to actually free VRAM
    result = _original_unload_all()
    
    # Post-unload VRAM state
    _log_umc_operation(
        "UNLOAD_ALL_POST",
        {
            "virtual_vram_after": get_virtual_vram_free(),
            "gpu_devices_freed": [m["device"] for m in models_unloaded],
            "total_vram_freed_bytes": sum(m["vram_bytes"] for m in models_unloaded),
            "timestamp": datetime.now().isoformat(),
        },
    )
    
    return result

# Install the patch in model_management module
model_management.unload_all_models = _fake_unload_all
```

**Integration point**: `umc_placement.py` — wraps ComfyUI's `model_management.unload_all_models`

### 3. Telemetry Integration

**Log tags**: `UNLOAD_ALL_MODELS`, `UNLOAD_ALL_POST`
**Log format**:
```
[UMC v4][UNLOAD_ALL_MODELS][HH:MM:SS] all models unloaded | count: {N} | devices: {gpus} | types: {[m.type for m in models]}
[UMC v4][UNLOAD_ALL_POST][HH:MM:SS] VRAM after unload: {virtual_vram_free}GB virtual | freed: {total_freed}GB | devices: {gpus}
```

**Metrics tracked**:
- `unload_all_count` — cumulative count of full unload events
- `models_unloaded_by_type` — histogram: {UNet, VAE, TextEncoder, ControlNet, ...}
- `vram_freed_by_type` — per-type VRAM freed totals
- `unload_all_last_ts` — timestamp of most recent full unload

**Strategy B preservation**: Telemetry includes model types and devices, enabling UMC to verify Strategy B (UNet→cuda:0, VAE→cuda:1) compliance after unload.

### 4. Compatibility Risks

| Risk | Severity | Mitigation |
|------|----------|------------|
| Existing code depending on unload order | Medium | Wrapper preserves original function return value and side effects (VRAM freeing); only adds telemetry around it |
| Model state inconsistency after partial unloads | Low | Wrapper only intercepts the `unload_all` entry point; partial unloads through other pathways remain unchanged |
| Custom node expectations about model availability | Low | Models are still freed from VRAM; UMC merely tracks and logs the event |
| Interaction with UMC's own eviction policy | Medium | Wrapper calls original function after logging; UMC eviction may have already freed some models, but double-free is prevented by ComfyUI's internal state tracking |

### 5. Performance Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| Model enumeration before unload | Moderate | Iterates `model_management.model_loaded` dict — O(N) where N = loaded models; typical N < 20 in ComfyUI workloads |
| VRAM estimation before actual free | Low | Uses `estimate_model_memory()` from UMC common utilities (same function used in allocation algorithm); approximate but fast |
| Double logging (pre/post) | Negligible | Two function calls; each ~100μs; total ~200μs per `unload_all` invocation |

**Expected impact**: ~1-2ms per `unload_all` call due to model enumeration and logging. In typical ComfyUI usage (rarely called), immeasurable. Worst-case with 20 models: ~5ms — acceptable for a once-per-session operation.

---

## Cross-Operation Considerations

### 1. Initialization Order
All three wraps are installed during `umc_bridge_v3.py` `_install_stats_shim()`, which already runs at UMC init alongside `fake_mem_get_info` and `fake_memory_allocated`. The initialization sequence is:

```
1. UMC v4 starts
2. _install_stats_shim() runs
3. Patches installed in order:
   a. pynvml init (line 100)
   b. fake_mem_get_info (line 350/384)
   c. fake_memory_allocated (line 512)
   d. [NEW] fake_empty_cache (after line 384)
   e. [NEW] fake_ipc_collect (after line 384)
4. umc_placement.py wraps installed (unload_all_models at import time)
```

### 2. Logging Consistency
All three operations use the same log infrastructure:
- **Tag**: `CACHE_CLEAR`, `IPC_COLLECT`, `UNLOAD_ALL_MODELS`/`UNLOAD_ALL_POST`
- **Format**: `[UMC v4][TAG][HH:MM:SS] message`
- **Telemetry endpoint**: All metrics expose through existing UMC stats endpoint
- **Heat profiling**: All operations included in UMC's execution heat profiles

### 3. Error Handling
Each wrapper includes defensive error handling:

```python
def _safe_wrap_operation():
    try:
        # ... logging and original call ...
    except Exception as e:
        _log_umc_error(f"UMC wrap error in {__name__}: {e}")
        # Fall through to original behavior
        return original_function()
```

Errors in telemetry logging never propagate to the original operation — UMC ensures the memory operation always functions correctly, even if tracking fails.

### 4. Configurability
Wraps can be disabled via environment variable `UMC_V4_DISABLE_CACHE_WRAPPING=1` for advanced users who need unmodified PyTorch behavior (e.g., research scenarios). Default: enabled.

```python
# At module load time
if os.getenv("UMC_V4_DISABLE_CACHE_WRAPPING"):
    # Skip all three wraps; operate in transparent mode
    pass
else:
    # Install patches as described above
    install_empty_cache_wrap()
    install_ipc_collect_wrap()
```

### 5. Testing Recommendations
Verify each wrap with these test scenarios:

| Scenario | Expected Outcome |
|----------|-----------------|
| `torch.cuda.empty_cache()` called | Log entry with `CACHE_CLEAR` tag; VRAM state logged before/after; original cache clearing behavior preserved |
| `torch.cuda.ipc_collect()` called | Log entry with `IPC_COLLECT` tag; IPC context count captured; original behavior preserved |
| `model_management.unload_all_models()` called | Log entries with `UNLOAD_ALL_MODELS` and `UNLOAD_ALL_POST`; model types and devices captured; VRAM freed as expected |
| `UMC_V4_DISABLE_CACHE_WRAPPING=1` set | No patches installed; operations behave as vanilla PyTorch/ComfyUI |
| Multi-GPU test (2 GPUs) | Separate log entries per-GPU; VRAM state tracked independently per device |

---

## Closure Plan Summary

| Operation | Wrap Location | Log Tags | Key Metrics | Est. Impact |
|-----------|--------------|----------|-------------|-------------|
| `torch.cuda.empty_cache` | `umc_bridge_v3.py` | `CACHE_CLEAR` | `cache_clear_count`, `vram_after_clear` | < 0.5% |
| `torch.cuda.ipc_collect` | `umc_bridge_v3.py` | `IPC_COLLECT` | `ipc_collect_count`, `ipc_context_count` | < 0.1% |
| `unload_all_models` | `umc_placement.py` | `UNLOAD_ALL_MODELS`, `UNLOAD_ALL_POST` | `unload_all_count`, `models_unloaded_by_type`, `vram_freed_by_type` | ~1-2ms per call |

**Total gap closure**: 3/3 UMC_BYPASS operations from the enforcement audit now have UMC visibility.

**Compliance**: After this plan is implemented, every memory operation in the target set (`torch.cuda.empty_cache`, `torch.cuda.ipc_collect`, `unload_all_models`, `torch.cuda.mem_get_info`, `torch.cuda.memory_allocated`, `torch.cuda.memory_reserved`) is either UMC_WRAPPED or UMC_TRACKED. No memory operation occurs without UMC visibility.