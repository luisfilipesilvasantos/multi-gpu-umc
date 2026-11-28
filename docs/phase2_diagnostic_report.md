# Phase 2: IAT Hooks (Single-GPU Fallback) Diagnostic Report

## Executive Summary

The "IAT hooks (single-GPU fallback)" message in UMC v4 occurs when multi-GPU mode is enabled but the native hook DLL (`umc_hook_v2.dll`) lacks the `umc_hook_install_multi` function export. This triggers a fallback to single-GPU hooking with total (combined) VRAM, effectively treating multiple GPUs as a single unified memory pool.

## Root Cause Analysis

### Location
**File:** `UMC_v4_strata/src/umc_bridge_v3.py`
**Lines:** 298-302

### Code Path

```python
# Lines 277-302
if _MULTI_GPU and _GPU_PRIORITY and _VRAM_PER_GPU:
    # Calculate total VRAM for hook (unified virtual pool)
    total_vram_gb = sum(_VRAM_PER_GPU)
    # Check if hook has multi-GPU support function
    if hasattr(hook, 'umc_hook_install_multi'):
        # Multi-GPU path (lines 283-296)
        hook.umc_hook_install_multi(...)
        log("bridge", "IAT hooks (multi-GPU): sim")
    else:
        # Fallback path (lines 298-302) - THE DIAGNOSIS TARGET
        rc = hook.umc_hook_install(_gb(total_vram_gb), _gb(ram_gb), _gb(pagefile_gb), prio)
        log("bridge", "IAT hooks (single-GPU fallback, total VRAM={:.1f}GB): {}".format(
            total_vram_gb, "sim" if rc == 1 else "nao"))
```

### Trigger Condition

The fallback occurs when:
```python
hasattr(hook, 'umc_hook_install_multi')  # Returns FALSE
```

Where `hook` is the `umc_hook_v2.dll` loaded via `ctypes.CDLL` at line 273.

## Technical Explanation

### What are IAT Hooks?

IAT (Import Address Table) hooks are a low-level technique to intercept CUDA API calls made by external code. The hook DLL patches the IAT of processes that make CUDA calls, allowing UMC to:

1. Monitor memory allocations
2. Intercept `cudaMalloc`/`cudaFree` calls
3. Track VRAM usage across the system
4. Enable virtual VRAM management via the pluggable allocator

### Single-GPU vs Multi-GPU Hook Mode

| Aspect | Single-GPU Mode | Multi-GPU Mode |
|--------|-----------------|----------------|
| Function | `umc_hook_install(total_vram, ram, pagefile, priority)` | `umc_hook_install_multi(gpu_priority, num_gpus, vram_per_gpu, ram, pagefile, priority)` |
| VRAM View | Unified total (e.g., 28GB combined) | Per-GPU budgets (e.g., 16GB + 12GB) |
| Device Selection | Always device 0 | Priority-based selection |
| Memory Accounting | Single pool | Multiple pools |

### Why the Fallback Occurs

The native hook DLL (`umc_hook_v2.dll`) was built for UMC v2 and only exports:
- `umc_hook_install` - Single-GPU hook installation
- `umc_v2_mem_info` - Memory info query
- `umc_alloc` / `umc_free` - Allocator functions

It does **NOT** export:
- `umc_hook_install_multi` - Multi-GPU hook installation

This is expected behavior for UMC v2's DLL - it was designed before multi-GPU support was planned.

## Impact Assessment

### Memory Model Difference

**Single-GPU Mode (Fallback):**
- VRAM reported: `total_vram_gb = sum(_VRAM_PER_GPU)` (e.g., 28GB for 16GB + 12GB GPUs)
- All allocations target a single virtual pool
- No per-GPU memory constraints enforced at the hook level
- ComfyUI cannot distinguish between GPUs for placement decisions

**Multi-GPU Mode (Desired):**
- Each GPU has its own budget: `_VRAM_PER_GPU` array
- Hook enforces per-GPU memory limits
- Enables intelligent model placement across devices
- ComfyUI can query individual GPU memory

### Behavioral Consequences

When the fallback triggers, UMC v4 silently degrades to:
1. **Virtual VRAM pooling** - All GPU memory appears unified
2. **Single-device assumption** - The first GPU (cuda:0) is treated as primary
3. **No device selection hooks** - Placement decisions rely on ComfyUI defaults
4. **Loss of VRAM budget enforcement** - A model could exceed one GPU's capacity

## Who Activates the Fallback?

The fallback is activated by the `install()` function in `umc_bridge_v3.py` when:

1. **Multi-GPU is configured:**
   - `UMC_V4_MULTI_GPU=1` environment variable, OR
   - Both `UMC_V4_GPU_PRIORITY` and `UMC_V4_VRAM_PER_GPU` set

2. **GPU count > 1:**
   - `_MULTI_GPU` evaluates to `True` (lines 244: `bool(_GPU_PRIORITY and _VRAM_PER_GPU and len(_GPU_PRIORITY) > 1)`)

3. **Native DLL lacks multi-GPU support:**
   - `hasattr(hook, 'umc_hook_install_multi')` returns `False`

### Configuration Example

```bash
# Sets up multi-GPU
export UMC_V4_MULTI_GPU=1
export UMC_V4_GPU_PRIORITY='[0, 1]'    # JSON array
export UMC_V4_VRAM_PER_GPU='[16.0, 12.0]'  # JSON array (for RTX 5060 Ti + RTX 3060)
```

With the current DLL, this will trigger the fallback.

## Resolution Options

### Option 1: Multi-GPU-Aware Native DLL (Recommended for Full Multi-GPU)

Build or obtain an updated `umc_hook_v2.dll` that exports:
- `umc_hook_install_multi()` function
- Proper device selection hooks
- Per-GPU memory accounting

**Status:** Requires native C/C++ development. No source available (referenced in comments).

### Option 2: Python-Level Multi-GPU Coordination (Recommended for Current Implementation)

UMC v4 can operate with the single-GPU fallback by:
1. Accepting unified virtual VRAM pool (28GB total)
2. Implementing device selection at the Python level via `umc_placement.py` hooks
3. Using predictive prefetch to optimize placement
4. Relying on PyTorch's cross-GPU data transfer for actual execution

This is the intended UMC v4 design - the native DLL provides the virtual allocator, while Python handles multi-GPU orchestration.

### Option 3: Disable Multi-GPU Mode

Set `UMC_V4_MULTI_GPU=0` or omit GPU priority variables to suppress the fallback entirely.

## Conclusion

The "IAT hooks (single-GPU fallback)" message is **not an error** - it is intentional diagnostic logging confirming that:

1. Multi-GPU was requested (by configuration)
2. The native hook DLL does not support it
3. The system fell back gracefully to single-GPU mode with unified VRAM

The fallback allows UMC v4 to provide virtual VRAM management even when native multi-GPU hooks are unavailable. Full multi-GPU functionality (per-GPU budgets, device selection) requires a multi-GPU-aware native DLL.

For UMC v4's actual multi-GPU implementation, the strategy should focus on:
- Python-level placement hooks (`umc_placement.py`)
- Predictive prefetch for optimal model loading
- GPU priority lists for device selection
- Virtual VRAM pooling for capacity planning

---

**Documented by:** UMC v4 Analysis  
**Date:** 2026-11-24  
**Phase:** 2 - Diagnosis Complete