# Design: `umc_hook_install_multi()` API

## Overview

Design document for the multi-GPU native hook API that enables per-GPU VRAM budgets and device-aware allocations in UMC v4.

## Problem Statement

When multi-GPU mode is enabled but the native `umc_hook_v2.dll` doesn't export `umc_hook_install_multi`, the system falls back to single-GPU hooking with unified virtual VRAM pool. This means:

- Models cannot be intelligently distributed across GPUs
- Per-GPU memory budgets are not enforced
- Device selection relies on ComfyUI defaults

## Proposed Solution: Pure-Python Multi-GPU Hook Implementation

This design implements all multi-GPU functionality in Python, leveraging existing hooks and avoiding native DLL modification.

### API Function

```python
def umc_hook_install_multi(
    gpu_priority: List[int],
    vram_per_gpu: List[float],
    ram_gb: float = 48,
    pagefile_gb: float = 40,
    priority: int = 0,
    phys_reserve_mb: int = 0
) -> bool:
    """Install multi-GPU hooks with per-device VRAM budgets.
    
    Args:
        gpu_priority: List of GPU device indices in priority order
                     (e.g., [0, 1] means cuda:0 is primary)
        vram_per_gpu: List of VRAM budgets per GPU in GiB, matching
                     gpu_priority order (clamped to 4-24 GiB range)
        ram_gb: RAM budget for virtual spillover (default 48 GiB)
        pagefile_gb: Pagefile budget for overflow (default 40 GiB)
        priority: Hook priority (0=balanced, 1=max-performance, 2=max-capacity)
        phys_reserve_mb: Physical VRAM reserve threshold in MiB
    
    Returns:
        True if installation successful, False otherwise
    """
```

### Implementation Flow

```
umc_hook_install_multi()
    │
    ├── 1. Validate inputs
    │       ├── Check gpu_priority and vram_per_gpu have same length
    │       ├── Clamp VRAM budgets to [4, 24] GiB range
    │       └── Validate device count matches
    │
    ├── 2. Initialize multi-GPU state in umc_bridge_v3
    │       ├── Set _GPU_PRIORITY = gpu_priority
    │       ├── Set _VRAM_PER_GPU = clamped_vram_per_gpu
    │       └── Set _MULTI_GPU = len(gpu_priority) > 1
    │
    ├── 3. Install pluggable allocator (existing code)
    │       └── allocator_v2.dll for unified virtual pool
    │
    ├── 4. Install Python-level device selection hooks
    │       ├── Call _init_multi_gpu() to sync state
    │       └── Call _patch_device_selection()
    │
    ├── 5. Configure per-GPU memory accounting
    │       ├── Update fake_mem_get_info to respect device budgets
    │       └── Configure virtual_view(device_index) returns per-GPU budget
    │
    ├── 6. Setup eviction and prefetch policies
    │       └── Configure with per-GPU thresholds
    │
    └── 7. Return success/failure
```

### Data Structures

#### MultiGPUConfig

```python
@dataclass
class MultiGPUConfig:
    gpu_priority: List[int]
    vram_per_gpu: List[float]  # GiB
    device_count: int
    total_virtual_vram: float  # sum(vram_per_gpu)
    ram_budget_gb: float
    pagefile_budget_gb: float
```

#### DeviceBudget

```python
@dataclass
class DeviceBudget:
    device_idx: int
    budget_vram: float  # GiB
    reserved_vram: float  # GiB
    used_vram: float  # GiB (calculated)
    free_vram: float  # GiB (calculated = budget - used)
```

### Device-Aware Allocation Flow

```
When model needs to be loaded:
    │
    ├── 1. Query _pick_gpu_for_model(model_type_hint)
    │       ├── Get VRAM budgets and free space per GPU
    │       ├── Apply 2GB safety margin
    │       └── Return first GPU in priority order with sufficient budget
    │
    ├── 2. If device found, load to target device
    │       └── Update _PLACEMENT_CACHE with model_id -> (device_idx, timestamp)
    │
    └── 3. If no device fits, trigger eviction
            └── Evict coldest models from any GPU
```

### Memory Accounting Details

#### Virtual View Per Device

The `virtual_view(device_index)` function in `umc_bridge_v3.py` (lines 146-168) already returns per-GPU budget when `device_index` is provided in multi-GPU mode:

```python
def virtual_view(device_index=None):
    """(livre, total) da visão virtual que o UMC apresenta ao torch.
    Se device_index especificado em multi-GPU, retorna o budget virtual dessa GPU."""
    # ... existing implementation
    if device_index is not None and _MULTI_GPU and _GPU_PRIORITY and _VRAM_PER_GPU:
        pos = _GPU_PRIORITY.index(device_index)
        budget_b = int(_VRAM_PER_GPU[pos] * 1024 ** 3)
        # Returns (free_clamped, budget_b) for this GPU
```

#### Memory Stats Integration

The `fake_memory_stats(device)` function in `_install_stats_shim` (line 454) accepts device parameter:

```python
def fake_memory_stats(device=None):
    # ... aggregates per-device physical memory
    dev_idx = device.index if hasattr(device, 'index') else (device if isinstance(device, int) else 0)
    p_used = physical_used(dev_idx)
```

## Integration Points

### With ComfyUI

| Component | Current Behavior | After Multi-GPU Hook |
|-----------|------------------|----------------------|
| `get_torch_device()` | Returns cuda:0 | Returns selected GPU via `_pick_gpu_for_model()` |
| `vae_device()` | Returns cuda:0 | Returns secondary GPU (cuda:1) |
| `text_encoder_device()` | Returns cuda:0 | Returns from priority list or cpu |
| `text_encoder_initial_device()` | Returns device of model | Matches load device |

### With PyTorch Memory Management

1. Pluggable allocator provides virtual memory pool
2. Device selection patches route allocations to correct GPU
3. `mem_get_info(device)` returns per-GPU budget
4. `memory_stats()` provides per-device physical metrics

## Testing Strategy

### Unit Tests

1. `test_gpu_priority_validation` - Validate input lists
2. `test_vram_budget_clamping` - Test [4, 24] GiB range
3. `test_device_selection` - Verify `_pick_gpu_for_model` selection logic
4. `test_virtual_view_per_device` - Verify per-GPU virtual memory reporting

### Integration Tests

1. `test_two_gpu_load` - Load models across two simulated GPUs
2. `test_eviction` - Test eviction triggers when VRAM exceeded
3. `test_placement_cache` - Verify cache hit/miss behavior

## Migration Plan

### Phase 1: Add Python API

1. Add `umc_hook_install_multi()` function to `umc_bridge_v3.py`
2. Add helper functions for device budget management
3. Update `install()` to use new API when multi-GPU configured

### Phase 2: Enhance Python Hooks

1. Improve `_pick_gpu_for_model()` with better heuristics
2. Add device-aware eviction (`_try_move_cold_to_next_gpu`)
3. Update all memory query functions to accept device_index

### Phase 3: Documentation and Testing

1. Add inline documentation for all multi-GPU functions
2. Create test harness for multi-GPU scenarios
3. Update ARRANQUE_UMC_v2_FIX.bat usage notes

## Conclusion

The pure-Python implementation of `umc_hook_install_multi()` provides full multi-GPU functionality without requiring native DLL modifications. The system already has the necessary infrastructure in `umc_placement.py` for device selection and placement; this design integrates it with per-GPU VRAM budgets through the existing hook system.