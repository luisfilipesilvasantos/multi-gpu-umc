# Phase 3: Device Manager, Allocation Scheduler, Placement Engine Design

## Overview

Phase 3 defines the Python-level multi-GPU orchestration for UMC v4. Since the native DLL falls back to single-GPU mode (as diagnosed in Phase 2), UMC v4 relies on Python hooks to provide multi-GPU device selection, allocation scheduling, and intelligent placement.

## Architecture

### Component Relationship

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ComfyUI Event Loop                            │
│  ┌─────────────────┐  ┌─────────────────┐  ┌───────────────────────┐  │
│  │ execution.execute │─►│ model_load     │─►│ device_selection_hook │  │
│  └─────────────────┘  └─────────────────┘  └───────────────────────┘  │
│                              │              │                           │
│                              ▼              ▼                           │
│                        ┌───────────────────────────┐                │
│                        │     UMC Placement Engine   │                │
│                        │  ┌──────────────────────┐  │                │
│                        │  │ Device Manager       │  │  ← Tracks GPU VRAM budgets
│                        │  ├──────────────────────┤  │                │
│                        │  │ Allocation Scheduler │  │  ← Queues/orders allocations
│                        │  ├──────────────────────┤  │                │
│                        │  │ Placement Engine     │  │  ← Decides device for each model
│                        │  └──────────────────────┘  │                │
│                        └───────────────────────────┘                │
│                              │              │                           │
│                              ▼              ▼                           │
│                   ┌─────────────────┐  ┌─────────────────┐            │
│                   │ umc_bridge_v3.py │  │ virtual allocator│            │
│                   └─────────────────┘  └─────────────────┘            │
│                              │              │                           │
│                              ▼              ▼                           │
│                   ┌────────────────────────────────────────┐           │
│                   │           Native DLLs (v2)              │           │
│                   │  allocator_v2.dll, umc_hook_v2.dll     │           │
│                   │  (virtual VRAM pool, single-GPU hooks)   │           │
│                   └────────────────────────────────────────┘           │
└─────────────────────────────────────────────────────────────────────┘
```

## Device Manager

### Purpose

Central authority for GPU state, tracking VRAM budgets, usage, and device availability.

### Implementation Location

`umc_placement.py` - lines 614-688 (`_init_multi_gpu`, `_free_vram`)

### Key Functions

#### `_init_multi_gpu()` → Lines 614-688

Initializes multi-GPU configuration from environment variables:
- `UMC_V4_MULTI_GPU`: Enable/disable multi-GPU mode (default: "1")
- `UMC_V4_GPU_PRIORITY`: JSON array of GPU indices in priority order
- `UMC_V4_VRAM_PER_GPU`: JSON array of VRAM budgets in GiB per GPU

**Default behavior:** Uses PyTorch's device count and total memory properties.

#### `_free_vram(device_idx)` → Lines 728-739

Queries free VRAM for a specific device. Uses `umc_bridge_v3.fake_mem_get_info()` which returns virtual memory view.

**Note:** In fallback mode, this returns virtual VRAM, not physical. The budgeting is emulated.

#### `_pick_gpu_for_model(model_type_hint=None)` → Lines 67-156

Intelligent GPU selection based on:
1. Multi-GPU enabled flag
2. VRAM budget vs usage
3. Relative GPU load (percentage-based balancing)
4. 2GB safety margin

**Selection Algorithm:**
```
For each GPU in priority order:
  - Query free_vram(device_idx)
  - Query budget from _VRAM_PER_GPU
  - Check: (used + MARGEM) <= budget
  - If valid: return torch.device("cuda", device_idx)
  - Else: try next GPU
Return None if no GPU fits
```

### State Variables

```python
_MULTI_GPU = bool   # Multi-GPU mode enabled
_GPU_PRIORITY = list[int]  # GPU indices in priority order
_VRAM_PER_GPU = list[float]  # VRAM budgets in GiB
_PLACEMENT_CACHE = dict  # model_id -> (device_idx, timestamp)
_phys_reserve_bytes = int  # Physical VRAM reserve threshold (MiB)
```

## Allocation Scheduler

### Purpose

Manages model loading queues and ensures memory availability before allocation.

### Implementation Location

`umc_placement.py` - integrated with hooks

### Key Components

#### `_wrap_load(mm)` → Lines 261-292 (UMC v3 reference in separate file)

Wraps `comfy.model_management.load_models_gpu()`:
- Tracks load count, size, duration
- Updates heat profile via `umc_heat.note_use()`
- Maintains protected set for recently loaded models

#### `_evict_if_needed(args, kwargs)` → Lines 295-378 (UMC v3 reference)

Preemptive eviction before load if:
- Heat policy enabled
- Virtual VRAM < 4 GiB free
- Physical VRAM below reserve threshold
- Safe to evict (not protected, not currently used)

**Eviction Strategy:**
- Cold first (heat = 0 or heat + MARGEM <= hottest)
- Max 3 evictions per call
- 30-second cooldown between evictions
- Sorts by heat, then by offloaded memory size

#### `_free_ok(needed)` → Lines 136-146

Safety check for prefetch:
- Requires `needed + 2GB` free virtual memory
- Falls back to reactive load if insufficient

## Placement Engine

### Purpose

Decides optimal device placement for models during:
1. Initial load
2. Cold model migration
3. VAE/text_encoder device selection

### Implementation Location

`umc_placement.py` - device selection hooks (lines 159-345)

### Device Selection Hooks

Patched via monkeypatching `comfy.model_management`:

| Original Function | Patched Function | Multi-GPU Behavior |
|-------------------|------------------|-------------------|
| `get_torch_device()` | `_patched_get_torch_device()` | Returns selected GPU via `_pick_gpu_for_model()` |
| `vae_device()` | `_patched_vae_device()` | Prefers secondary GPU (cuda:1) |
| `text_encoder_device()` | `_patched_text_encoder_device()` | Uses priority list |
| `text_encoder_initial_device()` | `_patched_text_encoder_initial_device()` | Matches load device |
| `intermediate_device()` | `_patched_intermediate_device()` | Matches main compute device |
| `vae_offload_device()` | `_patched_vae_offload_device()` | CPU (no GPU offload in multi-GPU) |
| `text_encoder_offload_device()` | `_patched_text_encoder_offload_device()` | CPU |

### GPU Preference Strategy

For the configured GPUs (RTX 5060 Ti 16GB cuda:0, RTX 3060 12GB cuda:1):

**Default priority:** `[0, 1]` → cuda:0 is primary

**Component distribution strategy:**
```
UNet (largest, memory-intensive) → cuda:0 (primary GPU)
VAE (medium) → cuda:1 (secondary GPU)  
Text Encoder(s) (medium) → cuda:1 (secondary GPU) or cuda:0 based on availability
```

**Rationale:**
- UNet dominates VRAM usage → needs largest GPU (cuda:0 with 16GB)
- VAE and Text Encoders are smaller → can share secondary GPU
- Reduces memory pressure on primary GPU

### AIMDO Safety Net

When `comfy_aimdo` is enabled:
- All device selection patches return `None`
- Original ComfyUI functions take over
- Model relocation disabled (AIMDO binds at creation time)
- Cold migration skipped

## Control Flow

### Model Load Flow

```
1. ComfyUI requests load_models_gpu([model_patcher], device)
   │
   ├── UMC hook: _wrap_load() intercepts
   │   ├── Checks VRAM availability via _free_vram()
   │   ├── If insufficient: triggers _evict_if_needed()
   │   ├── Updates heat profile: umc_heat.note_use(model)
   │   └── Protects model: _protected.add(id(model))
   │
   └── Calls original load_models_gpu()
       │
       └── Model loads to specified device
           
2. Device selection during load:
   - If device=None: uses get_torch_device()
   - get_torch_device() → _patched_get_torch_device()
   - _patched_get_torch_device() → _pick_gpu_for_model()
   - _pick_gpu_for_model() → returns torch.device("cuda", idx)
```

### Cold Migration Flow

```
1. _try_move_cold_to_next_gpu(model_list)
   │
   ├── Checks AIMDO: skip if enabled
   ├── For each model:
   │   ├── Check if cold (not used, not protected)
   │   ├── Find current GPU position in priority list
   │   ├── Try next GPU in priority
   │   └── If fits in budget:
   │       ├── _move_model_to_device()
   │       └── Update _PLACEMENT_CACHE
   │
   └── Returns list of migrated models
```

## Safety Mechanisms

### Kill Switches

| Variable | Effect |
|----------|--------|
| `UMC_V4_PREFETCH=0` | Disable prefetch |
| `UMC_V4_HEAT_POLICY=0` | Disable heat-based eviction |
| `UMC_V4_MULTI_GPU=0` | Force single-GPU mode |

### Protected Set (Anti-Thrash)

Recently loaded models cannot be evicted for 30 seconds (cooldown period).

### Memory Margin

2 GiB safety margin ensures load doesn't happen at memory limits.

## Configuration Examples

### Two-GPU Setup (current hardware)

```bash
export UMC_V4_MULTI_GPU=1
export UMC_V4_GPU_PRIORITY='[0, 1]'           # cuda:0 primary
export UMC_V4_VRAM_PER_GPU='[16.0, 12.0]'     # Budgets in GiB
export UMC_V4_PHYS_RESERVE=512               # 512 MiB physical reserve
export UMC_V4_PREFETCH=1                       # Enable prefetch
```

### GPU Priority Strategies

| Strategy | GPU Priority | Use Case |
|----------|--------------|----------|
| Primary-heavy | `[0, 1]` | UNet on GPU0, VAE/TE on GPU1 |
| Balanced | `[1, 0]` | Reverse priority for GPU1-first |
| Max VRAM first | sorted by VRAM desc | Use biggest GPU for biggest models |

## Integration Points

### With umc_bridge_v3.py

- `fake_mem_get_info(device_index)`: Returns virtual VRAM for device
- `get_free_vram(device_idx)`: Physical VRAM via NVML
- `physical_free()`: Real free physical memory

### With umc_heat.py

- `note_use(model)`: Register model usage (for heat profile)
- `heat_of(model)`: Get accumulated heat score
- `epoch()`: Decay and persist heat profile

### With ComfyUI

- Hooks into `comfy.model_management` device selection
- Hooks into `execution.execute` for prefetch
- Respects `aimdo_enabled` flag

---

## Appendix: Current Limitations

1. **Native DLL Limitations:** No `umc_hook_install_multi` → virtual pool appears unified
2. **AIMDO incompatibility:** Cannot relocate models when AIMDO active
3. **WDDM throttling:** Windows driver throttling above physical limits
4. **P2P requirements:** GPUs need same PCIe root complex for optimal transfer

---

**Documented by:** UMC v4 Architecture Team  
**Date:** 2026-11-24  
**Phase:** 3 - Design Complete