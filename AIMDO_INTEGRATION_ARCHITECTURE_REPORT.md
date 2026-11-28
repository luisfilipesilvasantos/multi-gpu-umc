# AIMDO Integration Architecture Report

## Executive Summary

**Runtime Verification Verdict: C — Single-GPU in Practice**

Despite UMC v4 multi-GPU configuration (`--umc-multi-gpu --umc-gpu-priority "0,1" --umc-vram-per-gpu "16,12"`) and successful UMC patch application, **only the RTX 5060 Ti (cuda:1) is utilized** while the RTX 3060 (cuda:0) remains at 0% GPU utilization, 93 MiB memory used.

**Root Cause:** The global `aimdo_enabled` flag (set to `True` in `ComfyUI/main.py:319` after successful AIMDO initialization for ALL GPUs) causes all UMC placement functions to skip multi-GPU logic and fall back to single-GPU behavior (cuda:0 = primary GPU).

---

## 1. Current Architecture: ComfyUI → AIMDO → CUDA (Single-GPU Binding)

### 1.1 AIMDO Initialization Path

```
ComfyUI/main.py:291-320
└── comfy_aimdo.control.init_devices()
    ├── NVML device enumeration (both GPUs detected)
    ├── Per-GPU AIMDO initialization:
    │   ├── RTX 5060 Ti: VRAM 16283 MB → AIMDO context created
    │   └── RTX 3060: VRAM 12287 MB → AIMDO context created
    ├── On SUCCESS for ALL GPUs:
    │   ├── comfy.model_patcher.CoreModelPatcher = ModelPatcherDynamic
    │   └── comfy.memory_management.aimdo_enabled = True  ← GLOBAL FLAG
    └── Logs: "DynamicVRAM support detected and enabled"
```

**Evidence from runtime logs:**
```
aimdo: src/control.c:284:INFO:comfy-aimdo inited for GPU: NVIDIA GeForce RTX 5060 Ti (VRAM: 16283 MB)
aimdo: src/control.c:284:INFO:comfy-aimdo inited for GPU: NVIDIA GeForce RTX 3060 (VRAM: 12287 MB)
DynamicVRAM support detected and enabled
```

### 1.2 The `aimdo_enabled` Global Flag

**Defined at:** `ComfyUI/comfy/memory_management.py:237`
```python
aimdo_enabled = False  # Module-level global
```

**Set to True at:** `ComfyUI/main.py:319`
```python
import comfy.memory_management
comfy.memory_management.aimdo_enabled = True
```

This flag is **global** — once set, it affects ALL subsequent device placement decisions across the entire ComfyUI process.

### 1.3 How AIMDO Bypasses UMC Multi-GPU Placement

UMC v4 placement code (`UMC_v4_strata/src/umc_placement.py`) checks `aimdo_enabled` at **5 critical locations**:

| Location | Function | Line | Behavior when `aimdo_enabled=True` |
|----------|----------|------|------------------------------------|
| 1 | `_pick_gpu_for_model()` | 131-142 | Returns `None` immediately — "aimdo dynamic path nao suporta realocacao multi-GPU" |
| 2 | `_patch_device_selection()` | 245 | Skips patching — falls back to original ComfyUI device selection |
| 3 | `_move_model_to_device()` | 493 | Skips relocation — "aimdo: _move_model_to_device skipping - aimdo dynamic path nao suporta realocacao multi-GPU" |
| 4 | `_try_move_cold_to_next_gpu()` | 578 | Returns early — "aimdo: _try_move_cold_to_next_gpu skipping - aimdo dynamic path nao suporta realocacao multi-GPU" |
| 5 | `_pick_gpu_for_model()` (model-type-specific) | 584-588 | Logs skip message for each model type |

**Runtime log evidence (UMC_DEBUG_GPU_PLACEMENT=1):**
```
[UMC v4][PLACE][14:50:49] pick_gpu: SKIPPED due to aimdo_enabled
[UMC v4][PLACE][14:50:49] pick_gpu: SKIPPED due to aimdo_enabled
[UMC v4][PLACE][14:50:51] PATCHED: get_torch_device() - MULTI_GPU=True, GPU_PRIORITY=[0, 1]
[UMC v4][PLACE][14:50:59] pick_gpu: SKIPPED due to aimdo_enabled
[UMC v4][place][14:50:59] intermediate_device: fallback to cuda:0 (primary GPU)
```

Note: The patch is "applied" (`PATCHED: get_torch_device()`) but immediately falls back to `cuda:0` because `_pick_gpu_for_model()` returns `None` due to `aimdo_enabled`.

### 1.4 AIMDO Dynamic VRAM Path — Single-GPU Binding at Creation Time

AIMDO's `ModelPatcherDynamic` (replaces `CoreModelPatcher` when AIMDO initializes) binds models to CUDA devices **at creation time** via HostBuffer/VBAR mechanism:

- **HostBuffer**: CPU-side staging buffer for model weights
- **VBAR (Virtual Buffer Address Range)**: GPU virtual address space reservation
- **Spillover**: When VRAM pressure exceeds budget, weights spill to RAM/pagefile via HostBuffer

**Critical constraint:** Once a model is bound to a specific CUDA device via VBAR, **safe cross-GPU relocation is not supported** — the VBAR mappings, HostBuffer pointers, and CUDA memory pool reservations are device-specific.

This is explicitly documented in UMC code comments:
- `umc_placement.py:485-503` — `_move_model_to_device()` skip rationale
- `umc_placement.py:558-588` — `_try_move_cold_to_next_gpu()` skip rationale

### 1.5 ComfyUI Core Files Checking `aimdo_enabled`

The flag is checked throughout ComfyUI to route to AIMDO's dynamic path:

| File | Line | Context |
|------|------|---------|
| `model_management.py` | 1110 | `unet_inital_load_device()` → returns `cpu_dev` if `aimdo_enabled` |
| `model_management.py` | 1218 | `text_encoder_device()` → returns `get_torch_device()` if `aimdo_enabled` |
| `model_management.py` | 1229 | `text_encoder_initial_device()` → returns `offload_device` if `aimdo_enabled` |
| `ops.py` | 613, 635, 836, 863 | Lazy weight init disabled when `aimdo_enabled` (Linear, Conv1d/2d/3d) |
| `model_patcher.py` | 427 | Model loading path check |
| `utils.py` | 198, 1300 | Tensor operations check |
| `sd.py` | 1053 | Stable Diffusion model loading |
| `model_prefetch.py` | 32 | Compiler check |
| `model_detection.py` | 1683, 1688 | Model detection |
| `execution.py` | 570 | Execution path |

---

## 2. Proposed Architecture: ComfyUI → UMC Placement → AIMDO → CUDA (Multi-GPU)

### 2.1 Design Goal

**Delegated Responsibility:**
- **UMC Placement Layer**: Decides *which GPU* (cuda:0 or cuda:1) for each model component
- **AIMDO VRAM Layer**: Handles *VRAM virtualization/spillover* on the assigned GPU only

### 2.2 Proposed Flow

```
ComfyUI Request (load UNet/VAE/TE)
        │
        ▼
┌─────────────────────────────────────┐
│ UMC Placement Decision              │
│ _pick_gpu_for_model(model_type)     │
│ Returns: cuda:0 or cuda:1           │
└─────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────┐
│ AIMDO Per-GPU Context               │
│ HostBuffer/VBAR on ASSIGNED GPU     │
│ Spillover to RAM/pagefile (local)   │
└─────────────────────────────────────┘
        │
        ▼
     CUDA Device (assigned)
```

### 2.3 Key Insight: AIMDO Supports Multi-GPU Initialization

AIMDO **already initializes per-GPU contexts** (evidence: both RTX 5060 Ti and RTX 3060 show `comfy-aimdo inited for GPU`). The infrastructure for per-GPU VRAM management exists — it just needs UMC placement decisions to route models to the correct per-GPU AIMDO context.

---

## 3. Minimal Code Changes for Coexistence

### 3.1 Strategy: Modify `aimdo_enabled` Checks to Allow Placement

Instead of binary `if aimdo_enabled: skip_all_placement`, change to:
- **Allow UMC placement decision** (`_pick_gpu_for_model()`) to execute
- **Respect the returned device** for AIMDO binding
- **Only skip cross-GPU relocation** (`_move_model_to_device`, `_try_move_cold_to_next_gpu`) — this is the unsafe operation

### 3.2 Specific File Changes

#### A. `UMC_v4_strata/src/umc_placement.py`

**Change 1: `_pick_gpu_for_model()` (lines 131-142)**
```python
# CURRENT: Returns None immediately if aimdo_enabled
# PROPOSED: Allow placement decision, only log that AIMDO will handle VRAM on that GPU

def _pick_gpu_for_model(model_type: str = "unet") -> Optional[torch.device]:
    if _MULTI_GPU and len(_GPU_PRIORITY) > 1:
        if aimdo_enabled:
            # NEW: Still make placement decision, but don't relocate later
            logger.debug(f"aimdo: placement decision allowed for {model_type}, VRAM virtualization will be per-GPU")
            # Fall through to normal placement logic
        # ... existing placement logic
```

**Change 2: `_patch_device_selection()` (line 245)**
```python
# CURRENT: if aimdo_enabled: return (skip patching)
# PROPOSED: Apply patches regardless, but relocation functions will check aimdo_enabled
```

**Change 3: `_move_model_to_device()` (line 493)**
```python
# KEEP: Skip cross-GPU relocation when aimdo_enabled (unsafe)
# This is CORRECT - VBAR/HostBuffer are device-bound
```

**Change 4: `_try_move_cold_to_next_gpu()` (line 578)**
```python
# KEEP: Skip cold model migration when aimdo_enabled (unsafe)
# This is CORRECT - cannot safely move AIMDO-bound models
```

#### B. `ComfyUI/comfy/model_management.py`

**Change: `unet_inital_load_device()`, `text_encoder_device()`, `text_encoder_initial_device()`**
```python
# CURRENT: Returns cpu_dev/get_torch_device()/offload_device if aimdo_enabled
# PROPOSED: Return UMC-assigned device if available, else fall back

def unet_inital_load_device():
    if aimdo_enabled:
        # NEW: Check if UMC has a placement decision
        import umc_placement
        device = umc_placement.get_assigned_device("unet")
        if device:
            return device
    # ... existing logic
```

#### C. `ComfyUI/comfy/model_patcher.py`

**Change: `ModelPatcherDynamic` load path (line 427 area)**
```python
# When loading model weights, use UMC-assigned device for AIMDO binding
# instead of defaulting to get_torch_device() (which returns cuda:0)
```

---

## 4. Coexistence Analysis

### 4.1 Can UMC Placement Coexist with AIMDO VRAM Virtualization?

**YES — with the proposed changes.**

| Operation | UMC Responsibility | AIMDO Responsibility | Compatible? |
|-----------|-------------------|---------------------|-------------|
| **Initial device assignment** | ✅ `_pick_gpu_for_model()` decides cuda:0 or cuda:1 | ✅ Binds VBAR/HostBuffer on assigned GPU | **YES** |
| **VRAM budget enforcement** | ❌ Not needed | ✅ cudaMemPool per-GPU | **YES** |
| **Spillover to RAM/pagefile** | ❌ Not needed | ✅ HostBuffer on assigned GPU | **YES** |
| **Cross-GPU relocation** | ❌ Blocked (unsafe) | ❌ Blocked (VBAR device-bound) | **NO** — correctly skipped |
| **Cold model migration** | ❌ Blocked (unsafe) | ❌ Blocked | **NO** — correctly skipped |

### 4.2 What "Coexistence" Means Practically

1. **UNet** → UMC assigns to `cuda:1` (RTX 5060 Ti, 16GB) → AIMDO manages VRAM on cuda:1
2. **VAE** → UMC assigns to `cuda:0` (RTX 3060, 12GB) → AIMDO manages VRAM on cuda:0
3. **Text Encoders** → UMC assigns to `cuda:0` (RTX 3060) → AIMDO manages VRAM on cuda:0
4. **No cross-GPU moves** — once placed, models stay on assigned GPU (correct behavior)

---

## 5. Runtime Verification Evidence Summary

| Metric | RTX 3060 (cuda:0) | RTX 5060 Ti (cuda:1) |
|--------|-------------------|---------------------|
| **GPU Utilization** | 0% (consistently) | 1-11% (active) |
| **VRAM Used** | 93 MiB (idle baseline) | 1223 MiB (model loaded) |
| **VRAM Total** | 12288 MiB | 16311 MiB |
| **UMC Placement Logs** | `SKIPPED due to aimdo_enabled` | `fallback to cuda:0` |
| **AIMDO Init** | ✅ Initialized (12287 MB) | ✅ Initialized (16283 MB) |

**Conclusion:** The RTX 3060 is fully initialized by AIMDO but receives **zero compute workload** because all models are bound to cuda:0 (primary GPU fallback) due to `aimdo_enabled` skipping UMC placement.

---

## 6. Implementation Priority

| Priority | Change | Risk | Impact |
|----------|--------|------|--------|
| **P0** | Modify `_pick_gpu_for_model()` to allow placement despite `aimdo_enabled` | Low | Enables multi-GPU |
| **P0** | Update `model_management.py` device functions to respect UMC assignment | Low | Routes models correctly |
| **P1** | Update `ModelPatcherDynamic` to bind on UMC-assigned device | Medium | Ensures AIMDO uses correct GPU |
| **P2** | Keep relocation/cold-migration skips (correct safety behavior) | None | Preserves stability |

---

## 7. Architecture Diagrams

### Current (Broken Multi-GPU)
```
┌─────────────────────────────────────────────────────────────┐
│ ComfyUI Request                                              │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ aimdo_enabled = True (GLOBAL)                               │
│  ├── _pick_gpu_for_model() → None (SKIPPED)                │
│  ├── _patched_get_torch_device() → cuda:0 (fallback)       │
│  ├── _patched_vae_device() → cuda:0 (fallback)             │
│  └── _patched_text_encoder_device() → cuda:0 (fallback)    │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ ALL Models → cuda:0 (RTX 5060 Ti)                           │
│ AIMDO VRAM Virtualization on cuda:0 only                    │
│ RTX 3060 (cuda:1) → IDLE (0% utilization)                   │
└─────────────────────────────────────────────────────────────┘
```

### Proposed (Working Multi-GPU)
```
┌─────────────────────────────────────────────────────────────┐
│ ComfyUI Request                                              │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ UMC Placement Layer                                          │
│  ├── _pick_gpu_for_model("unet") → cuda:1 (RTX 5060 Ti)    │
│  ├── _pick_gpu_for_model("vae") → cuda:0 (RTX 3060)        │
│  └── _pick_gpu_for_model("te") → cuda:0 (RTX 3060)         │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ AIMDO Per-GPU VRAM Virtualization                            │
│  ├── cuda:1 context: UNet weights, VBAR, HostBuffer, Pool  │
│  └── cuda:0 context: VAE + TE weights, VBAR, HostBuffer    │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ BOTH GPUs ACTIVE                                             │
│ RTX 5060 Ti: UNet compute (1-11% util, 1223 MiB VRAM)      │
│ RTX 3060: VAE + TE compute (util > 0%, VRAM > 93 MiB)      │
└─────────────────────────────────────────────────────────────┘
```

---

## 8. Next Steps

1. **Review this report** — confirm architecture understanding
2. **Approve minimal changes** — P0 items only (3-4 file modifications)
3. **Implement changes** — in a test branch, verify with `UMC_DEBUG_GPU_PLACEMENT=1`
4. **Runtime validation** — confirm both GPUs show utilization > 0% during inference

---

*Report generated from runtime verification on 2026-11-25 with UMC_DEBUG_GPU_PLACEMENT=1, nvidia-smi continuous monitoring, and ComfyUI log analysis.*