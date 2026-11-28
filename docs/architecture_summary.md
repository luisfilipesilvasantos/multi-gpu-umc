# UMC v4 Architecture Summary

## Overview

UMC (Unified Memory Controller) v4 is ComfyUI's advanced multi-GPU VRAM management system designed for Windows portable distributions. It provides virtual VRAM, multi-GPU device placement, and predictive prefetch capabilities.

---

## Architecture

### Core Components

| Component | File | Purpose |
|-----------|------|---------|
| `umc_placement.py` | `src/` | Device selection hooks and model placement logic |
| `umc_bridge_v3.py` | `src/` | CUDA memory query bridge via NVML |
| `umc_heat.py` | `src/` | GPU utilization monitoring |
| `umc_integrity.py` | `src/` | Memory integrity checks |
| `umc_common.py` | `src/` | Shared utilities and logging |

### Entry Points

1. **Stock Launcher** (`run_nvidia_gpu.bat`)
   - `./python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build`

2. **UMC v4 Launcher** (`ARRANQUE_UMC_v2_FIX.bat`)
   - `ComfyUI\umc\scripts\start_umc_v2.py` with arguments:
     - `--umc-vram`, `--umc-ram`, `--umc-pagefile`
     - `--comfyui-dir` (passed through to main.py)

3. **Custom Launchers** (common flags)
   - `--enable-manager --use-pytorch-cross-attention --mmap-torch-files`
   - `--reserve-vram 1.0 --disable-cuda-malloc`

---

## Memory Model

### Memory Hierarchy (CUDA Unified Memory)

```
Host Memory (CPU)
    │
    ├── Unified Virtual Address Space (UVA)
    │   ├── CPU addresses
    │   └── GPU addresses (separate ranges)
    │
    └── GPU Memory (per device)
        ├── Global Memory (400-800 cycle latency, 140 GB/s peak)
        ├── Shared Memory (0-2 cycles latency, 38-44 GB/s per MP)
        ├── Constant Memory (broadcast optimized)
        └── Local Memory (thread-private, spill)
```

### Key Memory APIs

| API | Category | Purpose |
|-----|----------|---------|
| `cudaMallocManaged()` | Unified Memory | Allocate managed memory with UVA |
| `cudaMemcpyAsync()` | Transfer | Async host<->device copy with streams |
| `cudaMemPrefetchAsync()` | Unified Memory | Prefetch data to specific device |
| `cudaStreamCreate()` | Streams | Create execution streams |
| `cudaSetDevice()` | Device | Set current CUDA device |

### Placement Strategy

1. **Single-GPU Mode** (default fallback)
   - Models placed on `cuda:0` (primary GPU)
   - Memory management via ComfyUI hooks

2. **Multi-GPU Mode** (UMC_V4_MULTI_GPU=1)
   - GPU priority list determines placement order
   - VRAM budgets per GPU: `_VRAM_PER_GPU` array
   - Cold model eviction to secondary GPUs
   - Predictive prefetch during workflow execution

---

## Allocator Design

### Hook-Based Accounting

UMC patches two ComfyUI functions:

1. **`comfy.model_management.load_models_gpu()`**
   - Tracks: model count, size, duration
   - Populates baseline data for placement decisions

2. **`comfy.model_management.free_memory()`**
   - Tracks: memory freed
   - Enables eviction decisions

### Prefetch Mechanism

```
Workflow Execution Flow:
┌─────────────────────────────────────────┐
│  execution.execute(node_id, inputs)     │
│         │                               │
│         ▼                               │
│  Identify all outputs (node_id ->      │
│  outputs already materialized)         │
│         │                               │
│         ▼                               │
│  Walk backwards through inputs         │
│  to find missing ModelPatchers         │
│         │                               │
│         ▼                               │
│  Load all missing models               │
│  SYNCHRONOUSLY before node executes    │
│         │                               │
│         ▼                               │
│  Node executes with models ready     │
└─────────────────────────────────────────┘
```

### Synchronous Requirement

Prefetch MUST be synchronous because:
- ComfyUI event loop does not cycle during execution
- Scheduled tasks only run after "Prompt executed"
- Async prefetch would never complete in time

---

## Multi-GPU Concepts

### GPU Priority List

- Environment: `UMC_V4_GPU_PRIORITY="[1, 0]"` (JSON-encoded)
- Default: PyTorch device order (0, 1, 2, ...)
- First GPU in list = primary (models prefer this GPU)

### VRAM Budgeting

- Environment: `UMC_V4_VRAM_PER_GPU="[11.0, 15.0]"` (GiB)
- Default: Detected via `torch.cuda.get_device_properties()`
- Clamped: 4-24 GiB per GPU

### Device Selection Functions (Patched at Runtime)

| Original Function | Patched By | Multi-GPU Behavior |
|-------------------|------------|-------------------|
| `get_torch_device()` | `_patched_get_torch_device` | Returns cuda:1 if available |
| `vae_device()` | `_patched_vae_device` | Prefers secondary GPU |
| `text_encoder_device()` | `_patched_text_encoder_device` | Falls back to cuda:0 |
| `intermediate_device()` | `_patched_intermediate_device` | Matches main compute device |

### Peer-to-Peer Considerations

From CUDA Programming Guide (sc11-multi-gpu.pdf):

```c
// P2P memcpy optimized when stream belongs to source GPU
cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, size, stream);
```

- Throughput without IOH chip: ~6.6 GB/s single-directional
- Throughput with IOH chip: ~4-5 GB/s (staged via CPU)
- Same PCIe root complex required for P2P

---

## CUDA Integration

### NVML Bridge (`umc_bridge_v3.py`)

Provides VRAM information without direct CUDA API calls:

```python
def fake_mem_get_info(device_index=0) -> tuple[int, int]:
    """Returns (free_bytes, total_bytes) for device"""
```

### AIMDO Integration

- When `comfy_0_aimdo` is installed and enabled
- `aimdo_enabled` flag controls whether to bypass multi-GPU patches
- UMC defers installation until after `comfy_aimdo.control.init()`

### Key Environment Variables

| Variable | Values | Default | Purpose |
|----------|--------|---------|---------|
| `UMC_V4_PREFETCH` | 0/1 | 1 | Enable/disable prefetch |
| `UMC_V4_MULTI_GPU` | 0/1 | 1 | Enable multi-GPU mode |
| `UMC_V4_AIMDO_MULTIGPU` | 0/1 | 0 | Enable AIMDO multi-GPU path |
| `UMC_V4_PHYS_RESERVE` | N (MiB) | 0 | Physical VRAM reserve threshold |
| `UMC_V4_LOG_DIR` | path | auto | UMC log directory |
| `UMC_V4_GPU_PRIORITY` | JSON array | auto | GPU priority order |

---

## Limitations

### Physical Constraints

1. **WDDM Driver Throttling**
   - Windows WDDM can throttle VRAM above physical limit
   - UMC reserves `--umc-ram` for spillover buffer
   - `--umc-pagefile` enables OS pagefile fallback

2. **Peer Access Requirements**
   - GPUs must be on same PCIe root complex
   - Same-generation GPUs preferred (NVLink/P2P)
   - iGPU + dGPU combinations have no P2P

3. **AIMDO Compatibility**
   - AIMDO dynamic VRAM binds models at creation time
   - Cannot relocate models across GPUs
   - UMC patches disabled when AIMDO active

### Performance Constraints

1. **Latency Hiding**
   - Prefetch hides load latency behind node execution
   - Cannot hide latency if VRAM exceeds combined capacity
   - No kernel parallelism benefit (same workflow)

2. **Page Migration Overhead**
   - Frequent migrations can be expensive
   - Prefetch helps avoid unnecessary page faults

---

## Implementation Details

### Module-Level State

```python
# Multi-GPU state
_DEVICE_PATCH_ACTIVE = False    # Device patches currently active
_hooks = {"load": False, "free": False, "execute": False}
_stats = {"loads": 0, "frees": 0, "prefetch_ok": 0, 
          "prefetch_skip": 0, "prefetch_err": 0, "evictions": 0}

# GPU configuration
_GPU_PRIORITY = []              # GPU indices in priority order
_VRAM_PER_GPU = []              # VRAM budget per GPU (GiB)
_MULTI_GPU = True               # Multi-GPU mode enabled

# Placement cache
_PLACEMENT_CACHE = {}           # model_id -> (device_idx, timestamp)
```

### Public API

| Function | Signature | Purpose |
|----------|-----------|---------|
| `install()` | `(prefetch=True, phys_reserve_gb=0.0)` | Install placement hooks |
| `uninstall()` | `()` | Remove all hooks, restore originals |
| `fire_aimdo_init_for_test()` | `()` | Trigger deferred AIMDO init (test mode) |
| `summary()` | `()` | Return current hook state debug string |

### Error Handling

- All hooks installed idempotently with exception suppression
- Deferred installation if ComfyUI is initializing
- Graceful degradation if hooks fail (single-GPU continues)

---

## References

1. **CUDA C++ Programming Guide** - Section 5.3 (Memory Hierarchy), 6.2 (Streams, Multi-GPU, Unified Memory)
2. **GTC 2009 Slides** - GMEM coalescing, memory access patterns
3. **SC11 Multi-GPU Presentation** - P2P transfer, device management
4. **NVIDIA Technical Blog** - CUDA-aware MPI

---

*Generated from UMC_v4_strata documentation and codebase analysis*
*Date: 2026-11-24*