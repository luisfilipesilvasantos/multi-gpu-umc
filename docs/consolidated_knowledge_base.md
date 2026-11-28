# UMC v4 Multi-GPU Knowledge Base

**Consolidated from:** CUDA PDFs, architecture_summary.md, phase2_diagnostic_report.md, phase3_design_document.md, design_UMC_HOOK_MULTI_GPU.md, and extracted PDF knowledge (cuda_basics.md, cuda_memory_pools.md, cuda_multi_gpu.md)

---

## Table of Contents

1. [Key Concepts](#1-key-concepts)
2. [CUDA Memory APIs](#2-cuda-memory-apis)
3. [Memory Management Strategies](#3-memory-management-strategies)
4. [Multi-GPU Mechanisms](#4-multi-gpu-mechanisms)
5. [P2P/NVLink Support](#5-p2p-nvlink-support)
6. [CUDA Memory Pools](#6-cuda-memory-pools)
7. [Performance Considerations](#7-performance-considerations)
8. [Debugging/Observability](#8-debuggingobservability)
9. [VRAM Allocation Patterns](#9-vram-allocation-patterns)

---

## 1. Key Concepts

### 1.1 UMC v4 Architecture Overview

UMC (Unified Memory Controller) v4 is ComfyUI's advanced multi-GPU VRAM management system for Windows portable distributions.

**Core Components:**
| Component | File | Purpose |
|-----------|------|---------|
| `umc_placement.py` | `src/` | Device selection hooks and model placement logic |
| `umc_bridge_v3.py` | `src/` | CUDA memory query bridge via NVML |
| `umc_heat.py` | `src/` | GPU utilization monitoring |
| `umc_integrity.py` | `src/` | Memory integrity checks |
| `umc_common.py` | `src/` | Shared utilities and logging |

**Entry Points:**
1. **Stock Launcher:** `.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build`
2. **UMC v4 Launcher (ARRANQUE_UMC_v2_FIX.bat):** Calls `start_umc_v2.py` with `--umc-vram`, `--umc-ram`, `--umc-pagefile`, `--comfyui-dir` arguments
3. **Custom Launchers:** Pass `--enable-manager --use-pytorch-cross-attention --mmap-torch-files --reserve-vram 1.0 --disable-cuda-malloc`

### 1.2 CUDA Unified Memory Hierarchy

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

### 1.3 IAT Hooks (Import Address Table)

IAT hooks are used to intercept CUDA API calls made by external code. The hook DLL patches the IAT of processes that make CUDA calls, allowing UMC to:
- Monitor memory allocations
- Intercept `cudaMalloc`/`cudaFree` calls
- Track VRAM usage across the system
- Enable virtual VRAM management via the pluggable allocator

### 1.4 Multi-GPU Mode Activation

Multi-GPU mode is triggered when:
- `UMC_V4_MULTI_GPU=1` environment variable, OR
- Both `UMC_V4_GPU_PRIORITY` and `UMC_V4_VRAM_PER_GPU` are set
- GPU count > 1 (`len(_GPU_PRIORITY) > 1`)

---

## 2. CUDA Memory APIs

### 2.1 Core Memory Management Functions

```c
cudaError_t cudaMalloc(void **devPtr, size_t size);
cudaError_t cudaMallocManaged(void **devPtr, size_t size, unsigned int flags);
cudaError_t cudaFree(void *devPtr);
cudaError_t cudaMemcpy(void *dst, const void *src, size_t count, cudaMemcpyKind kind);
```

### 2.2 Unified Memory Functions

```c
cudaError_t cudaMemPrefetchAsync(const void *devPtr, size_t count, int dstDevice, cudaStream_t stream = 0);
cudaError_t cudaMemAdvise(const void *devPtr, size_t count, cudaMemoryAdviseKind kind, int device);
```

### 2.3 Device Management

```c
cudaError_t cudaGetDeviceCount(int *count);
cudaError_t cudaGetDevice(int *device);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp *prop, int device);
cudaError_t cudaMemGetInfo(size_t *free, size_t *total);
```

### 2.4 Streams and Context

```c
cudaError_t cudaStreamCreate(cudaStream_t *stream);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaCtxCreate(cudaContext_t *ctx, unsigned int flags, int device);
```

---

## 3. Memory Management Strategies

### 3.1 Memory Hierarchy: Virtual VRAM Pooling

```
Virtual Pool = GPU0_Budget + GPU1_Budget + ... + RAM_Budget + Pagefile_Budget

Real allocation respects:
- Per-GPU virtual budgets from pool
- Physical VRAM limits per device
- Memory hierarchy: GPU VRAM → RAM → Pagefile
```

### 3.2 Pluggable Allocator Pattern

UMC virtualizes VRAM through:
1. Native `allocator_v2.dll` for unified virtual pool
2. Python-level device selection hooks for multi-GPU orchestration

### 3.3 Memory Budget Configuration

Environment variables:
```bash
UMC_V4_MULTI_GPU=1                    # Enable multi-GPU mode
UMC_V4_GPU_PRIORITY='[0, 1]'           # JSON array, priority order
UMC_V4_VRAM_PER_GPU='[16.0, 12.0]'     # GiB budgets per GPU
UMC_V4_RAM_GB=48                       # RAM spillover budget
UMC_V4_PAGEFILE_GB=40                  # Pagefile budget
UMC_V4_PHYS_RESERVE=512                # Physical VRAM reserve (MiB)
UMC_V4_PREFETCH=1                      # Enable prefetch
```

### 3.4 Virtual View Per Device

The `virtual_view(device_index)` function returns per-GPU budget when `device_index` is provided in multi-GPU mode:

```python
def virtual_view(device_index=None):
    """(livre, total) da visão virtual que o UMC apresenta ao torch.
    Se device_index especificado em multi-GPU, retorna o budget virtual dessa GPU."""
    if device_index is not None and _MULTI_GPU and _GPU_PRIORITY and _VRAM_PER_GPU:
        pos = _GPU_PRIORITY.index(device_index)
        budget_b = int(_VRAM_PER_GPU[pos] * 1024 ** 3)
        # Returns (free_clamped, budget_b) for this GPU
```

---

## 4. Multi-GPU Mechanisms

### 4.1 Single-GPU Fallback vs Multi-GPU Mode

| Aspect | Single-GPU Mode | Multi-GPU Mode |
|--------|-----------------|----------------|
| Function | `umc_hook_install(total_vram, ram, pagefile, priority)` | `umc_hook_install_multi(gpu_priority, num_gpus, vram_per_gpu, ram, pagefile, priority)` |
| VRAM View | Unified total (e.g., 28GB combined) | Per-GPU budgets (e.g., 16GB + 12GB) |
| Device Selection | Always device 0 | Priority-based selection |
| Memory Accounting | Single pool | Multiple pools |

**Root Cause of Single-GPU Fallback:**
The native hook DLL (`umc_hook_v2.dll`) does NOT export `umc_hook_install_multi`. This is expected behavior - UMC v2's DLL was designed before multi-GPU support was planned.

### 4.2 Device Selection Algorithm

```
For each GPU in priority order:
  - Query free_vram(device_idx)
  - Query budget from _VRAM_PER_GPU
  - Check: (used + MARGEM) <= budget
  - If valid: return torch.device("cuda", device_idx)
  - Else: try next GPU
Return None if no GPU fits
```

### 4.3 Device Selection Hooks (Patched via Monkeypatching)

| Original Function | Patched Function | Multi-GPU Behavior |
|-------------------|------------------|-------------------|
| `get_torch_device()` | `_patched_get_torch_device` | Returns selected GPU via `_pick_gpu_for_model()` |
| `vae_device()` | `_patched_vae_device` | Prefers secondary GPU (cuda:1) |
| `text_encoder_device()` | `_patched_text_encoder_device` | Uses priority list or cpu |
| `text_encoder_initial_device()` | `_patched_text_encoder_initial_device()` | Matches load device |
| `intermediate_device()` | `_patched_intermediate_device` | Matches main compute device |
| `vae_offload_device()` | `_patched_vae_offload_device` | CPU (no GPU offload in multi-GPU) |
| `text_encoder_offload_device()` | `_patched_text_encoder_offload_device` | CPU |

### 4.4 GPU Preference Strategy

For configured GPUs (e.g., RTX 5060 Ti 16GB cuda:0, RTX 3060 12GB cuda:1):

**Default priority:** `[0, 1]` → cuda:0 is primary

**Component distribution strategy:**
```
UNet (largest, memory-intensive) → cuda:0 (primary GPU)
VAE (medium) → cuda:1 (secondary GPU)
Text Encoder(s) (medium) → cuda:1 (secondary GPU) or cuda:0 based on availability
```

## Multi-GPU Config

```python
@dataclass
class MultiGPUConfig:
    gpu_priority: List[int]
    vram_per_gpu: List[float]  # GiB
    device_count: int
    total_virtual_vram: float  # sum(vram_per_gpu)
    ram_budget_gb: float
    pagefile_budget_gb: float

@dataclass
class DeviceBudget:
    device_idx: int
    budget_vram: float  # GiB
    reserved_vram: float  # GiB
    used_vram: float  # GiB (calculated)
    free_vram: float  # GiB (calculated = budget - used)
```

---

## 5. P2P/NVLink Support

### 5.1 NVLink Architecture

| NVLink Version | Bandwidth |
|----------------|-----------|
| NVLink 1.0 | 20 GB/s bidirectional per link |
| NVLink 2.0 | 25 GB/s bidirectional per link |
| NVLink 3.0 | 50 GB/s bidirectional per link |
| NVLink 4.0 | 100 GB/s bidirectional per link |

### 5.2 PCIe vs NVLink

| Feature | PCIe Gen3 x16 | NVLink 2.0 |
|---------|---------------|------------|
| Bandwidth | 16 GB/s bidirectional | 50 GB/s bidirectional |
| Latency | Higher | Lower |
| Use Case | Standard multi-GPU | High-performance multi-GPU |

### 5.3 Peer-to-Peer Access

```c
// Enable P2P access between GPUs
cudaSetDevice(gpu0);
cudaDeviceEnablePeerAccess(gpu1, 0);

cudaSetDevice(gpu1);
cudaDeviceEnablePeerAccess(gpu0, 0);

// Check P2P capability
int canAccess;
cudaDeviceCanAccessPeer(&canAccess, device0, device1);

// Direct memory copy between GPUs
cudaMemcpyPeer(dst, dev0, src, dev1, size, stream);
```

### 5.4 P2P Optimization (from SC11 Multi-GPU Presentation)

```c
// P2P memcpy optimized when stream belongs to source GPU
cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, size, stream);
```

**Throughput:**
- Without IOH chip: ~6.6 GB/s single-directional
- With IOH chip: ~4-5 GB/s (staged via CPU)
- Same PCIe root complex required for P2P

### 5.5 Device Topology Discovery

```c
// Query NVLink topology
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, device);

// Check NVLink connectivity
for (int i = 0; i < device_count; i++) {
    int isNvLinkConnected;
    cudaDeviceCanAccessPeer(&isNvLinkConnected, device, i);
}
```

---

## 6. CUDA Memory Pools

### 6.1 Memory Pool Architecture

Memory pools provide:
- Pre-allocated memory region managed by CUDA runtime
- Reduced allocation overhead through pool-based allocation
- Configurable limits for memory usage
- Async allocation/free via stream-ordered operators

### 6.2 Key API Functions

```c
cudaError_t cudaMemPoolCreate(cudaMemPool_t *pool, const cudaMemPoolProps *props);
cudaError_t cudaMemPoolDestroy(cudaMemPool_t pool);

cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr, const void *value);

typedef struct cudaMemPoolProps {
    cudaMemoryPoolType type;
    void *allocHandle;
    void *freeHandle;
    cudaMemAccessHandleType accType;
    void *accessedAddress;
} cudaMemPoolProps;
```

### 6.3 Key Attributes

- `cudaMemPoolAttrAllocationLimit`: Maximum allocation size
- `cudaMemPoolAttrReleaseLimit`: Minimum free bytes to release to device
- `cudaMemPoolAttrBlockSurvivationLimit`: Block reuse policy
- `cudaMemPoolAttrScheduleTimeout`: Timeout for async operations

### 6.4 Integration with UMC v4

The UMC virtual memory pool can be implemented using CUDA Memory Pools:

```python
class UMCVirtualAllocator:
    def __init__(self, total_vram_budget):
        self.pool = create_cuda_memory_pool()
        self.budget = total_vram_budget
        self.used = 0

        # Set policy to release excess to device
        cudaMemPoolSetAttribute(
            self.pool,
            cudaMemPoolAttrReleaseLimit,
            self.budget * 0.1  # 10% threshold
        )

    def alloc(self, size, device_idx):
        if self.used + size <= self.budget:
            ptr = cudaMemPoolAlloc(self.pool, size, async_ops=True)
            self.used += size
            return ptr
        return None

    def free(self, ptr, size):
        cudaMemPoolFree(ptr)
        self.used -= size
```

### 6.5 Per-GPU Pools for Multi-GPU Budgeting

```python
class MultiGPUMemManager:
    def __init__(self, per_gpu_budgets):
        self.pools = []
        for i, budget in enumerate(per_gpu_budgets):
            pool = create_cuda_memory_pool()
            # Associate with specific device
            cudaMemPoolSetAccess(pool, device=i, ...)
            self.pools.append(pool)

    def alloc_for_device(self, device_idx, size):
        pool = self.pools[device_idx]
        if within_budget(pool, size):
            return cudaMemPoolAlloc(pool, size)
        return None
```

### 6.6 Per-Device Free Memory Query

```python
def get_per_device_free(device_idx):
    """Get free memory for specific device"""
    # Virtual VRAM (from pool)
    virtual_free = get_pool_free(device_idx)

    # Physical VRAM (from NVML)
    physical = nvml_device_get_memory_info(device_idx)

    # Return min of both (budget-constrained)
    return {
        'virtual': virtual_free,
        'physical': physical.free,
        'available': min(virtual_free, physical.free)
    }
```

---

## 7. Performance Considerations

### 7.1 Allocation Performance

| Operation | Performance Gain |
|-----------|-----------------|
| Pool allocation | 10-100x faster than traditional malloc |
| Pool free | 100x faster than cudaFree |
| OOM handling | Pool can release unused blocks automatically |

### 7.2 Memory Fragmentation

- Pools reduce fragmentation through block reuse
- `cudaMemPoolTrimTo()` releases fragmented blocks
- Set block survival limits for aggressive cleanup

### 7.3 Transfer Types

| Transfer Type | Direction | Use Case |
|---------------|-----------|----------|
| `cudaMemcpyHostToDevice` | CPU → GPU | Loading model weights |
| `cudaMemcpyDeviceToHost` | GPU → CPU | Getting results |
| `cudaMemcpyDeviceToDevice` | GPU → GPU | Inter-GPU transfers (requires P2P) |
| `cudaMemcpyPeer` | GPU ↔ GPU | Direct P2P transfers |

### 7.4 Asynchronous Transfers

```c
// Use streams for overlapping computation and transfer
cudaStream_t stream;
cudaStreamCreate(&stream);

cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream);

// Compute can overlap with transfer
kernel<<<blocks, threads, 0, stream>>>(data);
```

### 7.4 Windows-Specific: WDDM Throttling

- Windows Display Driver Model limits GPU memory allocation for display purposes
- May throttle allocations above physical limits
- Requires careful memory budget management
- UMC reserves `--umc-ram` for spillover buffer
- `--umc-pagefile` enables OS pagefile fallback

---

## 8. Debugging/Observability

### 8.1 Physical vs Virtual Memory Tracking

```
Virtual VRAM (what UMC reports):
- Sum of per-GPU budgets
- Virtual pool accounting
- Used for allocation decisions

Physical VRAM (actual hardware):
- Per-GPU memory via NVML
- Real hardware constraints
- Used for diagnostics
```

### 8.2 Diagnostic Mode Implementation

When `UMC_DEBUG_GPU_PLACEMENT=1`:
1. Query physical VRAM per GPU using NVML
2. Query virtual VRAM using UMC's `virtual_view()`
3. Compare: Virtual usage shouldn't exceed Physical usage
4. Log discrepancies indicating placement issues

### 8.3 PYNVML for Physical Memory Queries

```python
import pynvml

pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
# mem_info.free, mem_info.total, mem_info.used
```

### 8.4 Common Diagnostic Messages

**"IAT hooks (single-GPU fallback, total VRAM=XGB)"**
- NOT an error - intentional diagnostic logging
- Indicates: Multi-GPU was requested (by configuration)
- The native hook DLL does not support it
- System fell back gracefully to single-GPU mode with unified VRAM

### 8.5 Debug Configuration

| Variable | Values | Default | Purpose |
|----------|--------|---------|---------|
| `UMC_V4_PREFETCH` | 0/1 | 1 | Enable/disable prefetch |
| `UMC_V4_MULTI_GPU` | 0/1 | 1 | Enable multi-GPU mode |
| `UMC_V4_AIMDO_MULTIGPU` | 0/1 | 0 | Enable AIMDO multi-GPU path |
| `UMC_V4_PHYS_RESERVE` | N (MiB) | 0 | Physical VRAM reserve threshold |
| `UMC_V4_LOG_DIR` | path | auto | UMC log directory |
| `UMC_V4_GPU_PRIORITY` | JSON array | auto | GPU priority order |

---

## 9. VRAM Allocation Patterns

### 9.1 Model Load Flow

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

### 9.2 Cold Migration Flow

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

### 9.3 Device Budget Enforcement

```python
# Budget-based GPU selection (simplified)
def pick_gpu_for_model(model_size):
    for gpu_idx in GPU_PRIORITY:
        free, total = get_vram(gpu_idx)
        budget = VRAM_PER_GPU[gpu_idx]

        if (used + model_size + MARGIN) <= budget:
            return gpu_idx

    return None  # No GPU fits
```

### 9.4 Placement Engine State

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
_phys_reserve_bytes = 0        # Physical VRAM reserve threshold (MiB)
_RAM_GB = 48                   # RAM spillover budget
_PAGEFILE_GB = 40              # Pagefile budget
```

### 9.5 Eviction Strategy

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

---

## Appendix: UMC v4 Multi-GPU Hook API Design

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

---

## Appendix: Limitations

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

**Documented by:** UMC v4 Architecture Team
**Date:** 2026-11-24
**Version:** Consolidated Knowledge Base v1.0