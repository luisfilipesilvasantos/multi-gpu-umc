# AGENTS.md

UMC v4 - Unified Multi-GPU Memory Coordinator

## Project Architecture

### Directory Structure

```
UMC_v4_strata/
├── src/                          # Python source modules
│   ├── start_umc_v4.py          # Main launcher with CLI args
│   ├── umc_placement.py         # Model placement engine
│   ├── gpu_discovery.py         # GPU hardware discovery (to be created)
│   ├── gpu_monitor.py           # Real-time telemetry (to be created)
│   ├── memory_manager.py        # Core memory manager (to be created)
│   ├── migration_engine.py      # GPU<->GPU migration (to be created)
│   ├── scheduler.py             # Execution/load/scheduling (to be created)
│   ├── transfer_manager.py      # Data transfer framework (to be created)
│   ├── telemetry.py             # Metrics collection (to be created)
│   └── umc_common.py            # Shared utilities
├── native/src/                   # C++ native components
│   ├── VirtualGpuMemory.h/cpp   # Virtual VRAM implementation
│   ├── umc_loader.cpp           # Native loader
│   └── umc_api.h                # Native API
├── build/                        # Prebuilt DLLs and binaries
├── logs/                         # Runtime logs
└── tests/                        # Test scripts
```

### Heterogeneous Multi-GPU Target

**Primary Configuration:**
- GPU0: RTX 3060 12GB (primary/compute)
- GPU1: RTX 5060 Ti 16GB (secondary/VAE, text encoders)

**Design Principle:** Larger VRAM GPUs should host memory-hungry components (VAE, text encoders), while primary GPU handles compute-intensive UNet/DiT.

## Coding Standards

### Python Code

1. **File Organization**
   - One class/functionality per module
   - No monolithic files > 500 lines
   - Use dataclasses for data structures
   - Docstrings: Google style with type hints

2. **Error Handling**
   - Never wait for CUDA OOM exceptions
   - Always predict memory before allocation
   - Use try/except with specific exception types
   - Log errors with context for debugging

3. **Type Safety**
   - Use Python 3.10+ type hints throughout
   - Use `Optional[T]` instead of `Union[T, None]`
   - Avoid `Any` type - prefer `Dict[str, Any]` or specific types

4. **GPU Operations**
   - ALWAYS check `torch.cuda.is_available()` before CUDA ops
   - Use `torch.cuda.device_count()` for device enumeration
   - Never assume `cuda:0` exists - check device_count first
   - Use `with torch.cuda.device(idx):` for device context

### Native Code (C++)

1. **Memory Allocation**
   - Use `cudaMalloc` with error checking
   - Track all allocations in placement cache
   - Implement spillover to pagefile/RAM

2. **Thread Safety**
   - All public functions must be thread-safe
   - Use mutexes for shared state
   - Avoid global variables when possible

## Logging Requirements

All decisions must be logged with specific tags:

### Required Log Tags

| Tag | Purpose | Example |
|-----|---------|---------|
| `MODEL_LOAD` | Model loaded to device | `"MODEL_LOAD: unet loaded to cuda:0"` |
| `MODEL_EVICT` | Model evicted from VRAM | `"MODEL_EVICT: vae evicted from cuda:1"` |
| `MODEL_MIGRATE` | GPU->GPU transfer | `"MODEL_MIGRATE: unet cuda:0 -> cuda:1"` |
| `GPU_SELECTED` | GPU chosen for operation | `"GPU_SELECTED: cuda:1 for VAE (12GB free)"` |
| `OOM_PREVENTED` | Allocation blocked, action taken | `"OOM_PREVENTED: retry after eviction"` |
| `CACHE_HIT` | Placement cache hit | `"CACHE_HIT: unet stays on cuda:0"` |
| `CACHE_MISS` | Need new placement | `"CACHE_MISS: new placement for refiner"` |
| `MIGRATION_START` | Transfer initiated | `"MIGRATION_START: 512MB tensor"` |
| `MIGRATION_END` | Transfer completed | `"MIGRATION_END: 2.1 GB/s"` |

### Log Format

```
[UMC v4][TAG][HH:MM:SS] message
```

Example:
```
[UMC v4][GPU_SELECTED][08:59:24] cuda:1 selected for VAE (12GB total, 8GB free)
```

## Multi-GPU Requirements

### Device Priority Configuration

Environment variable: `UMC_V4_GPU_PRIORITY`
Format: JSON array `[primary_idx, secondary_idx, ...]`

Example for RT 3060 + RT 5060 Ti:
```
UMC_V4_GPU_PRIORITY: [0, 1]  # 3060 primary, 5060 Ti secondary
```

### VRAM Budget Allocation

Environment variable: `UMC_V4_VRAM_PER_GPU`
Format: JSON array of VRAM budgets in GB

```
UMC_V4_VRAM_PER_GPU: [27.4, 20.6]  # Virtual VRAM per GPU
```

### Placement Strategies

1. **Strategy A - Compute Split (Future)**
   - UNet layers on GPU0, VAE on GPU1
   - Requires tensor parallel support

2. **Strategy B - Component Distribution (Current)**
   - UNet/DiT → Primary GPU (cuda:0)
   - VAE, Text Encoders → Secondary GPU (cuda:1)
   - Controlled via `--aimdo-force` flag

### Placement Rules

```
IF _FORCE_DEVICE_PLACEMENT is True:
    USE GPU_PRIORITY lists directly
ELSE IF aimdo_enabled is True:
    SKIP UMC placement (AIMDO controls)
ELSE:
    SELECT GPU with lowest relative usage
    PREFER GPU with >20% free VRAM
    AVOID fragmentation on >80% full GPU
```

## CUDA Requirements

### Version Compatibility
- CUDA 12.6
- cuDNN 9.x
- PyTorch compiled with CUDA support

### NVML Integration
```python
import pynvml
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
info = pynvml.nvmlDeviceGetMemoryInfo(handle)
```

### Required CUDA Operations
1. `cudaMalloc` / `cudaFree` - Memory management
2. `cudaMemcpy` - GPU-GPU transfers (async)
3. `cudaMemcpyPeer` - Cross-GPU transfers
4. `cudaPointerSetAttributes` - Device pointer info

### CUDA Checks Before Operations
```python
if not torch.cuda.is_available():
    raise RuntimeError("CUDA not available")
if device_idx >= torch.cuda.device_count():
    raise RuntimeError(f"Invalid device {device_idx}")
```

## PyTorch Requirements

### Device Management
- Use `torch.cuda.set_device(idx)` for context
- Wrap transfers: `model.to(device)` or `tensor.to(device)`
- Check `.device` attribute before operations

### Tensor Operations
- Always use `.cpu()` for RAM offloading
- Use `.cuda(idx)` for device specification
- Validate device before `torch.cat`, `torch.stack`

### Memory Functions
```python
torch.cuda.empty_cache()      # Clear cache
torch.cuda.synchronize()      # Wait for async ops
torch.cuda.memory_allocated()   # Current allocation
torch.cuda.max_memory_allocated()  # Peak usage
```

## UMC Responsibilities

### Primary Functions
1. **Virtual VRAM Management**
   - Create unified virtual memory pool
   - Spillover to system RAM when needed
   - Track virtual vs physical VRAM usage

2. **Placement Control**
   - Decide which model goes where
   - Override AIMDO when `--aimdo-force` is set
   - Respect GPU_PRIORITY configuration

3. **Integration with ComfyUI**
   - Patch `comfy.model_management` functions
   - Hook `load_models_gpu`, `free_memory`, `execute`
   - Provide metrics endpoint

### Interface with ComfyUI
```
ComfyUI -> UMC v4:
  - load(model) -> UMC places on best GPU
  - unload(model) -> UMC frees GPU memory
  - generate() -> UMC tracks active models
```

## Memory Manager Responsibilities

### Allocation Algorithm
```
ALGORITHM: allocate_memory(size_bytes, model_id)

1. CHECK virtual pool for available space
2. IF insufficient:
   a. RUN eviction policy (LRU + cost-aware)
   b. FREE old models to RAM
   c. RESIZE pool if pagefile available
3. SELECT target GPU:
   a. CHECK free VRAM > size_bytes + 10%
   b. PREFER GPU with most free space
   c. CONSIDER model affinity (UNet=primary, VAE=secondary)
4. CALL transfer_manager.move_tensor_to_gpu()
5. REGISTER placement in cache
```

### Eviction Policy
```
PRIORITY ORDER FOR EVICTION:
1. Models with last_used < 30 min ago
2. Models not in execution path
3. Models with lowest load_cost/total_time ratio
```

### Memory Estimation
```python
def estimate_model_memory(model_type, params):
    """
    Estimate memory in bytes before loading.
    Include: model weights + gradients + optimizer state + overhead
    """
    base = params * 2 * 4  # fp16: 2 bytes per param
    if model_type == "unet":
        return base * 1.5  # intermediate activations
    elif model_type == "vae":
        return base * 1.2
    return base
```

## Migration Engine Responsibilities

### Migration Triggers
1. **OOM Prevention**
   - Before allocation, check if device has enough space
   - If not, migrate larger models to RAM or other GPUs

2. **Load Balancing**
   - Periodically check GPU utilization
   - Migrate models from >80% to <60% full GPUs

3. **Execution Pipeline**
   - Before execution, ensure models are on same GPU as compute

### Transfer Functions Required

```python
def move_tensor_gpu_to_gpu(tensor, src_idx, dst_idx) -> Tensor:
    """Transfer tensor between GPUs with validation."""
    pass

def move_tensor_gpu_to_ram(tensor) -> Tensor:
    """Move tensor to CPU RAM."""
    pass

def move_tensor_ram_to_gpu(tensor, device_idx) -> Tensor:
    """Load tensor from RAM to GPU."""
    pass
```

### Migration Logging
```
MIGRATION_START: model=vae, from=cuda:0, to=cuda:1, size=512MB
MIGRATION_END: duration=0.234s, bandwidth=2.18GB/s, checksum_valid=True
```

## Scheduler Responsibilities

### Scheduler Types

1. **Execution Scheduler**
   - Choose GPU for current operation
   - Depends on which models are loaded where
   - Considers VRAM headroom

2. **Loading Scheduler**
   - Order of model loading into VRAM
   - Minimizes total migration cost
   - Pre-loads likely needed models

3. **Cache Scheduler**
   - Manages LRU cache of active models
   - Evicts least recently used when full
   - Prioritizes frequently used models

### Scheduler Decision Matrix

| Model Type | GPU Preference | Reason |
|------------|---------------|--------|
| UNet | cuda:0 (primary) | Highest compute throughput |
| DiT | cuda:0 (primary) | Same as UNet |
| VAE | cuda:1 (secondary) | Large VRAM, less compute |
| Text Encoder (CLIP) | cuda:1 | Large VRAM needed |
| Text Encoder (T5) | cuda:1 | Large VRAM needed |
| ControlNet | cuda:0 or cuda:1 | Depends on VRAM available |
| LoRA adapters | Same as base model | Must be on same device |

### Scheduling Algorithm
```python
def select_gpu_for_model(model_type, vram_needed):
    """Select best GPU for model type."""
    gpus = get_gpu_inventory()

    # Model-type-specific affinity
    preferred = get_preferred_gpu(model_type)
    if preferred and has_sufficient_vram(preferred, vram_needed):
        return preferred

    # Fallback: GPU with most free VRAM
    return max(gpus, key=lambda g: g.free_vram_bytes)
```

## Telemetry Requirements

### Metrics to Track

1. **VRAM Metrics (per GPU)**
   - allocated_vram_bytes
   - reserved_vram_bytes
   - free_vram_bytes
   - fragmentation_ratio

2. **Transfer Metrics**
   - bytes_transferred
   - bandwidth_gbps
   - latency_ms
   - transfer_count

3. **Model Metrics**
   - model_load_count
   - avg_load_time_ms
   - eviction_count
   - migration_count

4. **System Metrics**
   - total_vram_used
   - virtual_vram_used
   - pagefile_usage_gb
   - ram_usage_percent

### Metrics Exposure

1. **Logs**: Every metric logged at relevant events
2. **Stats Endpoint**: JSON endpoint for monitoring
3. **Cache**: In-memory metrics for quick access

## Implementation Priority

1. **Phase 1 (Complete)**: `--aimdo-force` flag implementation
2. **Phase 2 (Current)**: Core modular architecture
   - gpu_discovery.py (done)
   - telemetry.py (in progress)
   - scheduler.py (pending)
3. **Phase 3**: Migration engine
   - transfer_manager.py
   - migration_engine.py
4. **Phase 4**: Integration testing
   - Real multi-GPU workloads
   - nvidia-smi verification