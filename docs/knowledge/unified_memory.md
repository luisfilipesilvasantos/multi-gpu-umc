# Unified Memory and CUDA Memcheck - Knowledge Extraction

**Source:** `01_intro-03.pdf`, various NVIDIA technical documentation

## Overview

Unified Memory provides a single memory space accessible from both CPU and GPU, abstracting memory migration between device memories. This knowledge base supports UMC v4 virtual VRAM management.

## Unified Memory Concepts

### Memory Management Model

```
Virtual Address Space
┌─────────────────────────────────────┐
│  CPU Pointer                        │
│  GPU Pointer                        │
└─────────────────────────────────────┘
       ↓
Unified Memory Manager (UMM)
       ↓
┌─────────────────────────────────────┐
│  Physical Memory                    │
│  ├─ GPU0 VRAM                        │
│  ├─ GPU1 VRAM                        │
│  ├─ System RAM                       │
│  └─ Pagefile                         │
└─────────────────────────────────────┘
```

### Key APIs

#### Managed Memory Allocation

```c
cudaError_t cudaMallocManaged(void **devPtr, size_t size, unsigned int flags);
```

**Flags:**
- `cudaMemAttachGlobal` - Accessible from all contexts
- `cudaMemAttachHost` - Accessible from host (default)
- `cudaMemAttachSinglePeer` - Single GPU access

#### Memory Prefetch

```c
cudaError_t cudaMemPrefetchAsync(
    const void *devPtr,
    size_t count,
    int dstDevice,
    cudaStream_t stream
);
```

**Use Case:** Prefetch model weights before inference

#### Memory Advice

```c
cudaError_t cudaMemAdvise(
    const void *devPtr,
    size_t count,
    cudaMemoryAdviseKind kind,
    int device
);
```

**Advice Types:**
- `cudaMemAdviseSetPreferredLocation` - Set preferred device
- `cudaMemAdviseSetAccessedBy` - Set accessed by multiple devices
- `cudaMemAdviseSetReadMostly` - Optimize for read-only access
- `cudaMemAdviseUnsetReadMostly` - Clear read-mostly flag

### Pagefault Handling

When a kernel accesses a page not on the current device:

1. **Page fault** triggers
2. **Page Migration Engine (PME)** migrates page
3. **Kernel pauses** until migration completes
4. **Execution resumes**

**Performance Impact:** Page faults cause latency spikes (milliseconds)

## Memory Pooling vs Unified Memory

### CUDA Memory Pool (cudaMemPool)

**Advantages:**
- Explicit control over allocation limits
- Async allocation/free operations
- Better fragmentation handling
- Per-device budgets supported

**Use Case:** UMC v4 virtual VRAM budgets

```c
// Create memory pool
cudaMemPoolProps props = {0};
props.type = cudaMemoryPoolTypeLifetime;
cudaMemPool_t pool;
cudaMemPoolCreate(&pool, &props);

// Set allocation limit (8GB)
size_t limit = 8ULL * 1024 * 1024 * 1024;
cudaMemPoolSetAttribute(pool, cudaMemPoolAttrAllocationLimit, &limit);

// Async allocation
void *ptr;
cudaMemPoolAlloc(&ptr, pool, size, cudaMemAllocationTypePinned, 0);
```

### Unified Memory

**Advantages:**
- Automatic page migration
- Simple API
- Single address space

**Disadvantages:**
- Page fault latency
- No explicit budget control
- Suboptimal for real-time workloads

## Integration with UMC v4

### Virtual VRAM Implementation

UMC's virtual VRAM concept maps to CUDA Memory Pools:

| UMC Concept | CUDA Equivalent | Implementation |
|-------------|-----------------|----------------|
| Virtual VRAM Pool | cudaMemPool | Create per-device pools |
| VRAM Budget | cudaMemPoolAttrAllocationLimit | Set device-specific limits |
| RAM Spillover | System memory | Handled by OS + CUDA |
| Pagefile | Virtual memory | Handled by OS |

### Memory Budget Enforcement Strategy

```python
# UMC virtual allocation layer over CUDA memory pools
class UMCVirtualAllocator:
    def __init__(self, budgets):
        """
        Initialize per-device memory budgets
        budgets: [gpu0_vram_gb, gpu1_vram_gb, ...]
        """
        self.budgets = budgets
        self.pools = {}
        self.allocated = {}  # Track per-device allocation
        
        for device_idx, budget in enumerate(budgets):
            self._init_pool(device_idx, budget)
    
    def _init_pool(self, device_idx, budget):
        """Initialize CUDA memory pool with budget constraint"""
        # In Python: use pynvml or ctypes to call CUDA APIs
        # Set cudaMemPoolAttrAllocationLimit = budget_bytes
        pass
    
    def allocate(self, size_gb, device_hint=None):
        """Attempt allocation within budget"""
        for device_idx, budget in self.budgets.items():
            if self._check_budget(device_idx, size_gb) and \
               self._physical_available(device_idx) >= size_gb:
                return device_idx
        return None  # No device fits
    
    def _check_budget(self, device_idx, size_gb):
        """Check if allocation fits virtual VRAM budget"""
        allocated = self.allocated.get(device_idx, 0)
        return (allocated + size_gb) <= self.budgets[device_idx]
    
    def _physical_available(self, device_idx):
        """Query actual physical VRAM via NVML"""
        mem_info = nvmlDeviceGetMemoryInfo(handle)
        return (mem_info.total - mem_info.used) / (1024**3)
```

### Handling Budget Exhaustion

When all GPUs exceed virtual budgets:

1. **Check RAM budget** (UMC_CONFIG_RAM_GB)
2. **Check pagefile budget** (UMC_CONFIG_PAGES_GB)
3. **Trigger eviction** if all exhausted

```python
def allocate_or_fallback(size_gb):
    # Try GPU allocation first
    device = allocator.allocate(size_gb)
    if device is not None:
        return f"cuda:{device}"
    
    # Fall back to RAM
    if allocator.ram_available() >= size_gb:
        return "cpu"
    
    # Fall back to pagefile
    if allocator.pagefile_available() >= size_gb:
        return "cpu"  # Still CPU, but with pagefile backing
    
    # All exhausted - trigger eviction
    return trigger_eviction_pipeline(size_gb)
```

## Diagnostic Mode Integration

### Virtual vs Physical Memory Tracking

The `UMC_DEBUG_GPU_PLACEMENT` mode compares:

```python
def diagnose_memory_discrepancy(device_idx):
    """Compare virtual budget vs physical VRAM"""
    
    # Virtual VRAM (what UMC reports)
    virtual_used = self.virtual_allocator.get_used(device_idx)
    virtual_budget = self.virtual_allocator.get_budget(device_idx)
    
    # Physical VRAM (actual hardware)
    physical = nvml_device_get_memory_info(device_idx)
    
    # Report discrepancies
    if virtual_used > physical.used:
        log.warning(f"Virtual used ({virtual_used}GB) > Physical used ({physical.used/1GB}GB)")
    
    if virtual_budget > physical.total / (1024**3):
        log.error(f"Virtual budget ({virtual_budget}GB) exceeds physical ({physical.total/1024**3}GB)")
```

### Memory Pressure Detection

```python
def detect_memory_pressure(device_idx):
    """Detect if device is under memory pressure"""
    
    mem_info = nvmlDeviceGetMemoryInfo(device_idx)
    usage_pct = mem_info.used / mem_info.total
    
    if usage_pct > 0.95:
        return "CRITICAL"
    elif usage_pct > 0.85:
        return "HIGH"
    elif usage_pct > 0.70:
        return "MEDIUM"
    else:
        return "LOW"
```

## Best Practices for UMC Integration

### 1. Prefetch Before Use

```python
# Before model inference
model_weights = load_model_weights()
cudaMemPrefetchAsync(model_weights, size, target_device, 0)
```

### 2. Separate Hot/Cold Data

```python
# Keep frequently accessed data on GPU
# Move less accessed data to RAM/pagefile
cudaMemAdvisePtr(model, size, cudaMemAdviseSetPreferredLocation, primary_device)
cudaMemAdvise(model, size, cudaMemAdviseSetReadMostly, primary_device)
```

### 3. Monitor Allocation Patterns

```python
# Track allocation sizes to optimize budgets
allocation_tracker = {
    'unet': {'size_gb': 4.5, 'device': 0},
    'vae': {'size_gb': 0.8, 'device': 1},
    'text_encoder': {'size_gb': 1.2, 'device': 1},
}
```

## Key Takeaways

1. **Unified Memory abstracts complexity** but can hide performance issues
2. **Memory Pools provide explicit control** needed for budget enforcement
3. **Virtual VRAM = CUDA Memory Pool + Python tracking layer**
4. **Page faults are expensive** - prefetch is critical for performance
5. **Diagnostic tools must compare virtual vs physical** to detect placement issues
6. **Budget exhaustion triggers RAM/pagefile fallback** with eviction pipeline