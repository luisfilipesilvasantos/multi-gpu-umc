# CUDA C++ Programming Guide - Knowledge Extraction

**Source:** `CUDA_C_Programming_Guide.pdf`, `CUDA C++ Programming Guide — CUDA C++ Programming Guide.pdf`

## Overview

The CUDA C++ Programming Guide provides comprehensive documentation on CUDA programming model, memory hierarchy, and best practices. This knowledge base supports UMC v4 multi-GPU memory management.

## Memory Hierarchy

### Global Memory

- **Size**: Largest memory space (entire GPU memory)
- **Latency**: Highest (~500-1000 cycles)
- **Bandwidth**: Highest (up to 900 GB/s on H100)
- **Scope**: Accessible by all threads
- **Usage**: Primary storage for model weights, tensors

### Shared Memory

- **Size**: Limited (~48-164 KB per SM)
- **Latency**: Low (~20-30 cycles)
- **Bandwidth**: High (up to 2000 GB/s)
- **Scope**: Within thread block
- **Usage**: Intermediate computations, kernel caching

### Constant Memory

- **Size**: 64 KB
- **Latency**: Low (cached)
- **Bandwidth**: High (read-only cache)
- **Scope**: All threads
- **Usage**: Read-only parameters, configuration

### Texture Memory

- **Size**: Same as global memory
- **Latency**: Low (cached, optimized for 2D/3D access)
- **Bandwidth**: Medium (varies by access pattern)
- **Scope**: All threads
- **Usage**: Image processing, spatial data

### Registers

- **Size**: Per-thread private
- **Latency**: Lowest (~1-10 cycles)
- **Bandwidth**: Highest
- **Scope**: Thread private
- **Usage**: Local variables, loop counters

## Unified Memory and Managed Memory

### Concept

Unified Memory (UM) provides a single memory space accessible from both CPU and GPU, abstracting memory migration between device memories.

### Key APIs

```c
cudaMallocManaged(void **devPtr, size_t size, unsigned int flags);
cudaFree(void *devPtr);
cudaMemPrefetchAsync(const void *devPtr, size_t count, int dstDevice, cudaStream_t stream);
cudaMemAdvise(const void *devPtr, size_t size, cudaMemoryAdviseKind kind, int device);
```

### Page Migration Engine (PME)

Hardware feature that automatically migrates pages between CPU and GPU memories.

**Limitation**: Only migrates pages, cannot coalesce allocations.

### Set-up Advice for UMC

```c
// Advise preferred location before allocation
cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, device);

// Advise accessed location for multi-GPU
cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy, device);

// Prefetch to specific device before use
cudaMemPrefetchAsync(ptr, size, device, stream);
```

## Stream and Concurrency

### Streams

Streams enable concurrent kernel execution and memory operations.

```c
cudaStreamCreate(cudaStream_t *stream);
cudaStreamCreateWithFlags(cudaStream_t *stream, unsigned int flags);
cudaStreamCreateWithPriority(cudaStream_t *stream, unsigned int flags, int priority);
cudaStreamSynchronize(cudaStream_t stream);
cudaStreamDestroy(cudaStream_t stream);
```

### Concurrent Execution

- **Kernel concurrency**: Multiple kernels from different streams
- **Copy-Compute concurrency**: Memory transfer overlaps with kernel execution
- **Copy-Copy concurrency**: Multiple simultaneous memory transfers

## Multi-GPU Considerations

### Peer-to-Peer (P2P) Memory Access

Direct memory access between GPUs (bypassing CPU).

```c
cudaDeviceEnablePeerAccess(cudaPeerAccessKind_e cudaPeerAccessKind, unsigned int flags);
cudaDeviceCanAccessPeer(int *canAccessPeer, int device, int peer);
```

**Requirements**:
- GPUs must be on same PCIe root complex or connected via NVLink
- Must enable P2P explicitly with `cudaDeviceEnablePeerAccess()`

### Memory Pooling (cudaMemPool)

Modern replacement for Unified Memory with better control:

```c
cudaMemPoolCreate(cudaMemPool_t *pool, const cudaMemPoolProps *props);
cudaMemPoolSetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr, const void *value);
cudaMemPoolAlloc(void **devPtr, cudaMemPool_t pool, size_t size, cudaMemAllocationType type, cudaMemAllocationHandleType handleType);
```

### NVLink Topology

High-bandwidth interconnect between GPUs:

```c
cudaDeviceProp nvLinkCapability;
cudaGetDeviceProperties(&nvLinkCapability, device);

// Check NVLink connectivity
cudaDeviceCanAccessPeer(&isNvLink, device0, device1);
```

## Error Handling

### Common Error Codes

```c
cudaErrorInvalidValue          // Invalid argument
cudaErrorMemoryAllocation      // Out of memory
cudaErrorInvalidDevicePointer  // Invalid device pointer
cudaErrorInvalidDeviceFunction // Invalid kernel function
cudaErrorLaunchFailure         // Kernel launch failure
```

### Best Practices

```c
// Always check CUDA calls
cudaError_t err = cudaMalloc(&ptr, size);
if (err != cudaSuccess) {
    printf("CUDA error: %s\n", cudaGetErrorString(err));
    return err;
}
```

## Integration with UMC v4

### Memory Budget Enforcement

```python
# Python equivalent for CUDA memory pool
class UMCVRAMBudget:
    def __init__(self, total_vram):
        self.total = total_vram
        self.used = {}
        self.pool_limits = {}  # Per-device limits
    
    def check_budget(self, device_idx, size):
        """Check if allocation fits within device budget"""
        used = self.used.get(device_idx, 0)
        budget = self.pool_limits.get(device_idx, self.total)
        return (used + size) <= budget
```

### Device Selection Pattern

```python
def select_device_for_allocation(size):
    """UMC strategy: select device with sufficient budget"""
    candidates = []
    for device_idx in range(torch.cuda.device_count()):
        if check_budget(device_idx, size):
            free = get_free_vram(device_idx)
            candidates.append((free, device_idx))
    
    if candidates:
        # Select device with most free budget
        candidates.sort(reverse=True)
        return candidates[0][1]
    return None  # No device fits
```

### Memory Transfer Optimization

```python
# Use streams for overlapping computation and transfer
def async_memory_transfer(src, dst, size, stream):
    """Overlap memory transfer with computation"""
    # Start async transfer
    cuda.memcpy_async(dst, src, size, cudaMemcpyHostToDevice, stream)
    
    # Do other work
    compute_something()
    
    # Synchronize when needed
    stream.synchronize()
```

## Key Takeaways for UMC v4

1. **Memory hierarchy is critical** - Understand latency/bandwidth tradeoffs for each memory type
2. **Unified Memory simplifies code** but requires careful prefetch strategy
3. **Streams enable concurrency** - critical for pipeline efficiency
4. **P2P requires explicit enablement** - UMC must handle this for multi-GPU
5. **Error handling must be robust** - OOM conditions require eviction strategies
6. **Budget-based allocation** prevents over-subscription
7. **Device selection should consider both physical VRAM and virtual budgets**