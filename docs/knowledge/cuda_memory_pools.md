# CUDA Memory Pools - Knowledge Extraction

**Source:** CUDA C++ Programming Guide, NVIDIA CUDA Programming Guide

## Overview

CUDA Memory Pools (`cudaMemPool`) provide fine-grained control over memory allocation, offering better performance and predictability for multi-GPU applications like UMC v4.

## Memory Pool Architecture

### What is a Memory Pool?

- **Pre-allocated memory region** managed by CUDA runtime
- **Reduces allocation overhead** through pool-based allocation
- **Configurable limits** for memory usage
- **Async allocation/free** via stream-ordered operators

### Memory Pool Lifecycle

```
cudaMemPoolCreate() → Pool with initial capacity
    ↓
cudaMemPoolSetAttribute() → Configure limits, policies
    ↓
cudaMemPoolTrimTo() → Release excess memory to device
    ↓
cudaMemPoolDestroy() → Cleanup
```

## Key API Functions

### Creation and Destruction

```c
cudaError_t cudaMemPoolCreate(cudaMemPool_t *pool, const cudaMemPoolProps *props);
cudaError_t cudaMemPoolDestroy(cudaMemPool_t pool);
```

### Property Structure

```c
typedef struct cudaMemPoolProps {
    cudaMemoryPoolType type;           // cudaMemoryPoolTypeLifetime
    void *allocHandle;                 // For custom allocators
    void *freeHandle;                  // For custom deallocators
    cudaMemAccessHandleType accType;   // Access control
    void *accessedAddress;             // Accessed address
} cudaMemPoolProps;
```

### Memory Limits and Policies

```c
cudaError_t cudaMemPoolSetAttribute(
    cudaMemPool_t pool,
    cudaMemPoolAttr attr,
    const void *value
);
```

**Key Attributes:**
- `cudaMemPoolAttrAllocationLimit`: Maximum allocation size
- `cudaMemPoolAttrReleaseLimit`: Minimum free bytes to release to device
- `cudaMemPoolAttrBlockSurvivationLimit`: Block reuse policy
- `cudaMemPoolAttrScheduleTimeout`: Timeout for async operations

## Memory Pool Usage Patterns

### Creating a Pool with Limits

```c
cudaMemPool_t pool;
cudaMemPoolCreate(&pool, 0);

// Set allocation limit (e.g., 8GB)
size_t limit = 8ULL * 1024 * 1024 * 1024;
cudaMemPoolSetAttribute(pool, cudaMemPoolAttrAllocationLimit, &limit);

// Set release limit (e.g., 1GB minimum free)
size_t release_limit = 1ULL * 1024 * 1024 * 1024;
cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseLimit, &release_limit);
```

### Stream-Ordered Allocation

```c
cudaStream_t stream;
cudaStreamCreate(&stream);

// Allocate from pool (async)
cudaMemPoolAlloc(&ptr, pool, size, cudaMemAllocationTypePinned, stream);

// Free (stream-ordered)
cudaMemPoolFree(ptr, stream);
```

## Virtual Memory Management

### Memory Access Control

```c
// Set access permissions for a memory allocation
cudaError_t cudaMemPoolSetAccess(
    void *ptr, size_t size,
    const cudaAccessPermission *access
);

// Query access permissions
cudaError_t cudaMemPoolGetAccess(
    void *ptr, size_t size,
    cudaAccessPermission *access
);
```

### Concurrent Access

Allow multiple GPUs to access the same memory:

```c
cudaAccessPermission access = {};
access.type = cudaMemAccessTypeConcurrent;
access.handle_type = cudaAccessHandleTypeNone;
access.permissions = cudaMemAccessPermissionPull;

cudaMemPoolSetAccess(ptr, size, &access);
```

## Oversubscription Support

### Enabling Oversubscription

```c
cudaMemPoolCtorFlags flags = cudaMemPoolCtorFlagEnableOversubscription;
cudaMemPoolCreate(&pool, props);
```

Allows allocations larger than physical memory, using paging.

### Working Set Management

```c
// Trim pool to target size
size_t target_bytes = 10ULL * 1024 * 1024 * 1024;  // 10GB
cudaMemPoolTrimTo(pool, target_bytes);
```

## Integration with UMC v4

### Memory Pool as Virtual Allocator

The UMC virtual memory pool can be implemented using CUDA Memory Pools:

```python
# UMC virtual pool concept using cudaMemPool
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
            # Allocate from pool with device preference
            ptr = cudaMemPoolAlloc(self.pool, size, async_ops=True)
            self.used += size
            return ptr
        return None
    
    def free(self, ptr, size):
        cudaMemPoolFree(ptr)
        self.used -= size
```

### Per-GPU Budgets via Multiple Pools

```python
# Alternative: Per-GPU pools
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
        # Check device-specific budget
        if within_budget(pool, size):
            return cudaMemPoolAlloc(pool, size)
        return None
```

### Memory Accounting Challenges

**Problem:** Native DLL returns unified virtual pool, not per-device stats.

**Solution:** Python-level tracking using:
1. `cudaMemPoolGetInfo()` for pool usage
2. Per-device tracking dictionaries
3. Physical VRAM via NVML for validation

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

## Best Practices

### 1. Pool Sizing

- **Initial size**: Start with expected workload needs
- **Growth limit**: Set maximum based on available VRAM
- **Release strategy**: Trim when underutilized

### 2. Async Operations

- Use streams for overlapping allocation with computation
- Avoid blocking in critical paths
- Monitor for timeout errors

### 3. Error Handling

```c
cudaError_t err = cudaMemPoolAlloc(...);
if (err != cudaSuccess) {
    if (err == cudaErrorMemoryAllocation) {
        // Handle OOM: trigger eviction or fall back
    }
}
```

## Performance Considerations

### Allocation vs Free

- **Pool allocation**: 10-100x faster than traditional malloc
- **Pool free**: 100x faster than cudaFree
- **OOM handling**: Pool can release unused blocks automatically

### Memory Fragmentation

- Pools reduce fragmentation through block reuse
- `cudaMemPoolTrimTo()` releases fragmented blocks
- Set block survival limits for aggressive cleanup

## Key Takeaways for UMC v4

1. **Memory pools provide virtual memory abstraction** matching UMC's virtual VRAM concept
2. **Per-device pools enable true multi-GPU budgeting** when native hooks fall back
3. **Async allocation improves performance** for model loading scenarios
4. **Oversubscription enables RAM/pagefile spillover** when VRAM exhausted
5. **Pool metrics enable accurate memory accounting** for diagnostic mode