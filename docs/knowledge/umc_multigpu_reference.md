# UMC Multi-GPU Reference - Consolidated Knowledge
**Sources:** cuda-programming-guide.pdf, sc11-multi-gpu.pdf, gtc09-multi-gpu.pdf, An Introduction to CUDA-Aware MPI.pdf

## Table of Contents
1. [Device Topology & Discovery](#device-topology--discovery)
2. [Peer-to-Peer Memory Access](#peer-to-peer-memory-access)
3. [Memory Management Across Devices](#memory-management-across-devices)
4. [Unified Virtual Addressing](#unified-virtual-addressing)
5. [Memory Migration & Prefetching](#memory-migration--prefetching)
6. [Memory Pools](#memory-pools)
7. [Oversubscription](#oversubscription)
8. [Scheduling & Device Placement](#scheduling--device-placement)
9. [CUDA Runtime APIs](#cuda-runtime-apis)
10. [NVLink Integration](#nvlink-integration)
11. [UMC Integration Points](#umc-integration-points)

---

## Device Topology & Discovery

### PCIe Topology Detection
```c
typedef struct {
    int bus_id;
    int device_id;
    int domain_id;
    bool same_root_complex;
} gpu_topology_t;

gpu_topology_t discover_topology() {
    int device_count;
    cudaGetDeviceCount(&device_count);
    
    gpu_topology_t top;
    cudaDeviceProp props[MAX_GPUS];
    
    for (int i = 0; i < device_count; i++) {
        cudaGetDeviceProperties(&props[i], i);
        top.bus_id = props[i].pciBusID;
        top.device_id = props[i].pciDeviceID;
    }
    
    // GPUs on same bus share root complex
    top.same_root_complex = (props[0].pciBusID == props[1].pciBusID);
    return top;
}
```

### NVLink Topology
```
NVLink Versions:
- NVLink 1.0: 20 GB/s bidirectional per link
- NVLink 2.0: 25 GB/s bidirectional per link  
- NVLink 3.0: 50 GB/s bidirectional per link
- NVLink 4.0: 100 GB/s bidirectional per link

Performance Advantage: 3-6x over PCIe for same-GPU transfers
```

### Topology Query API
```c
int cudaDeviceCanAccessPeer(int* canAccess, int device, int peer);

// Check NVLink connectivity
for (int i = 0; i < gpu_count; i++) {
    int is_nvlink;
    cudaDeviceCanAccessPeer(&is_nvlink, gpu_a, gpu_b);
    if (is_nvlink) {
        // Prefer NVLink path for high-bandwidth transfers
    }
}
```

---

## Peer-to-Peer Memory Access

### Enable P2P Between GPUs
```c
void enable_p2p_between_gpus(int gpu0, int gpu1) {
    // Enable on source device
    cudaSetDevice(gpu0);
    cudaDeviceEnablePeerAccess(gpu1, 0);
    
    // Enable on destination device
    cudaSetDevice(gpu1);
    cudaDeviceEnablePeerAccess(gpu0, 0);
}
```

### Direct P2P Transfer
```c
// Optimize by using stream from source GPU
cudaSetDevice(source_gpu);
cudaStream_t stream = cudaStreamCreate();  // Belongs to source GPU

cudaMemcpyPeer(dst_ptr, src_gpu, src_ptr, src_gpu, 
               size, stream);
```

### Performance Characteristics
| Transfer Method | Bandwidth | Latency | Notes |
|----------------|-----------|---------|-------|
| P2P (NVLink) | 50-100 GB/s | Low | Same GPU pair |
| P2P (PCIe) | 6.6 GB/s | Medium | Same root complex |
| Host-staged | 2-4 GB/s | High | CPU bottleneck |
| IOH-staged | 4-5 GB/s | High | Through chip bottleneck |

### UMC Integration
```python
def umc_enable_p2p(gpu_a, gpu_b):
    """Enable P2P for UMC model transfers"""
    import torch
    
    # Enable on both devices
    torch.cuda.set_device(gpu_a)
    torch.cuda.device.can_access_to(gpu_b)  # Check capability
    
    # Use P2P for direct GPU-to-GPU model movement
    return True
```

---

## Memory Management Across Devices

### Virtual Pool Concept
```
Virtual Pool = GPU0_Budget + GPU1_Budget + ... + RAM_Budget + Pagefile_Budget

Real allocation respects:
- Per-GPU virtual budgets from pool
- Physical VRAM limits per device
- Memory hierarchy: GPU VRAM → RAM → Pagefile
```

### Budget-Based Allocation Algorithm
```python
def umc_select_gpu_for_model(model_size_bytes, vram_per_gpu, used_per_gpu):
    """Select optimal GPU based on budget constraints"""
    for gpu_idx in GPU_PRIORITY_ORDER:
        free = vram_per_gpu[gpu_idx] - used_per_gpu[gpu_idx]
        safety_margin = model_size_bytes * 0.1  # 10% margin
        
        if (free - model_size_bytes - safety_margin) >= 0:
            return gpu_idx
    
    return None  # No GPU fits
```

### Context-Switch Memory Querying
```c
size_t get_free_memory_for_device(int device_idx) {
    // Memory queries are context-dependent
    cudaSetDevice(device_idx);
    size_t free, total;
    cudaMemGetInfo(&free, &total);
    return free;
}
```

---

## Unified Virtual Addressing

### UVA Benefits for UMC
- Single virtual address space across CPU and all GPUs
- Enables pointer casting between host and device
- Simplifies memory management across device boundaries

### Managed Memory Usage
```c
void* create_managed_memory_pool(size_t total_size) {
    void* ptr;
    cudaMemPrefetchAsync(ptr, total_size, current_device, 0);
    return ptr;
}
```

### Prefetch Requirements
```c
// Must prefetch before GPU access
cudaMemPrefetchAsync(ptr, size, target_device, stream);

// Advise on memory locality
cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, device);
cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy, device);
```

---

## Memory Migration & Prefetching

### Page Migration Engine (PME)
- Hardware feature for automatic page migration
- Bandwidth: 10-20 GB/s for peer-to-peer transfers
- Zero-copy memory sharing between CPU and GPU

### Migration Cost Model
| Operation | Latency | Bandwidth | Notes |
|-----------|---------|-----------|-------|
| Page Fault | 10-100 μs | - | Kernel delay |
| PME Migration | - | 10-20 GB/s | Hardware accelerated |
| Proactive Prefetch | - | - | Eliminates fault |

### UMC Prefetch Strategy
```c
void umc_prefetch_before_use(void* ptr, size_t size, int device) {
    // Prefetch to target device
    cudaMemPrefetchAsync(ptr, size, device, 0);
    
    // Wait for migration complete before access
    cudaStreamSynchronize(0);
}
```

---

## Memory Pools

### CUDA Memory Pool API
```c
cudaMemPool_t pool;
cudaMemPoolCreate(&pool, 0);

// Set allocation limits
size_t limit = budget_gb * 1024 * 1024 * 1024;
cudaMemPoolSetAttribute(pool, cudaMemPoolAttrAllocationLimit, &limit);

// Stream-ordered allocation
cudaMemPoolAlloc(&ptr, pool, size, cudaMemAllocationTypePinned, stream);
```

### Per-GPU Pool Configuration
```c
typedef struct {
    cudaMemPool_t pool;
    int device_id;
    size_t budget_bytes;
    size_t used_bytes;
} umc_gpu_pool_t;

umc_gpu_pool_t gpu_pools[MAX_GPUS];

void config_gpu_pool(int gpu_idx) {
    cudaSetDevice(gpu_idx);
    cudaMemPoolCreate(&gpu_pools[gpu_idx].pool, 0);
    
    gpu_pools[gpu_idx].budget_bytes = VRAM_PER_GPU[gpu_idx];
    size_t limit = gpu_pools[gpu_idx].budget_bytes;
    cudaMemPoolSetAttribute(gpu_pools[gpu_idx].pool,
                            cudaMemPoolAttrAllocationLimit, &limit);
}
```

### Pool Memory Accounting
```python
def umc_get_pool_info(pool_idx):
    """Get memory pool statistics for UMC accounting"""
    import ctypes
    
    pool = gpu_pools[pool_idx]
    free, retained, allocated = ctypes.size_t(), ctypes.size_t(), ctypes.size_t()
    
    # Query pool info
    result = cudaMemPoolGetInfo(pool.pool, free, retained, allocated)
    
    return {
        'free': free.value,
        'retained': retained.value,
        'allocated': allocated.value,
        'budget': pool.budget_bytes
    }
```

---

## Oversubscription

### Enable Oversubscription
```c
cudaMemPoolCtorFlags flags = cudaMemPoolCtorFlagEnableOversubscription;
cudaMemPoolCreate(&pool, props);
```

### RAM/Pagefile Fallback
```c
// Configure release policy for spillover
size_t target_bytes = (RAM_BUDGET + PAGEFILE_BUDGET);
cudaMemPoolTrimTo(pool, target_bytes);
```

### UMC Spillover Strategy
1. **VRAM exhausted** → Try RAM allocation
2. **RAM exhausted** → Try pagefile
3. **Pagefile full** → Trigger model eviction
4. **Monitor memory pressure** via NVML queries

---

## Scheduling & Device Placement

### GPU Selection Heuristics
1. **Free Memory**: Select GPU with most available budget
2. **Relative Usage**: Balance load across devices
3. **Device Priority**: Use configured priority order
4. **Model Size**: Larger models prefer GPUs with more memory

### Placement Algorithm
```python
class UMCPlacer:
    def __init__(self, vram_budgets, ram_budget, pagefile_budget):
        self.vram_per_gpu = vram_budgets
        self.ram_budget = ram_budget
        self.pagefile_budget = pagefile_budget
        self.used_vram = [0] * len(vram_budgets)
        self.gpu_priority = sorted(range(len(vram_budgets)), 
                                   key=lambda i: vram_budgets[i], 
                                   reverse=True)
    
    def select_device(self, model_size):
        for gpu_idx in self.gpu_priority:
            available = (self.vram_per_gpu[gpu_idx] - 
                        self.used_vram[gpu_idx])
            margin = model_size * 0.1
            
            if (available - model_size - margin) >= 0:
                return gpu_idx
        
        return None  # No GPU fits
```

### Model Sharding Placement
```
UMC Multi-GPU Strategy:
1. UNet (largest) → Primary GPU (highest VRAM budget)
2. Text Encoder 1 → Secondary GPU (smaller model)
3. Text Encoder 2 → Secondary GPU (or primary if space)
4. VAE Encoder → Secondary GPU
5. VAE Decoder → Secondary GPU or primary for decoding
```

---

## CUDA Runtime APIs

### Memory Management
```c
cudaError_t cudaMalloc(void** devPtr, size_t size);
cudaError_t cudaMallocManaged(void** devPtr, size_t size, unsigned int flags);
cudaError_t cudaFree(void* devPtr);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
```

### Device Management
```c
cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaGetDevice(int* device);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device);
```

### Unified Memory
```c
cudaError_t cudaMemPrefetchAsync(const void* devPtr, size_t count, 
                                  int dstDevice, cudaStream_t stream = 0);
cudaError_t cudaMemAdvise(const void* devPtr, size_t count, 
                           cudaMemoryAdviseKind kind, int device);
```

### Memory Pools (CUDA 11.2+)
```c
cudaError_t cudaMemPoolCreate(cudaMemPool_t* pool, const cudaMemPoolProps* props);
cudaError_t cudaMemPoolDestroy(cudaMemPool_t pool);
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr,
                                     const void* value);
cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr,
                                     void* value);
cudaError_t cudaMemPoolAlloc(void** ptr, cudaMemPool_t pool, size_t size,
                              cudaMemAllocationType type, cudaStream_t stream);
cudaError_t cudaMemPoolFree(void* ptr, cudaStream_t stream);
```

### Peer-to-Peer
```c
cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peer);
cudaError_t cudaDeviceEnablePeerAccess(int peer, unsigned int flags);
cudaError_t cudaMemcpyPeer(void* dst, int dstDevice, const void* src, 
                           int srcDevice, size_t count, cudaStream_t stream);
```

---

## NVLink Integration

### Bandwidth Comparison
```
NVLink vs PCIe:

NVLink 3.0 (RTX 3090):
- 50 GB/s bidirectional per link
- Direct GPU-to-GPU
- Low latency

PCIe Gen3 x16:
- 16 GB/s bidirectional
- May require IOH staging
- Higher latency

UMC Recommendation:
- Detect NVLink connectivity
- Prefer NVLink paths for large model transfers
- Fallback to optimized P2P (PCIe) when NVLink unavailable
```

### NVLink-Aware Placement
```python
def umc_optimized_placement(model_size, gpu_topology):
    """Place models based on NVLink topology"""
    
    # Check if GPUs have NVLink
    if gpu_topology.has_nvlink:
        # Can use high-bandwidth interconnect
        # Consider placing related models on NVLink-connected GPUs
        
        # For diffusion: UNet on gpu0, VAE on gpu1 (if NVLink-connected)
        return 'nvlink_placement'
    else:
        # Use standard bandwidth-based placement
        return 'standard_placement'
```

---

## UMC Integration Points

### 1. VRAM Aggregation
```
Concept: Virtual memory pool combining multiple GPU VRAM budgets

Integration:
- Create per-GPU memory pools using cudaMemPool
- Track usage via cudaMemPoolGetInfo()
- Virtual budget = sum of per-GPU budgets
- Physical validation via NVML queries
```

### 2. GPU Placement
```
Concept: Device selection based on memory budget availability

Integration:
- Query free memory per device via cudaMemGetInfo (with cudaSetDevice)
- Apply budget constraints from UMC configuration
- Select device with sufficient space + margin
- Cache decisions to avoid thrashing
```

### 3. Tensor Placement
```
Concept: Place tensor data on optimal GPU for computation

Integration:
- Associate tensors with specific devices
- Update placement cache on model load
- Prefetch tensors before kernel execution
- Validate placement matches physical VRAM constraints
```

### 4. Model Sharding
```
Concept: Distribute model components across multiple GPUs

Integration:
- Identify large components (UNet)
- Assign to GPU with largest budget
- Place smaller components (VAE, text encoders) on remaining GPUs
- Enable P2P access between GPUs with interchanged models
```

### 5. Memory Migration
```
Concept: Move data between GPU memory and RAM/pagefile

Integration:
- Use Unified Memory (cudaMallocManaged)
- Implement prefetch_before_use() wrapper
- Monitor page faults via CUDA events
- Fall back to CPU placement when VRAM exhausted
```

### 6. GPU Balancing
```
Concept: Distribute workload evenly across available GPUs

Integration:
- Track device usage via NVML
- Monitor thermal/power constraints
- Adjust budgets dynamically (thermal throttling)
- Consider PCIe/NVLink topology for load distribution
```

### 7. RAM Spillover
```
Concept: Extend memory beyond GPU VRAM using system RAM

Integration:
- Enable memory pool oversubscription
- Set RAM budget via UMC configuration
- Use Unified Memory for spillover
- Monitor pagefile pressure via system metrics
```

### 8. Pagefile Spillover
```
Concept: Use disk storage when RAM exhausted

Integration:
- Configure CUDA context for pagefile support
- Monitor swap activity
- Trigger model eviction before pagefile thrashing
- Log pagefile usage for diagnostic purposes
```

### 9. Topology Detection
```
Concept: Discover GPU interconnect characteristics

Integration:
- Query PCIe bus via cudaDeviceProp
- Check P2P capability via cudaDeviceCanAccessPeer
- Detect NVLink links
- Build topology graph for optimal placement decisions
```

---

## Key Takeaways for UMC v4

### Memory Management
1. **Virtual pools abstract physical limits** - single allocation space across GPUs
2. **Memory pools provide fine-grained control** - essential for per-GPU budgeting
3. **P2P requires explicit enablement** - UMC must set up before inter-GPU transfers
4. **Oversubscription enables RAM/pagefile fallback** - critical for large model support

### Multi-GPU Strategies
1. **Prefetch must be explicit** - `cudaMemPrefetchAsync()` to target device
2. **Topology-aware selection** - consider bandwidth characteristics
3. **Budget-tracked allocation** - virtual vs physical memory accounting

### Performance Optimization
1. **Coalesced access is critical** - 4x bandwidth advantage over strided
2. **P2P direct transfers** - 50% faster than host-staging for same-root-complex GPUs
3. **Memory pool reuse** - reduce allocation overhead for frequent model loads

### Integration Checklist
- [ ] Enable P2P between GPU pairs before transfers
- [ ] Set device before memory quota queries
- [ ] Prefetch unified memory before GPU access
- [ ] Use source-GPU streams for P2P copies
- [ ] Monitor physical VRAM via NVML for validation
- [ ] Configure memory pools with per-GPU budgets
- [ ] Enable oversubscription for RAM/pagefile fallback