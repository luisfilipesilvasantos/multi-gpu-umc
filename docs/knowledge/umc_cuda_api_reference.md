# UMC CUDA API Reference
**Sources:** cuda-programming-guide.pdf, sc11-multi-gpu.pdf, gtc09-multi-gpu.pdf, CUDA C Programming Guide.pdf

## Overview
Comprehensive reference of CUDA APIs relevant to UMC v4 multi-GPU memory management, device placement, and performance optimization.

---

## Memory Management APIs

### cudaMalloc / cudaFree
```c
cudaError_t cudaMalloc(void** devPtr, size_t size);
cudaError_t cudaFree(void* devPtr);
```

**Parameters:**
- `devPtr`: Pointer to host memory where device pointer is stored
- `size`: Size in bytes

**Use Case:** UMC - Allocate per-device memory pools

**Example:**
```c
// UMC per-GPU memory allocation
float* gpu_buffers[MAX_GPUS];
for (int i = 0; i < gpu_count; i++) {
    cudaSetDevice(i);
    cudaMalloc(&gpu_buffers[i], gpu_budgets[i] * GB_BYTES);
}
```

**Notes:**
- Must be called with device context set
- Returns error if insufficient memory
- Consider using memory pools for better performance

---

### cudaMallocManaged / cudaFree
```c
cudaError_t cudaMallocManaged(void** devPtr, size_t size, unsigned int flags = 0);
```

**Parameters:**
- `devPtr`: Pointer to allocated unified memory
- `size`: Size in bytes
- `flags`: cudaMemAllocationEventLifetime (default 0)

**Use Case:** UMC - Unified virtual memory pool abstraction

**Example:**
```c
// UMC virtual pool allocation
void* umc_virtual_pool;
size_t total_size = sum_gpu_budgets + ram_budget + pagefile_budget;
cudaMallocManaged(&umc_virtual_pool, total_size);
```

**Notes:**
- Accessible from both CPU and all GPUs
- Automatic page migration via PME
- Prefetch recommended for performance

---

### cudaMemcpy
```c
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
```

**Parameters:**
- `dst`: Destination memory address
- `src`: Source memory address
- `count`: Size in bytes
- `kind`: Transfer direction

** cudaMemcpyKind Values:**
| Constant | Direction |
|----------|-----------|
| `cudaMemcpyHostToHost` | CPU → CPU |
| `cudaMemcpyHostToDevice` | CPU → GPU |
| `cudaMemcpyDeviceToHost` | GPU → CPU |
| `cudaMemcpyDeviceToDevice` | GPU → GPU |

**Use Case:** UMC - Host-to-device model weight loading

**Example:**
```c
// UMC model loading
cudaMemcpy(device_weights, host_weights, size, cudaMemcpyHostToDevice);
```

**Notes:**
- Synchronous operation
- Use cudaMemcpyAsync for overlap with computation
- Device context required for device-to-device copies

---

### cudaMemcpyPeer / cudaMemcpyPeerAsync
```c
cudaError_t cudaMemcpyPeer(void* dst, int dstDevice, const void* src, 
                           int srcDevice, size_t count, cudaStream_t stream = 0);

cudaError_t cudaMemcpyPeerAsync(void* dst, int dstDevice, const void* src,
                                int srcDevice, size_t count, cudaStream_t stream);
```

**Parameters:**
- `dst`: Destination pointer (must reside on dstDevice)
- `dstDevice`: Destination GPU device index
- `src`: Source pointer (must reside on srcDevice)
- `srcDevice`: Source GPU device index
- `count`: Size in bytes
- `stream`: CUDA stream (optional, for async)

**Use Case:** UMC - Inter-GPU model transfers, P2P communication

**Example:**
```c
// UMC GPU-to-GPU model transfer
cudaSetDevice(src_gpu);
cudaStream_t stream = cudaStreamCreate();
cudaMemcpyPeerAsync(dst_ptr, dst_gpu, src_ptr, src_gpu, 
                    size, stream);
```

**Notes:**
- Requires P2P enabled between device pair
- Async version should use stream from source GPU for best performance
- Check capability with cudaDeviceCanAccessPeer()

---

### cudaMemGetInfo
```c
cudaError_t cudaMemGetInfo(size_t* free, size_t* total);
```

**Parameters:**
- `free`: Output pointer for free memory in bytes
- `total`: Output pointer for total memory in bytes

**Use Case:** UMC - Query available memory per GPU for allocation decisions

**Example:**
```c
// UMC memory query with device context
size_t get_free_memory(int device) {
    cudaSetDevice(device);
    size_t free, total;
    cudaMemGetInfo(&free, &total);
    return free;
}
```

**Notes:**
- Context-dependent - must set device before calling
- Returns physical memory constraints, not virtual pool
- Use for validation against UMC virtual budgets

---

## Device Management APIs

### cudaGetDeviceCount
```c
cudaError_t cudaGetDeviceCount(int* count);
```

**Use Case:** UMC - Discover available GPUs at startup

**Example:**
```c
int gpu_count;
cudaGetDeviceCount(&gpu_count);
umc_init_gpu_pools(gpu_count);
```

---

### cudaGetDevice / cudaSetDevice
```c
cudaError_t cudaGetDevice(int* device);
cudaError_t cudaSetDevice(int device);
```

**Parameters:**
- `device`: Device index (0 to device_count-1)

**Use Case:** UMC - Context switching for per-device operations

**Example:**
```c
// UMC per-device initialization
for (int i = 0; i < gpu_count; i++) {
    cudaSetDevice(i);
    init_gpu_for_device(i);
}
```

**Notes:**
- Affects all subsequent CUDA calls in this thread
- Thread-safe, but context switching has overhead
- Required before device-specific operations

---

### cudaGetDeviceProperties
```c
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device);
```

**Parameters:**
- `prop`: Pointer to cudaDeviceProp structure
- `device`: Device index

**Use Case:** UMC - Query GPU capabilities and memory size

**Example:**
```c
cudaDeviceProp props[MAX_GPUS];
for (int i = 0; i < gpu_count; i++) {
    cudaGetDeviceProperties(&props[i], i);
    vram_budgets[i] = props[i].totalGlobalMem;
}
```

**Key cudaDeviceProp Fields:**
| Field | Description | UMC Relevance |
|-------|-------------|---------------|
| `totalGlobalMem` | Total VRAM in bytes | Budget calculation |
| `multiProcessorCount` | Number of SMs | Occupancy estimation |
| `clockRate` | Core clock in Hz | Performance modeling |
| `memoryClockRate` | Memory clock in Hz | Bandwidth estimation |
| `pciBusID` | PCIe bus ID | Topology detection |
| `pciDeviceID` | PCIe device ID | Device identification |

---

## Unified Memory APIs

### cudaMemPrefetchAsync
```c
cudaError_t cudaMemPrefetchAsync(const void* devPtr, size_t count,
                                 int dstDevice, cudaStream_t stream = 0);
```

**Parameters:**
- `devPtr`: Pointer to managed memory
- `count`: Size in bytes (0 for entire allocation)
- `dstDevice`: Target device ID (or `cudaCpuDeviceId` for CPU)
- `stream`: CUDA stream (optional)

**Use Case:** UMC - Prefetch tensors before GPU execution

**Example:**
```c
// UMC prefetch before use
cudaMemPrefetchAsync(model_weights, size, target_gpu, 0);
cudaStreamSynchronize(0);  // Wait for migration
```

**Notes:**
- Must be called before GPU access
- Asynchronous with stream
- Page faults cause implicit prefetch (with latency penalty)

---

### cudaMemAdvise
```c
cudaError_t cudaMemAdvise(const void* devPtr, size_t count,
                          cudaMemoryAdviseKind kind, int device);
```

**Parameters:**
- `devPtr`: Pointer to memory
- `count`: Size in bytes
- `kind`: Advice type
- `device`: Device index

**cudaMemoryAdviseKind Values:**
| Constant | Purpose |
|----------|---------|
| `cudaMemAdviseSetPreferredLocation` | Set preferred device |
| `cudaMemAdviseSetAccessedBy` | Set accessed-by device |
| `cudaMemAdviseSetReadMostly` | Mark as read-mostly |
| `cudaMemAdviseUnsetReadMostly` | Clear read-mostly flag |
| `cudaMemAdviseSetAccessedBy` | Set accessed-by for all devices |

**Use Case:** UMC - Optimize memory placement hints

**Example:**
```c
// UMC mark model weights as read-mostly
cudaMemAdvise(weights, size, cudaMemAdviseSetPreferredLocation, gpu);
cudaMemAdvise(weights, size, cudaMemAdviseSetAccessedBy, gpu);
```

---

## Memory Pool APIs (CUDA 11.2+)

### cudaMemPoolCreate / cudaMemPoolDestroy
```c
cudaError_t cudaMemPoolCreate(cudaMemPool_t* pool, const cudaMemPoolProps* props);
cudaError_t cudaMemPoolDestroy(cudaMemPool_t pool);
```

**Use Case:** UMC - Create per-GPU memory pools for budgeting

**Example:**
```c
// UMC pool creation
cudaMemPool_t pool;
cudaMemPoolProps props = {0};
props.type = cudaMemoryPoolTypeLifetime;
cudaMemPoolCreate(&pool, &props);

// Set allocation limit to GPU budget
size_t limit = gpu_budget_bytes;
cudaMemPoolSetAttribute(pool, cudaMemPoolAttrAllocationLimit, &limit);
```

---

### cudaMemPoolSetAttribute / cudaMemPoolGetAttribute
```c
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr,
                                    const void* value);
cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr,
                                    void* value);
```

**cudaMemPoolAttr Values:**
| Constant | Description |
|----------|-------------|
| `cudaMemPoolAttrAllocationLimit` | Maximum allocation size |
| `cudaMemPoolAttrReleaseLimit` | Minimum free bytes to release |
| `cudaMemPoolAttrBlockSurvivalLimit` | Block reuse policy |
| `cudaMemPoolAttrScheduleTimeout` | Async operation timeout |

**Use Case:** UMC - Configure memory budget limits

---

### cudaMemPoolAlloc / cudaMemPoolFree
```c
cudaError_t cudaMemPoolAlloc(void** ptr, cudaMemPool_t pool, size_t size,
                             cudaMemAllocationType type, cudaStream_t stream = 0);
cudaError_t cudaMemPoolFree(void* ptr, cudaStream_t stream = 0);
```

**Use Case:** UMC - Stream-ordered memory allocation

---

### cudaMemPoolGetInfo
```c
cudaError_t cudaMemPoolGetInfo(cudaMemPool_t pool, size_t* free,
                               size_t* retained, size_t* allocated);
```

**Parameters:**
- `free`: Free memory in pool
- `retained`: Memory retained to device
- `allocated`: Total allocated memory

**Use Case:** UMC - Query pool statistics for allocation decisions

---

## Peer-to-Peer APIs

### cudaDeviceCanAccessPeer
```c
cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peer);
```

**Parameters:**
- `canAccessPeer`: Output: 1 if peer accessible, 0 otherwise
- `device`: Device to check
- `peer`: Peer device to check

**Use Case:** UMC - Check P2P capability before enabling

**Example:**
```c
int can_access;
cudaDeviceCanAccessPeer(&can_access, gpu_a, gpu_b);
if (can_access) {
    enable_p2p_between_gpus(gpu_a, gpu_b);
}
```

---

### cudaDeviceEnablePeerAccess
```c
cudaError_t cudaDeviceEnablePeerAccess(int peer, unsigned int flags = 0);
```

**Parameters:**
- `peer`: Peer device index to enable access to
- `flags`: Optional flags (currently must be 0)

**Use Case:** UMC - Enable inter-GPU memory access

---

## Stream APIs

### cudaStreamCreate / cudaStreamDestroy
```c
cudaError_t cudaStreamCreate(cudaStream_t* stream);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
```

**Use Case:** UMC - Create streams for overlapping operations

**Example:**
```c
// UMC per-GPU streams for concurrent operations
cudaStream_t compute_stream[MAX_GPUS];
cudaStream_t comm_stream[MAX_GPUS];

for (int i = 0; i < gpu_count; i++) {
    cudaSetDevice(i);
    cudaStreamCreate(&compute_stream[i]);
    cudaStreamCreate(&comm_stream[i]);
}
```

---

### cudaStreamSynchronize
```c
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
```

**Use Case:** UMC - Wait for prefetch completion

---

## Event APIs

### cudaEventCreate / cudaEventRecord / cudaEventSynchronize / cudaEventElapsedTime
```c
cudaError_t cudaEventCreate(cudaEvent_t* event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = 0);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t stop);
```

**Use Case:** UMC - Measure memory transfer performance for diagnostics

---

## Driver APIs (via CUDA Driver API)

### cuMemPoolCreate (Driver API)
```c
CUresult cuMemPoolCreate(CUmemPool* memPool, const CUmemPoolProps* props);
```

**Use Case:** UMC - Advanced memory pool configuration

---

## NVLink-Specific APIs

### NVLink Topology Query (External)
```c
// Through NVML or nvidia-ml-py
nvmlDeviceGetNvLinkCapability(handle, link_index, &capability);
nvmlDeviceGetNvLinkState(handle, link_index, &state);
```

**Use Case:** UMC - Detect NVLink for optimal placement decisions

---

## PYNVML Integration (Python)

### Physical Memory Query
```python
import pynvml

def get_physical_vram(device_idx):
    """Get physical VRAM via NVML for UMC validation"""
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    return {
        'free': mem_info.free,
        'total': mem_info.total,
        'used': mem_info.used
    }
```

### Thermal/Utilization Query
```python
def get_gpu_utilization(device_idx):
    """Get GPU metrics for UMC balancing"""
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # Watts
    
    return {'utilization': util.gpu, 'temperature': temp, 'power': power}
```

---

## Summary Table: UMC-Relevant APIs

| API | Category | UMC Integration Point |
|-----|----------|----------------------|
| `cudaMalloc` | Memory | Per-GPU buffer allocation |
| `cudaMallocManaged` | Memory | Unified virtual pool |
| `cudaMemcpyPeer` | Memory | Inter-GPU transfers |
| `cudaMemGetInfo` | Memory | Memory quota queries |
| `cudaSetDevice` | Device | Context switching |
| `cudaGetDeviceProperties` | Device | GPU discovery |
| `cudaMemPrefetchAsync` | Unified Memory | Prefetch before use |
| `cudaMemAdvise` | Unified Memory | Placement hints |
| `cudaMemPoolCreate` | Memory Pool | Budget-enforced pools |
| `cudaMemPoolSetAttribute` | Memory Pool | Allocation limits |
| `cudaMemPoolAlloc` | Memory Pool | Stream-ordered alloc |
| `cudaDeviceCanAccessPeer` | P2P | Topology detection |
| `cudaDeviceEnablePeerAccess` | P2P | Enable P2P access |
| `cudaStreamCreate` | Stream | Overlap computation/comm |
| `pynvml` | External | Physical memory validation |