# CUDA Programming Guide - Knowledge Extraction
**Source:** cuda-programming-guide.pdf, cuda-programming-guide (1).pdf

## Overview
Comprehensive reference for CUDA C++ programming, covering memory hierarchy, streams, unified memory, and multi-GPU programming patterns.

## Memory Hierarchy

### Global Memory
- Maximum capacity, highest latency (400-800 cycles)
- Peak bandwidth: 140 GB/s
- Accessible by all threads
- Coalesced access patterns critical for performance

### Shared Memory
- Low latency (0-2 cycles), high bandwidth (38-44 GB/s per MP)
- Limited size per multiprocessor
- Per-block scope - must be dynamically allocated across blocks for large usage
- Bank conflicts cause serialization

### Constant Memory
- Cached, optimized for broadcast patterns
- Read-only from kernels
- 64KB total, 8KB per warp

### Texture Memory
- Cached, optimized for 2D spatial locality
- Read-only from kernels
- Normalized coordinates support

### Register Memory
- Lowest latency, thread-private
- Limited per-thread allocation
- High bandwidth when available

## Unified Memory and UVA

### Unified Virtual Addressing (UVA)
- Single virtual address space across CPU and all GPUs
- CPU pointers and GPU pointers share same address space
- Enables pointer casting between host and device

### Unified Memory Benefits
```c
// Single allocation accessible from both CPU and GPU
void* ptr;
cudaMallocManaged(&ptr, size);

// CPU can access directly
*((float*)ptr) = 1.0f;

// GPU kernel can access directly
kernel<<<blocks, threads>>>(ptr);

// Automatic page migration
```

### Page Migration Engine (PME)
- Hardware feature for automatic page migration between CPU and GPU
- Zero-copy memory sharing
- Performance: ~10-20 GB/s for peer-to-peer transfers via PME

### Managed Memory Access Patterns
```c
// Prefetch to target device before access
cudaMemPrefetchAsync(ptr, size, device, stream);

// Advise on memory access patterns
cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, device);
cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy, device);
```

## Multi-GPU Memory Management

### Memory Pools (cudaMemPool)
CUDA 11.2+ introduces memory pools for fine-grained allocation control:

```c
cudaMemPool_t pool;
cudaMemPoolCreate(&pool, 0);

// Set allocation limits
size_t limit = 8ULL * 1024 * 1024 * 1024;  // 8GB
cudaMemPoolSetAttribute(pool, cudaMemPoolAttrAllocationLimit, &limit);

// Stream-ordered allocation
cudaMemPoolAlloc(&ptr, pool, size, cudaMemAllocationTypePinned, stream);
```

### Oversubscription
```c
// Enable oversubscription for allocations larger than physical memory
cudaMemPoolCtorFlags flags = cudaMemPoolCtorFlagEnableOversubscription;
cudaMemPoolCreate(&pool, props);
```

### Peer-to-Peer Memory Access
```c
// Check P2P capability
int canAccess;
cudaDeviceCanAccessPeer(&canAccess, device0, device1);

// Enable P2P access
cudaSetDevice(device0);
cudaDeviceEnablePeerAccess(device1, 0);

cudaSetDevice(device1);
cudaDeviceEnablePeerAccess(device0, 0);

// Direct P2P memory copy
cudaMemcpyPeer(dst, dev0, src, dev1, size, stream);
```

## Streams and Concurrency

### Stream Ordering
Operations in the same stream execute sequentially:
```c
cudaStream_t stream1, stream2;
cudaStreamCreate(&stream1);
cudaStreamCreate(&stream2);

// These execute in parallel (different streams)
kernel<<<blocks, threads, 0, stream1>>>(data1);
kernel<<<blocks, threads, 0, stream2>>>(data2);

// These execute sequentially (same stream)
cudaMemcpyAsync(dst1, src1, size, cudaMemcpyHostToDevice, stream1);
kernel<<<blocks, threads, 0, stream1>>>(data1);  // Waits for copy
```

### Concurrent Kernel Execution
- Requires same compute capability
- Requires memory dependency analysis
- Launch bounds checking for occupancy

## Device Properties and Topology

### Device Query
```c
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, device);

// Key properties for UMC
prop.totalGlobalMem      // Total VRAM
prop.multiProcessorCount // SM count
prop.clockRate           // Core clock
prop.memoryClockRate     // Memory clock
prop.memoryBusWidth      // Memory bus width
prop.l2CacheSize         // L2 cache size
```

### Topology Discovery
```c
// NVLink connectivity
for (int i = 0; i < device_count; i++) {
    int isNvLinkConnected;
    cudaDeviceCanAccessPeer(&isNvLinkConnected, device, i);
}

// PCIe topology
cudaDeviceProp prop0, prop1;
cudaGetDeviceProperties(&prop0, device0);
cudaGetDeviceProperties(&prop1, device1);
// Compare bus IDs for same root complex
```

## Performance Considerations

### Memory Bandwidth Utilization
```c
// Coalesced global memory access (128-byte transactions)
// Good: consecutive threads access consecutive addresses
__global__ void good_kernel(float* arr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    arr[idx] = idx;  // Coalesced
}

// Bad: strided access
__global__ void bad_kernel(float* arr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    arr[idx * stride] = idx;  // Strided - uncoalesced
}
```

### Occupancy Optimization
```c
// Query theoretical occupancy
int minGridSize, blockSize;
cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, kernel, 0, 0);

// Optimize register usage
// Too few: under-utilize SM
// Too many: limit concurrency
```

## Key Takeaways for UMC v4

### Memory Management
1. **Unified Memory enables virtual pool abstraction** - single address space across GPUs
2. **Memory Pools provide fine-grained control** - essential for per-GPU budgeting
3. **P2P requires explicit enablement** - UMC must set up before inter-GPU transfers
4. **Oversubscription allows RAM/pagefile fallback** - critical for large model support

### Multi-GPU Strategies
1. **Prefetch must be explicit** - `cudaMemPrefetchAsync()` to target device
2. **Streams enable overlapping** - computation with memory operations
3. **Context switching affects queries** - set device before memory checks
4. **Topology matters for bandwidth** - NVLink > PCIe, same root complex required

### Integration Points
1. **Device enumeration before allocation** - UMC discovers GPUs at startup
2. **Memory accounting challenges** - native hooks return unified stats, not per-device
3. **Physical vs Virtual memory** - UMC tracks both for accurate placement
4. **P2P topology discovery** - required for optimal model sharding