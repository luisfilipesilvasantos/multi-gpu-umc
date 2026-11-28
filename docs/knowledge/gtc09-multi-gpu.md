# GTC 2009 Multi-GPU Memory Patterns - Knowledge Extraction
**Source:** 1029_gtc09.pdf

## Overview
Google Technical Conference presentation on GPU memory coalescing, access patterns, and performance optimization techniques for multi-GPU systems.

## Memory Coalescing and Access Patterns

### Coalesced Memory Access
```c
// Best case: 128-byte coalesced transaction
__global__ void coalesced_access(float* arr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Consecutive threads access consecutive addresses
        // Results in single 128-byte transaction per warp
        arr[idx] = arr[idx] * 2.0f;
    }
}
```

### Strided Access Patterns
```c
// Poor case: strided access causes multiple transactions
__global__ void strided_access(float* arr, int n, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Threads access non-consecutive addresses
        // Multiple 128-byte transactions per warp
        arr[idx * stride] = arr[idx * stride] * 2.0f;
    }
}
```

### Memory Pattern Optimization
| Pattern | Transactions | Efficiency |
|---------|-------------|------------|
| Coalesced (stride=1) | 1 per warp | 100% |
| Strided (stride=2) | 2 per warp | 50% |
| Strided (stride=4) | 4 per warp | 25% |

## Multi-GPU Memory Access

### GPU Memory Bandwidth Utilization
```
Single GPU Memory Bandwidth Pathways:
- Global Memory: Load/Store operations
- Constant Memory: Read-only broadcast
- Texture Memory: Cached 2D access
- Shared Memory: Block-local communication

Multi-GPU Considerations:
- P2P bandwidth: 4-6.6 GB/s (PCIe) vs 20-100 GB/s (NVLink)
- Host-staged transfers: 2-4 GB/s via CPU
- Memory consistency: explicit synchronization required
```

### Access Pattern Guidelines for Multi-GPU

#### 1. Minimize Cross-GPU Data Movement
```c
// Bad: Frequent host staging
for (int i = 0; i < n; i++) {
    cudaMemcpy(host, d_gpu0, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(d_gpu1, host, size, cudaMemcpyHostToDevice);
}

// Good: P2P direct transfer
cudaMemcpyPeer(d_gpu1, gpu1, d_gpu0, gpu0, size, stream);
```

#### 2. Align Data for Efficient Transfers
```c
// Ensure alignment for coalesced access
void* aligned_ptr;
cudaMalloc(&aligned_ptr, size);
// CUDA allocations are 256-byte aligned by default
```

## Memory Hierarchy Optimization

### L2 Cache Utilization
```c
// L2 cache is shared across all GPUs
// 1-2MB L2 cache per device, unified for multi-GPU

// Access patterns that benefit L2:
// - Read-mostly patterns
// - Reuse within cache line
// - Temporal locality
```

### Memory Access Order Optimization
```c
// Read coalescing for global memory
__global__ void read_coalesced(const float* __restrict__ input, 
                                float* __restrict__ output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // __restrict__ tells compiler no aliasing
    // Enables better memory instruction scheduling
}
```

## Multi-GPU Memory Management

### Memory Placement Strategy
```
Memory Placement Hierarchy:
1. Primary GPU (cuda:0) - Main compute, UNet for diffusion models
2. Secondary GPU(s) - Viable for:
   - Text encoders (smaller models)
   - VAE decoding (medium models)
   - Cache/storage (non-active models)

Allocation Policy:
- Large models: GPU with most free memory
- Small models: Can share or place on secondary
- Cross-GPU references: Use P2P for efficiency
```

### Memory Pool Configuration for Multi-GPU
```c
// Per-GPU memory pools
cudaMemPool_t pools[MAX_GPUS];

for (int i = 0; i < gpu_count; i++) {
    cudaSetDevice(i);
    cudaMemPoolCreate(&pools[i], 0);
    
    // Set per-pool limits based on GPU capabilities
    size_t pool_limit = VRAM_PER_GPU[i] * GB_BYTES;
    cudaMemPoolSetAttribute(pools[i], cudaMemPoolAttrAllocationLimit, 
                           &pool_limit);
}
```

## Performance Profiling

### Memory Bandwidth Measurement
```c
// Time memory transfers
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start);
cudaMemcpyPeer(dst, dev1, src, dev0, size, 0);
cudaEventRecord(stop);

cudaEventSynchronize(stop);
float ms;
cudaEventElapsedTime(&ms, start, stop);

float bandwidth = (size * 2.0f) / (ms * 1e6);  // Bidirectional, GB/s
```

### Occupancy-Based Optimization
```c
// Find optimal block size for memory-bound kernels
int minGridSize, blockSize;
cudaOccupancyMaxPotentialBlockSize(
    &minGridSize, 
    &blockSize, 
    memory_bound_kernel, 
    0, 
    sharedMemPerBlock
);

// For memory-bound kernels:
// - Larger blocks improve occupancy
// - Shared memory can hide global memory latency
```

## Key Takeaways for UMC v4

### Memory Access Efficiency
1. **Coalesced access is critical** - 4x bandwidth advantage over strided
2. **P2P direct transfers** - 50% faster than host-staging for same-root-complex GPUs
3. **L2 cache benefits** - unified across GPUs, read-mostly patterns excel

### Multi-GPU Memory Strategy
1. **Topology-aware placement** - NVLink > PCIe, same root complex required
2. **Per-GPU pools** - separate budget tracking per device
3. **Budget-based allocation** - virtual pool with per-device constraints

### Integration Points
1. **Memory prefetch on context switch** - eliminate page faults during placement
2. **P2P enablement before transfer** - `cudaDeviceEnablePeerAccess()` required
3. **Profile-guided optimization** - measure actual bandwidth, not theoretical limits