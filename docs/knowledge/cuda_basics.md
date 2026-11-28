# CUDA Basics - Knowledge Extraction

**Source:** `01-CUDA-C-Basics.pdf`

## Overview

CUDA (Compute Unified Device Architecture) is NVIDIA's parallel computing platform and programming model. This document extracts core concepts relevant to UMC v4 multi-GPU memory management.

## Core Concepts

### 1. Device Abstraction

- **cudaDevice_t**: Logical representation of a physical GPU
- **Device enumeration**: `cudaGetDeviceCount()` returns number of available GPUs
- **Device properties**: `cudaDeviceGetAttribute()` queries hardware capabilities

### 2. Memory Hierarchy

| Memory Type | Latency | Bandwidth | Scope |
|-------------|---------|-----------|-------|
| Global Memory | Highest | Highest | All threads |
| Shared Memory | Low | High | Thread block |
| Constant Memory | Low | High | Cached, all threads |
| Texture Memory | Low | Medium | Cached, optimized for 2D |
| Registers | Lowest | Highest | Thread private |

### 3. Virtual Memory and Unified Memory

- **Unified Memory (UM)**: Single memory space accessible from CPU and GPU
- **Page Migration Engine (PME)**: Hardware feature for automatic page migration
- **cudaMallocManaged()**: Allocates unified memory
- **cudaMemPrefetchAsync()**: Prefetches data to target device

### 4. Context Management

- **cudaCtxCreate()**: Creates CUDA context for a device
- **cudaSetDevice()**: Sets active device for current thread
- **cudaDeviceSynchronize()**: Blocks until all preceding operations complete

## API Reference (Key Functions)

### Device Management

```c
cudaError_t cudaGetDeviceCount(int *count);
cudaError_t cudaGetDevice(int *device);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp *prop, int device);
```

### Memory Management

```c
cudaError_t cudaMalloc(void **devPtr, size_t size);
cudaError_t cudaMallocManaged(void **devPtr, size_t size, unsigned int flags);
cudaError_t cudaFree(void *devPtr);
cudaError_t cudaMemcpy(void *dst, const void *src, size_t count, cudaMemcpyKind kind);
```

### Unified Memory Functions

```c
cudaError_t cudaMemPrefetchAsync(const void *devPtr, size_t count, int dstDevice, cudaStream_t stream = 0);
cudaError_t cudaMemAdvise(const void *devPtr, size_t count, cudaMemoryAdviseKind kind, int device);
```

## Multi-GPU Considerations

### Peer-to-Peer (P2P) Access

- Required for direct GPU-to-GPU memory transfers
- Enable with `cudaDeviceEnablePeerAccess()`
- Check capability with `cudaDeviceCanAccessPeer()`

### NVLink Topology

- High-bandwidth interconnect between GPUs
- Automatic when available
- Performance benefits over PCIe for multi-GPU workloads

## Integration Points for UMC

### Device Detection

```c
// Detect available GPUs
int device_count;
cudaGetDeviceCount(&device_count);

// Query each device
for (int i = 0; i < device_count; i++) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, i);
    // prop.totalGlobalMem, prop.multiProcessorCount, etc.
}
```

### Memory Query

```c
// Get physical memory info
size_t free, total;
cudaMemGetInfo(&free, &total);

// Per-device memory (via PynVML or torch.cuda.mem_get_info with device context)
```

### Context Switching

```c
// Switch context for memory queries
cudaSetDevice(device_idx);
cudaMemGetInfo(&free, &total);
```

## Key Takeaways for UMC v4

1. **Device enumeration** must happen before any allocation
2. **Memory queries** are context-dependent - use `cudaSetDevice()` before querying
3. **Unified Memory** enables flexible allocation strategies but requires careful prefetch
4. **P2P awareness** is critical for multi-GPU data transfer performance
5. **Memory accounting** differs between physical (actual) and virtual (managed) memory