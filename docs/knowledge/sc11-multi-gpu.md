# SC11 Multi-GPU Presentation - Knowledge Extraction
**Source:** sc11-multi-gpu.pdf, sc11-multi-gpu (1).pdf

## Overview
Supercomputing Conference presentation on multi-GPU programming, covering P2P transfers, device management, and performance optimization techniques.

## Direct P2P Memory Transfers

### Performance Comparison
| Transfer Method | Bandwidth (GB/s) | Notes |
|----------------|------------------|-------|
| Peer-to-Peer via IOH | 4-5 | Staged through PCIe when IOH present |
| Same PCIe root complex | 6.6 | Direct P2P without IOH bottleneck |
| Host-staged transfer | 2-4 | CPU as intermediary, higher latency |

### P2P Transfer Requirements
1. **Same PCIe root complex** - GPUs must share PCIe bus architecture
2. **P2P capability enabled** - `cudaDeviceEnablePeerAccess()` called
3. **Stream affinity** - Stream should belong to source GPU for optimal performance

### P2P Best Practices
```c
// Optimize P2P transfers by using correct stream
cudaSetDevice(source_device);
cudaStream_t stream = create_stream_on_device(source_device);

// Higher throughput when stream belongs to source GPU
cudaMemcpyPeerAsync(dst, source_dev, src, dest_dev, size, stream);
```

## Device Management Strategies

### GPU Selection Heuristics
1. **Free Memory**: Select GPU with most available budget
2. **Relative Usage**: Balance load across devices
3. **Device Priority**: Use configured priority order
4. **Model Size**: Larger models prefer GPUs with more memory

### Multi-GPU Memory Pools
```
Virtual Pool = GPU0_Budget + GPU1_Budget + ... + RAM_Budget + Pagefile_Budget

Real allocation respects:
- Per-GPU virtual budgets from pool
- Physical VRAM limits per device
- Memory hierarchy: GPU VRAM → RAM → Pagefile
```

## Memory Management Across Devices

### Allocation Policy
```c
// Device selection based on budget
int select_device_for_allocation(size_t model_size) {
    for (int gpu_idx : GPU_PRIORITY) {
        size_t free, total;
        cudaSetDevice(gpu_idx);
        cudaMemGetInfo(&free, &total);
        
        size_t budget = VRAM_PER_GPU[gpu_idx];
        if ((used[gpu_idx] + model_size + MARGIN) <= budget) {
            return gpu_idx;
        }
    }
    return NO_GPU_AVAILABLE;
}
```

### Inter-GPU Communication
```c
// Copy directly between GPU memories
cudaMemcpyPeer(dst_ptr, dev_idx, src_ptr, src_dev_idx, size, stream);

// Requires:
// 1. P2P enabled between device pair
// 2. Source pointer on source device
// 3. Destination pointer on destination device
```

## Topology Detection and Management

### PCIe Topology
```c
// Query PCIe bus information
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, device);

// Check if devices share root complex
bool same_root_complex(int dev0, int dev1) {
    cudaDeviceProp p0, p1;
    cudaGetDeviceProperties(&p0, dev0);
    cudaGetDeviceProperties(&p1, dev1);
    
    return (p0.pciBusID == p1.pciBusID);
}
```

### NVLink Topology
- NVLink 1.0: 20 GB/s bidirectional per link
- NVLink 2.0: 25 GB/s bidirectional per link
- NVLink 3.0: 50 GB/s bidirectional per link
- NVLink 4.0: 100 GB/s bidirectional per link

## Load Balancing Considerations

### GPU Selection Algorithm
1. Enumerate available GPUs
2. Query free memory per device
3. Apply budget constraints
4. Select device based on priority and availability

### Budget-Based Allocation
```python
def pick_gpu_for_model(model_size_bytes):
    """
    Select optimal GPU for model placement based on:
    - VRAM budget per GPU
    - Current usage
    - Model size requirements
    """
    for gpu_idx in GPU_PRIORITY_ORDER:
        free, total = get_vram(gpu_idx)
        budget = VRAM_PER_GPU[gpu_idx]
        
        if (used[gpu_idx] + model_size_bytes + SAFETY_MARGIN) <= budget:
            return gpu_idx
    
    return None  # No GPU fits within budget
```

## Memory Migration and Prefetching

### Unified Memory Migration
```c
// Prefetch to target device
cudaMemPrefetchAsync(ptr, size, target_device, stream);

// Advise on preferred location
cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, device);
```

### Migration Costs
- Page fault: 10-100 microseconds overhead
- PME migration: 10-20 GB/s bandwidth
- Proactive prefetch eliminates fault penalty

## Key Takeaways for UMC v4

### P2P Memory Access
1. **Enable P2P between GPU pairs** - required before direct transfers
2. **Use source-GPU streams** - higher throughput for P2P copies
3. **Same root complex required** - check PCIe topology before placement

### Memory Budgeting
1. **Virtual pool abstracts physical limits** - single allocation space across GPUs
2. **Per-GPU budgets enforce constraints** - prevent over-allocation
3. **RAM/pagefile spillover extends capacity** - oversubscription for large models

### Device Placement
1. **Topology-aware selection** - consider bandwidth characteristics
2. **Budget-tracked allocation** - virtual vs physical memory accounting
3. **Predictive prefetch** - avoid runtime page faults