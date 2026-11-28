# CUDA Multi-GPU Programming - Knowledge Extraction

**Source:** `cuda-multiple-gpus.pdf`, `Multi-GPU programming with CUDA. A complete guide to NVLink. _ GPGPU.pdf`

## Overview

Multi-GPU programming requires understanding device topology, memory management across devices, and optimal placement strategies for compute workloads.

## Device Topology and NVLink

### NVLink Architecture

- **NVLink 1.0**: 20 GB/s bidirectional per link
- **NVLink 2.0**: 25 GB/s bidirectional per link  
- **NVLink 3.0**: 50 GB/s bidirectional per link
- **NVLink 4.0**: 100 GB/s bidirectional per link

### Topology Discovery

```c
// Query NVLink topology
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, device);

// Check NVLink connectivity
for (int i = 0; i < device_count; i++) {
    int isNvLinkConnected;
    cudaDeviceCanAccessPeer(&isNvLinkConnected, device, i);
}
```

### PCIe vs NVLink

| Feature | PCIe Gen3 x16 | NVLink 2.0 |
|---------|---------------|------------|
| Bandwidth | 16 GB/s bidirectional | 50 GB/s bidirectional |
| Latency | Higher | Lower |
| Use Case | Standard multi-GPU | High-performance multi-GPU |

## Multi-GPU Memory Management

### Memory Placement Strategies

#### Strategy A: Data Parallel
- Same model on each GPU
- Each processes different data batch
- Requires data synchronization

#### Strategy B: Model Parallel (UMC v4 Target)
- Different model components on different GPUs
- UNet (largest) on primary GPU
- VAE and Text Encoders on secondary GPU
- Minimizes memory per device

### Unified Virtual Memory Pool

The UMC approach uses a virtual pool concept:

```
Virtual Pool = GPU0_Budget + GPU1_Budget + ... + RAM_Budget + Pagefile_Budget

Real allocation respects:
- Per-GPU virtual budgets from pool
- Physical VRAM limits per device
- Memory hierarchy: GPU VRAM → RAM → Pagefile
```

## Peer-to-Peer (P2P) Memory Access

### Enabling P2P

```c
// Enable P2P access between GPUs
cudaSetDevice(gpu0);
cudaDeviceEnablePeerAccess(gpu1, 0);

cudaSetDevice(gpu1);
cudaDeviceEnablePeerAccess(gpu0, 0);
```

### Checking P2P Capability

```c
int canAccess;
cudaDeviceCanAccessPeer(&canAccess, device0, device1);
if (canAccess) {
    // P2P transfer possible
}
```

### Direct Memory Copy

```c
// Copy directly between GPU memories
cudaMemcpyPeer(dst, dev0, src, dev1, size, stream);
```

## Memory Transfer Optimization

### Transfer Types

| Transfer Type | Direction | Use Case |
|---------------|-----------|----------|
| `cudaMemcpyHostToDevice` | CPU → GPU | Loading model weights |
| `cudaMemcpyDeviceToHost` | GPU → CPU | Getting results |
| `cudaMemcpyDeviceToDevice` | GPU → GPU | Inter-GPU transfers (requires P2P) |
| `cudaMemcpyPeer` | GPU ↔ GPU | Direct P2P transfers |

### Asynchronous Transfers

```c
// Use streams for overlapping computation and transfer
cudaStream_t stream;
cudaStreamCreate(&stream);

cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream);

// Compute can overlap with transfer
kernel<<<blocks, threads, 0, stream>>>(data);
```

## Load Balancing Considerations

### GPU Selection Heuristics

1. **Free Memory**: Select GPU with most available budget
2. **Relative Usage**: Balance load across devices
3. **Device Priority**: Use configured priority order
4. **Model Size**: Larger models prefer GPUs with more memory

### Budget-Based Allocation

```python
# Pseudo-code for UMC GPU selection
def pick_gpu_for_model(model_size):
    for gpu_idx in GPU_PRIORITY:
        free, total = get_vram(gpu_idx)
        budget = VRAM_PER_GPU[gpu_idx]
        
        if (used + model_size + MARGIN) <= budget:
            return gpu_idx
    
    return None  # No GPU fits
```

## Windows-Specific Considerations

### WDDM (Windows Display Driver Model)

- Limits GPU memory allocation for display purposes
- May throttle allocations above physical limits
- Requires careful memory budget management

### PYNVML for Physical Memory Queries

```python
import pynvml

pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
# mem_info.free, mem_info.total, mem_info.used
```

## Integration Guide for UMC v4

### Physical vs Virtual Memory Tracking

```
Virtual VRAM (what UMC reports):
- Sum of per-GPU budgets
- Virtual pool accounting
- Used for allocation decisions

Physical VRAM (actual hardware):
- Per-GPU memory via NVML
- Real hardware constraints
- Used for diagnostics
```

### Diagnostic Mode Implementation

When `UMC_DEBUG_GPU_PLACEMENT=1`:
1. Query physical VRAM per GPU using NVML
2. Query virtual VRAM using UMC's virtual_view()
3. Compare: Virtual usage shouldn't exceed Physical usage
4. Log discrepancies indicating placement issues

### Memory Hierarchy Enforcement

```
Allocation Decision Flow:
1. Check if model fits in GPU VRAM budget
2. If yes: allocate on GPU
3. If no: check if RAM budget available
4. If yes: fall back to CPU (RAM/pagefile)
5. If no: require eviction
```

## Key Takeaways for UMC v4

1. **NVLink provides 3-6x bandwidth advantage** over PCIe for same-GPU transfers
2. **P2P must be explicitly enabled** between GPU pairs
3. **Memory budget enforcement** must happen at application level when native hooks fall back
4. **Physical VRAM queries essential** for accurate diagnostics (NVIDIA RTX 3060 vs 5060 Ti discrepancy)
5. **Virtual pool statistics** from single-GPU hook appear unified - must track per-device budget manually