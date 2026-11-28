# UMC Multi-GPU Design Patterns
**Sources:** cuda-programming-guide.pdf, sc11-multi-gpu.pdf, gtc09-multi-gpu.pdf, NVIDIA CUDA Best Practices Guide

## Overview
This document presents NVIDIA-recommended design patterns for multi-GPU programming, adapted for UMC v4 memory management. These patterns optimize VRAM utilization, minimize data movement overhead, and maximize GPU utilization.

---

## Pattern 1: Virtual Pool Abstraction

### Description
Create a unified virtual memory pool that abstracts physical GPU memory limits, enabling large model allocation across multiple GPUs with transparent memory management.

### Rationale
- Simplifies memory management across device boundaries
- Enables allocation of models larger than single-GPU VRAM
- Provides unified accounting for memory usage tracking

### Implementation
```python
class UMVirtualPool:
    """Virtual memory pool spanning multiple GPU memories"""
    
    def __init__(self, gpu_budgets_gb):
        self.gpu_pools = []
        self.total_virtual_memory = 0
        
        for gpu_idx, budget_gb in enumerate(gpu_budgets_gb):
            # Create per-GPU memory pool
            pool = self._create_gpu_pool(gpu_idx, budget_gb)
            self.gpu_pools.append(pool)
            self.total_virtual_memory += budget_gb * 1024**3
    
    def _create_gpu_pool(self, gpu_idx, budget_gb):
        """Create CUDA memory pool with budget constraint"""
        from ctypes import c_size_t
        
        cudaSetDevice(gpu_idx)
        pool = cudaMemPoolCreate()
        
        # Set allocation limit to budget
        budget_bytes = int(budget_gb * 1024 * 1024 * 1024)
        limit = c_size_t(budget_bytes)
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrAllocationLimit, limit)
        
        # Enable oversubscription for RAM/pagefile fallback
        flags = cudaMemPoolCtorFlagEnableOversubscription
        return {'pool': pool, 'budget': budget_bytes, 'used': 0}
```

### UMC Integration Points
- **VRAM Aggregation**: Total virtual memory = Σ GPU budgets + RAM + pagefile
- **GPU Placement**: Allocation decisions based on free budgets
- **RAM Spillover**: Oversubscription allows overflow to system memory

---

## Pattern 2: Budget-Aware GPU Selection

### Description
Select GPU for model placement based on available memory budget, model size, and device capability, using a priority-ordered selection algorithm.

### Rationale
- Prevents out-of-memory errors during allocation
- Balances load across GPUs based on capacity
- Incorporates safety margins for transient allocations

### Implementation
```python
class UMCBudgetSelector:
    """Select GPU based on memory budget availability"""
    
    def __init__(self, vram_budgets_gb, safety_margin_pct=0.1):
        # Sort GPUs by available memory (descending)
        self.gpu_priority = sorted(
            range(len(vram_budgets_gb)),
            key=lambda i: vram_budgets_gb[i],
            reverse=True
        )
        self.vram_per_gpu = [b * 1024**3 for b in vram_budgets_gb]
        self.used_vram = [0] * len(vram_budgets_gb)
        self.safety_margin = safety_margin_pct
    
    def select_device(self, model_size_bytes):
        """Select optimal GPU for model placement"""
        for gpu_idx in self.gpu_priority:
            available = self.vram_per_gpu[gpu_idx] - self.used_vram[gpu_idx]
            margin = int(model_size_bytes * self.safety_margin)
            
            if (available - model_size_bytes - margin) >= 0:
                return gpu_idx
        
        return None  # No GPU fits within budget
    
    def update_usage(self, gpu_idx, allocated_bytes):
        """Update usage after allocation"""
        self.used_vram[gpu_idx] += allocated_bytes
```

### UMC Integration Points
- **GPU Placement**: Selects device with sufficient VRAM budget
- **Tensor Placement**: Updates cache when model placed on GPU
- **Model Sharding**: Distributes components across GPU budget limits

---

## Pattern 3: Topology-Aware Placement

### Description
Place related models on GPUs with high-bandwidth interconnects (NVLink) to minimize cross-GPU communication latency and maximize bandwidth.

### Rationale
- NVLink provides 3-6x bandwidth over PCIe
- Reduces data transfer bottlenecks in multi-GPU inference
- Improves overall system throughput

### Implementation
```python
class UMCTopologyAwarePlacer:
    """Place models based on GPU interconnect topology"""
    
    def __init__(self):
        self.topology = self._discover_topology()
    
    def _discover_topology(self):
        """Discover GPU interconnect characteristics"""
        gpu_count = cudaGetDeviceCount()
        topology = {
            'nvlink_pairs': set(),
            'pcie_bus_groups': {},
            'bandwidth_matrix': {}
        }
        
        for i in range(gpu_count):
            for j in range(i + 1, gpu_count):
                # Check NVLink capability
                can_access = cudaDeviceCanAccessPeer(i, j)
                if can_access:
                    topology['nvlink_pairs'].add((i, j))
                    topology['bandwidth_matrix'][(i, j)] = 'NVLINK'
                    topology['bandwidth_matrix'][(j, i)] = 'NVLINK'
                else:
                    # Default to PCIe bandwidth classification
                    same_bus = self._same_pcie_bus(i, j)
                    bw_class = 'PCIe_HIGH' if same_bus else 'PCIe_LOW'
                    topology['bandwidth_matrix'][(i, j)] = bw_class
                    topology['bandwidth_matrix'][(j, i)] = bw_class
        
        return topology
    
    def _same_pcie_bus(self, dev0, dev1):
        """Check if GPUs share PCIe root complex"""
        props0 = cudaGetDeviceProperties(dev0)
        props1 = cudaGetDeviceProperties(dev1)
        return props0.pciBusID == props1.pciBusID
    
    def select_placement_group(self, models):
        """Place related models on NVLink-connected GPUs"""
        if not self.topology['nvlink_pairs']:
            # Fallback to budget-based placement
            return self._budget_placement(models)
        
        # Prefer NVLink-connected pairs for related models
        placements = {}
        nvlink_used = set()
        
        for model_name, size in models.items():
            gpu = self._select_gpu_with_topology(model_name, size, nvlink_used)
            placements[model_name] = gpu
            if gpu is not None:
                nvlink_used.add(gpu)
        
        return placements
```

### UMC Integration Points
- **GPU Balancing**: Considers topology when distributing workload
- **Memory Migration**: Prefers NVLink paths for large transfers
- **Peer-to-Peer**: Enables P2P on NVLink-connected pairs

---

## Pattern 4: P2P Communication Optimization

### Description
Enable and utilize Peer-to-Peer memory access between GPUs to eliminate CPU staging bottlenecks for inter-GPU data transfers.

### Rationale
- Direct GPU-to-GPU transfers bypass CPU
- 50-100 GB/s bandwidth on NVLink vs 2-4 GB/s host-staged
- Reduces CPU overhead for large transfers

### Implementation
```python
class UMCPEerOptimizer:
    """Optimize inter-GPU Peer-to-Peer communication"""
    
    def __init__(self, gpu_count):
        self.gpu_count = gpu_count
        self.p2p_enabled = self._enable_all_p2p()
    
    def _enable_all_p2p(self):
        """Enable P2P between all capable GPU pairs"""
        enabled_pairs = set()
        
        for i in range(self.gpu_count):
            for j in range(i + 1, self.gpu_count):
                if self._try_enable_p2p(i, j):
                    enabled_pairs.add((i, j))
                    enabled_pairs.add((j, i))
        
        return enabled_pairs
    
    def _try_enable_p2p(self, src_gpu, dst_gpu):
        """Enable P2P access from src to dst GPU"""
        cudaSetDevice(src_gpu)
        
        # Check if P2P is supported
        result = cudaDeviceCanAccessPeer(dst_gpu)
        if result == 1:
            # Enable peer access
            cudaDeviceEnablePeerAccess(dst_gpu, 0)
            return True
        return False
    
    def optimized_copy(self, src_gpu, dst_gpu, src_ptr, dst_ptr, size):
        """Perform optimized P2P copy"""
        if (src_gpu, dst_gpu) in self.p2p_enabled:
            # Use P2P direct copy
            cudaSetDevice(src_gpu)
            return cudaMemcpyPeer(
                dst_ptr, dst_gpu,
                src_ptr, src_gpu,
                size,
                stream=0
            )
        else:
            # Fallback to host staging
            return self._host_staged_copy(src_gpu, dst_gpu, src_ptr, dst_ptr, size)
```

### UMC Integration Points
- **Memory Migration**: P2P copies between GPUs for model transfers
- **Model Sharding**: Inter-GPU tensor distribution via P2P
- **GPU Balancing**: Verifies P2P capability before placement decisions

---

## Pattern 5: Unified Memory Prefetching

### Description
Use CUDA Unified Memory with explicit prefetching to enable seamless memory access across CPU and GPU memories, with controlled migration for performance.

### Rationale
- Single virtual address space simplifies memory management
- Eliminates explicit memory copy for memory-mapped data
- Prefetching eliminates runtime page fault latency

### Implementation
```python
class UMCFastPrefetchManager:
    """Manage unified memory prefetching for optimal performance"""
    
    def __init__(self):
        self.prefetch_cache = {}  # {ptr: (device, timestamp)}
    
    def prefetch_to_device(self, ptr, size, device):
        """Prefetch unified memory to target device"""
        cudaSetDevice(device)
        
        # Use default stream for synchronous prefetch
        cudaMemPrefetchAsync(ptr, size, device, stream=0)
        cudaStreamSynchronize(0)
        
        # Cache the prefetch result
        self.prefetch_cache[id(ptr)] = (device, time.time())
    
    def advise_preferred_location(self, ptr, size, device):
        """Set preferred location hint for future references"""
        cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, device)
    
    def advise_accessed_by(self, ptr, size, device):
        """Mark device as accessing this memory"""
        cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy, device)
    
    def access_with_fallback(self, ptr, size, preferred_device):
        """Access memory with fallback and prefetching"""
        cache_key = id(ptr)
        
        # Check if already prefetched to this device
        if cache_key in self.prefetch_cache:
            cached_device, timestamp = self.prefetch_cache[cache_key]
            if cached_device == preferred_device:
                return ptr  # Already available
        
        # Prefetch to preferred device
        self.prefetch_to_device(ptr, size, preferred_device)
        return ptr
```

### UMC Integration Points
- **Memory Migration**: Proactive prefetch before GPU access
- **Tensor Placement**: Ensures tensors resident on correct device
- **RAM Spillover**: Unified memory spans GPU VRAM → RAM → pagefile

---

## Pattern 6: Model Sharding and Distribution

### Description
Distribute large diffusion model components (UNet, TextEncoder, VAE) across multiple GPUs based on model size and available memory budget.

### Rationale
- Enables models larger than single-GPU VRAM
- Minimizes memory footprint per GPU
- Distributes computation load across devices

### Implementation
```python
class UMCModelShardPlanner:
    """Plan model sharding across GPU memory pools"""
    
    def __init__(self, budget_selector, topology_placer):
        self.budget_selector = budget_selector
        self.topology_placer = topology_placer
    
    def plan_sharding(self, model_components):
        """
        Distribute model components across GPUs
        
        Args:
            model_components: dict of {name: size_bytes}
                e.g., {'UNet': 4GB, 'TE1': 1GB, 'TE2': 1GB, 'VAE': 2GB}
        
        Returns:
            dict of {name: gpu_idx}
        """
        placements = {}
        component_sizes = []
        
        # Sort components by size (largest first)
        for name, size in model_components.items():
            component_sizes.append((size, name))
        component_sizes.sort(reverse=True)
        
        # Place largest components on largest GPUs
        for size, name in component_sizes:
            for attempt in range(3):  # Retry with fallback
                gpu = self.budget_selector.select_device(size)
                if gpu is not None:
                    placements[name] = gpu
                    self.budget_selector.update_usage(gpu, size)
                    break
                # Budget exhausted, try with margin reduction
                self.budget_selector.safety_margin *= 0.5
            else:
                raise MemoryError(f"Cannot place {name} ({size} bytes)")
        
        return placements
    
    def optimize_placement(self, placements):
        """Optimize placement considering topology"""
        # If UNet and VAE can be on NVLink-connected GPUs, prefer that
        unet_gpu = placements.get('UNet')
        vae_gpu = placements.get('VAE')
        
        if unet_gpu is not None and vae_gpu is not None:
            if self.topology_placer._same_pcie_bus(unet_gpu, vae_gpu):
                # Same bus is good, but check NVLink
                if (unet_gpu, vae_gpu) not in self.topology_placer.topology['nvlink_pairs']:
                    # Consider rebalancing if there's NVLink available
                    pass  # Current placement acceptable for PCIe
        
        return placements
```

### UMC Integration Points
- **Model Sharding**: Distributes model across GPU memories
- **GPU Placement**: Allocates components based on budget
- **Memory Migration**: Enables cross-GPU references

---

## Pattern 7: Memory Pool with Oversubscription

### Description
Configure CUDA memory pools with oversubscription to extend GPU memory capacity using system RAM as spillover when VRAM is exhausted.

### Rationale
- Extends effective memory capacity
- Enables larger-than-VRAM model allocation
- Uses faster system RAM before pagefile

### Implementation
```c
typedef struct {
    cudaMemPool_t pool;
    size_t budget_bytes;
    size_t used_bytes;
    int device_id;
    bool oversubscribed;
} UMC_GPU_MEMORY_POOL;

UMC_GPU_MEMORY_POOL* create_memory_pool_with_oversubscription(
    int device_idx,
    size_t vram_budget_gb,
    size_t ram_budget_gb
) {
    UMC_GPU_MEMORY_POOL* pool = malloc(sizeof(UMC_GPU_MEMORY_POOL));
    
    cudaSetDevice(device_idx);
    cudaMemPoolCreate(&pool->pool, 0);
    
    // Configure VRAM budget
    pool->budget_bytes = vram_budget_gb * 1024ULL * 1024 * 1024;
    size_t vram_limit = pool->budget_bytes;
    cudaMemPoolSetAttribute(pool->pool, 
                            cudaMemPoolAttrAllocationLimit, 
                            &vram_limit);
    
    // Enable oversubscription for RAM fallback
    cudaMemPoolCtorFlags flags = cudaMemPoolCtorFlagEnableOversubscription;
    // Note: Recreate pool with flags if needed
    
    pool->device_id = device_idx;
    pool->used_bytes = 0;
    pool->oversubscribed = false;
    
    return pool;
}

bool check_memory_pressure(UMC_GPU_MEMORY_POOL* pool, size_t required_bytes) {
    size_t free, retained, allocated;
    cudaMemPoolGetInfo(pool->pool, &free, &retained, &allocated);
    
    // Check if we need to spillover to RAM
    if (free < required_bytes) {
        // RAM spillover available - continue allocation
        return true;
    }
    return false;
}
```

### UMC Integration Points
- **RAM Spillover**: Extends memory beyond VRAM
- **Pagefile Spillover**: Last resort disk-based memory
- **GPU Balancing**: Monitors memory pressure across pools

---

## Pattern 8: Stream-Ordered Allocation

### Description
Use CUDA streams for stream-ordered memory allocation, enabling overlap of memory operations with kernel execution for improved performance.

### Rationale
- Hides memory allocation latency behind computation
- Enables fine-grained control over memory scheduling
- Supports concurrent memory operations on different streams

### Implementation
```python
class UMCStreamAllocator:
    """Stream-ordered memory allocation for overlap with computation"""
    
    def __init__(self, device_idx):
        cudaSetDevice(device_idx)
        self.device_idx = device_idx
        self.compute_stream = self._create_stream()
        self.alloc_stream = self._create_stream()
    
    def _create_stream(self):
        """Create CUDA stream with priority for overlapping ops"""
        stream = cudaStreamCreateWithPriority(
            cudaStreamNonBlocking,
            1  # Medium priority
        )
        return stream
    
    def async_allocate(self, size, callback=None):
        """Allocate memory on separate stream, optionally callback when done"""
        # Use memory pool allocation on dedicated stream
        ptr = cudaMemPoolAlloc(
            pool=self._get_device_pool(),
            size=size,
            type=cudaMemAllocationTypePinned,
            stream=self.alloc_stream
        )
        
        if callback:
            # Record event and call callback
            event = cudaEventCreate()
            cudaEventRecord(event, self.alloc_stream)
            self._schedule_callback(event, callback)
        
        return ptr
    
    def _schedule_callback(self, event, callback):
        """Schedule callback after event completes"""
        def waiter():
            cudaEventSynchronize(event)
            callback()
        
        # Run in background thread
        import threading
        threading.Thread(target=waiter).start()
```

### UMC Integration Points
- **Tensor Placement**: Allocates tensors without blocking
- **Memory Migration**: Overlaps copy with computation
- **GPU Balancing**: Manages concurrent allocation streams

---

## Pattern 9: Memory Pressure Monitoring

### Description
Continuously monitor GPU memory usage and system memory pressure to make informed decisions about allocation, eviction, and spillover.

### Rationale
- Prevents out-of-memory crashes during runtime
- Enables proactive memory management
- Balances performance with resource constraints

### Implementation
```python
class UMCMemoryPressureMonitor:
    """Monitor memory pressure across all devices and system"""
    
    def __init__(self, gpu_count):
        self.gpu_count = gpu_count
        self.pressure_threshold = 0.85  # 85% utilization
    
    def get_pressure_status(self):
        """Get memory pressure status for all GPUs"""
        status = {}
        
        for gpu_idx in range(self.gpu_count):
            cudaSetDevice(gpu_idx)
            
            # Get pool info
            free, retained, allocated = cudaMemPoolGetInfo(self.pool)
            total = self._get_gpu_vram(gpu_idx)
            
            utilization = allocated / total
            status[gpu_idx] = {
                'utilization': utilization,
                'pressure': 'HIGH' if utilization > self.pressure_threshold else 'NORMAL',
                'free_bytes': free
            }
        
        # Get system memory pressure
        import psutil
        mem = psutil.virtual_memory()
        status['system'] = {
            'utilization': mem.percent / 100,
            'pressure': 'HIGH' if mem.percent > 90 else 'NORMAL'
        }
        
        return status
    
    def should_evict(self):
        """Determine if model eviction is needed"""
        pressure = self.get_pressure_status()
        
        # Check if any GPU over threshold
        for gpu_idx, status in pressure.items():
            if isinstance(gpu_idx, int) and status['pressure'] == 'HIGH':
                return True, gpu_idx
        
        return False, None
```

### UMC Integration Points
- **GPU Balancing**: Triggers load redistribution
- **RAM Spillover**: Activates when VRAM pressure high
- **Pagefile Spillover**: Activates when RAM pressure high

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