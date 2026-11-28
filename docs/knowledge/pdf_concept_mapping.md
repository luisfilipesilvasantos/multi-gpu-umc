# CUDA PDF Concepts to UMC v4 Integration Mapping

**Purpose:** Maps extracted CUDA knowledge to UMC v4 integration points for implementers.

---

## Document Relationships

| PDF Document | Concepts Extracted | UMC Integration Points |
|--------------|-------------------|----------------------|
| `cuda_basics.md` | Device abstraction, memory hierarchy, allocation | `umc_gpu_diagnostics.py`, `umc_memory_manager.py` |
| `cuda_multi_gpu.md` | P2P, NVLink, topology | `umc_nvml_bridge.py`, `umc_multigpu_tools.py`, `umc_transfer_manager.py` |
| `cuda_memory_pools.md` | CUDA Memory Pools, async allocation | `umc_memory_manager.py`, `umc_cuda_runtime.py` |
| `cuda_c_programming_guide.md` | Streams, memory advice, error handling | `umc_cuda_runtime.py`, `umc_transfer_manager.py` |
| `unified_memory.md` | Unified Memory, page migration | `umc_memory_manager.py`, diagnostic mode |
| `nvml_python_integration.md` | Physical VRAM queries, device monitoring | `umc_nvml_bridge.py`, `umc_gpu_diagnostics.py` |

---

## Concept Mapping Matrix

### 1. Memory Hierarchy & Pool Management

| CUDA Concept | PDF Source | UMC Module | Integration Strategy |
|--------------|------------|------------|---------------------|
| Global Memory | `cuda_c_programming_guide.md` | `umc_memory_manager.py` | Map to virtual VRAM pools |
| CUDA Memory Pool | `cuda_memory_pools.md` | `umc_memory_manager.py` | Set `cudaMemPoolAttrAllocationLimit` per GPU |
| Allocation Limits | `cuda_memory_pools.md` | `umc_memory_manager.py` | Implement `set_budget_limit(device_idx, bytes)` |
| Budget Enforcement | `cuda_memory_pools.md` | `umc_memory_manager.py` | Wrapper around `cudaMemPoolAlloc` |

**Key UMC Function:** `check_allocation_feasible(size_gb, device_idx)` uses physical VRAM for validation.

### 2. Multi-GPU Topology Discovery

| CUDA Concept | PDF Source | UMC Module | Integration Strategy |
|--------------|------------|------------|---------------------|
| P2P Memory Access | `cuda_multi_gpu.md` | `umc_transfer_manager.py` | Enable with `cudaDeviceEnablePeerAccess()` |
| NVLink Connectivity | `cuda_multi_gpu.md` | `umc_multigpu_tools.py` | Query `cudaDeviceCanAccessPeer()` |
| PCIe Topology | `nvml_python_integration.md` | `umc_multigpu_tools.py` | `pynvml.nvmlDeviceGetPcieInfo()` |
| Device Properties | `cuda_basics.md` | `umc_nvml_bridge.py` | `pynvml.nvmlDeviceGetDeviceProperties()` |

**Key UMC Function:** `get_gpu_topology()` returns connectivity graph for transfer optimization.

### 3. Physical vs Virtual Memory Tracking

| CUDA Concept | PDF Source | UMC Module | Integration Strategy |
|--------------|------------|------------|---------------------|
| Physical VRAM | `nvml_python_integration.md` | `umc_nvml_bridge.py` | Primary source for `get_memory_info()` |
| Virtual VRAM Budget | `cuda_memory_pools.md` | `umc_memory_manager.py` | Track allocations against per-GPU limit |
| Memory Discrepancy | `unified_memory.md` | `umc_gpu_diagnostics.py` | Diagnostic mode compares virtual vs physical |
| Page Migration | `unified_memory.md` | N/A | Warning: UMC should NOT use automatic migration |

**Key UMC Function:** `detect_memory_discrepancy(device_idx)` in diagnostic mode.

### 4. Stream & Concurrency Management

| CUDA Concept | PDF Source | UMC Module | Integration Strategy |
|--------------|------------|------------|---------------------|
| CUDA Streams | `cuda_c_programming_guide.md` | `umc_cuda_runtime.py` | `cudaStreamCreate()`, `cudaStreamSynchronize()` |
| Async Memory Copy | `cuda_c_programming_guide.md` | `umc_transfer_manager.py` | `cudaMemcpyAsync()` with stream |
| Copy-Compute Concurrency | `cuda_c_programming_guide.md` | `umc_transfer_manager.py` | Overlap transfers with computation |
| Stream Priorities | `cuda_c_programming_guide.md` | `umc_cuda_runtime.py` | `cudaStreamCreateWithPriority()` |

**Key UMC Function:** `estimate_allocation_time_ms(size, device_idx)` uses stream timing.

### 5. Memory Advice & Prefetch

| CUDA Concept | PDF Source | UMC Module | Integration Strategy |
|--------------|------------|------------|---------------------|
| cudaMemPrefetchAsync | `cuda_c_programming_guide.md` | `umc_transfer_manager.py` | Prefetch before model use |
| cudaMemAdvise | `cuda_c_programming_guide.md` | `umc_transfer_manager.py` | Set preferred location |
| Read-Mostly Advice | `cuda_c_programming_guide.md` | `umc_transfer_manager.py` | Optimize for read-heavy models |
| Page Fault Avoidance | `unified_memory.md` | Diagnostic warning | Detect in `UMC_DEBUG_GPU_PLACEMENT` |

**Key UMC Function:** `perform_prefetch(model_weights, device_idx)` before inference.

---

## Error Handling Patterns

From `cuda_c_programming_guide.md`:

```c
cudaError_t err = cudaMalloc(&ptr, size);
if (err != cudaSuccess) {
    printf("CUDA error: %s\n", cudaGetErrorString(err));
}
```

**Mapped UMC Pattern:**

| Error Type | UMC Handling | Module |
|------------|--------------|--------|
| `cudaErrorMemoryAllocation` | Trigger eviction pipeline | `umc_memory_manager.py` |
| `cudaErrorInvalidDevicePointer` | Log and skip transfer | `umc_transfer_manager.py` |
| `cudaErrorLaunchFailure` | Fallback to CPU | `umc_gpu_scheduler.py` |

---

## Diagnostic Mode Integration Points

### From `nvml_python_integration.md` and `unified_memory.md`:

```
Physical VRAM (NVML) vs Virtual VRAM (UMC Budget)
    ↓
UMC_DEBUG_GPU_PLACEMENT=1
    ↓
GPUDiagnostics.get_device_discrepancy_report()
    ↓
Log: virtual_used > physical_used
Log: virtual_budget > physical_total
```

### Key Diagnostic Functions (Specification):

```python
def get_physical_vram_gb(device_idx: int) -> float:
    """Query actual GPU memory via NVML or fallback."""
    
def get_virtual_budget_gb(device_idx: int) -> float:
    """Get UMC's virtual VRAM budget for device."""
    
def compare_memory_allocation(device_idx: int) -> Dict[str, Any]:
    """Compare virtual vs physical memory state."""
    
def generate_discrepancy_report() -> List[Dict]:
    """Generate full report for all devices."""
```

---

## High-Impact Features for Prioritization

### Tier 1: Critical for Multi-GPU (Must Have)

1. **Physical VRAM Validation** - `umc_nvml_bridge.py:50`
   - Validate virtual budgets against physical VRAM
   - Prevents allocation failures
   - Estimated effort: 2h

2. **P2P Transfer Optimization** - `umc_transfer_manager.py:80`
   - Enable peer access for GPUs on same PCIe root
   - Skip CPU roundtrip for GPU-to-GPU transfers
   - Estimated effort: 3h

3. **Budget Exhaustion Handling** - `umc_memory_manager.py:120`
   - Check RAM/pagefile fallback chains
   - Trigger eviction when all exhausted
   - Estimated effort: 4h

### Tier 2: High Value for Performance

4. **Prefetch Before Use** - `umc_transfer_manager.py:150`
   - Prefetch UNet weights to primary GPU before inference
   - Reduces page faults
   - Estimated effort: 3h

5. **Topology-Aware Scheduling** - `umc_gpu_scheduler.py:90`
   - Prefer NVLink-connected devices for transfers
   - Schedule based on PCIe bandwidth
   - Estimated effort: 5h

6. **Memory Pressure Detection** - `umc_gpu_diagnostics.py:200`
   - Detect >90% utilization early
   - Trigger proactive eviction
   - Estimated effort: 2h

### Tier 3: Future-Proofing

7. **Unified Memory Monitoring** - `umc_gpu_diagnostics.py:250`
   - Detect unified memory usage patterns
   - Warn about page fault overhead
   - Estimated effort: 4h

8. **Stream Pool Management** - `umc_cuda_runtime.py:300`
   - Maintain stream pool per device
   - Priority streams for critical operations
   - Estimated effort: 3h

---

## Integration API Contracts

### Module: `umc_nvml_bridge.py`

```python
# Public API Contract (specification only)
def get_device_properties(device_idx: int) -> Dict[str, Any]:
    """Returns: {'name': str, 'total_vram_bytes': int, 'compute_cap': Tuple[int, int], ...}"""
    
def get_memory_info(device_idx: int) -> Dict[str, int]:
    """Returns: {'total': int, 'free': int, 'used': int} in bytes"""
    
def get_utilization_rates(device_idx: int) -> Dict[str, int]:
    """Returns: {'gpu': int, 'memory': int} in percent"""
```

### Module: `umc_memory_manager.py`

```python
# Public API Contract
class VirtualMemoryPool:
    def check_allocation_feasible(self, device_idx, size_gb) -> bool: ...
    def select_best_device(self, size_gb, gpu_priority, gpu_budgets) -> Optional[int]: ...
    def update_allocation(self, device_idx, size_gb, is_allocating) -> None: ...
```

### Module: `umc_transfer_manager.py`

```python
# Public API Contract
def perform_gpu_to_gpu_transfer(src_tensor, dst_device, stream=None): ...
def perform_prefetch(tensor, device_idx, stream=None): ...
def estimate_transfer_time(source_device, dest_device, size_gb) -> float: ...
```

---

## Implementation Order Recommendation

1. **nvml_bridge** - Foundation for all physical queries
2. **memory_manager** - Budget tracking logic
3. **transfer_manager** - Device movement operations
4. **gpu_diagnostics** - Verification and debugging
5. **gpu_scheduler** - Decision making
6. **cuda_runtime** - Low-level utilities
7. **multigpu_tools** - High-level orchestration

---

## Open Questions for Implementation

1. **Should UMC use CUDA Unified Memory, or stick to explicit allocations?**
   - Recommendation: Explicit allocations for predictability
   
2. **How to handle MIG (Multi-Instance GPU) configurations?**
   - Future: Add MIG detection to `umc_multigpu_tools.py`
   
3. **Should we monitor unified memory page faults?**
   - Diagnostic mode: Yes, as warnings only

---

## References

- `docs/knowledge/cuda_basics.md` - Device abstraction fundamentals
- `docs/knowledge/cuda_multi_gpu.md` - Multi-GPU specifics
- `docs/knowledge/cuda_memory_pools.md` - Memory pool API
- `docs/knowledge/cuda_c_programming_guide.md` - Reference implementation patterns
- `docs/knowledge/unified_memory.md` - Memory hierarchy
- `docs/knowledge/nvml_python_integration.md` - NVML integration patterns