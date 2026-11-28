# UMC v4 Support Module Specifications

**Purpose:** Modular specifications for UMC v4 multi-GPU extensions. These modules are independent utilities that extend the current UMC architecture without replacing core files.

**Date:** 2026-11-25
**Version:** 1.0

---

## Overview

These 7 support modules provide reusable tools for UMC v4 multi-GPU management. Each module is:

- **Independent:** No inter-module dependencies (can be used standalone)
- **Extensible:** Designed for future enhancements
- **Non-invasive:** Called by existing UMC code, not replacements
- **Multi-GPU aware:** All support per-device budgets and selection

---

## Module 1: umc_gpu_diagnostics.py

### Responsibility
GPU detection, physical VRAM querying, virtual VRAM comparison, and memory pressure detection for diagnostic mode.

### Public API

```python
def get_gpu_count() -> int:
    """Return number of available CUDA devices."""
    ...

def get_device_name(device_idx: int) -> str:
    """Get human-readable GPU name. Returns 'Unknown' on error."""
    ...

def get_physical_vram_gb(device_idx: int) -> float:
    """Query actual physical VRAM in GiB via NVML or fallback."""
    ...

def get_virtual_budget_gb(device_idx: int, gpu_priority: List[int], vram_per_gpu: List[float]) -> float:
    """Get UMC virtual VRAM budget for device in GiB."""
    ...

def get_per_device_memory_stats(device_idx: int, gpu_priority: List[int], vram_per_gpu: List[float]) -> Dict[str, Any]:
    """Return comprehensive memory stats for a device.
    
    Returns:
        {
            'physical_total_gb': float,
            'physical_free_gb': float,
            'physical_used_gb': float,
            'virtual_budget_gb': float,
            'virtual_used_estimate_gb': float,
            'discrepancy_gb': float,  # virtual - physical
            'utilization_pct': float,
            'temperature_c': int,
            'power_watts': int
        }
    """
    ...

def detect_memory_discrepancy(device_idx: int, threshold_gb: float = 0.1) -> Dict[str, Any]:
    """Detect and report virtual vs physical memory discrepancies.
    
    Returns:
        {
            'is_discrepancy': bool,
            'severity': 'none'|'low'|'medium'|'high',
            'virtual_excess_gb': float,
            'physical_shortage_gb': float,
            'recommendations': List[str]
        }
    """
    ...

def get_memory_pressure_level(device_idx: int) -> str:
    """Return current memory pressure level.
    
    Returns one of: 'normal', 'warning', 'critical', 'exhausted'
    """
    ...
```

### Integration Points

1. **Diagnostic Mode:** Called when `UMC_DEBUG_GPU_PLACEMENT=1` to generate runtime evidence
2. **Initialization:** Used in `_init_multi_gpu()` to validate device availability
3. **Placement Decisions:** `get_physical_vram_gb()` provides ground truth for budget validation

### Priority Inputs
- `UMC_V4_RAM_GB`: RAM budget for fallback
- `UMC_V4_PHYS_RESERVE`: Physical VRAM reserve threshold (MiB)

### Priority Outputs
- Memory statistics for logging
- Discrepancy reports for diagnostics
- Pressure levels for eviction decisions

---

## Module 2: umc_memory_manager.py

### Responsibility
Virtual memory pool management, budget enforcement, allocation tracking, and memory hierarchy (GPU VRAM → RAM → Pagefile).

### Public API

```python
class VirtualMemoryPool:
    def __init__(self, total_vram_gb: float, ram_gb: float = 48.0, pagefile_gb: float = 40.0):
        """Initialize virtual memory pool with hierarchy budgets."""
        ...
    
    def check_allocation_feasible(self, device_idx: int, size_gb: float, 
                                   gpu_budgets: List[float]) -> bool:
        """Check if allocation fits within virtual budgets.
        
        Priority: GPU VRAM → RAM → Pagefile
        """
        ...
    
    def select_best_device(self, size_gb: float, gpu_priority: List[int], 
                           gpu_budgets: List[float]) -> Optional[int]:
        """Select device with sufficient budget following priority order."""
        ...
    
    def update_allocation(self, device_idx: int, size_gb: float, is_allocating: bool = True):
        """Update virtual memory tracking after allocation/free."""
        ...
    
    def get_available_space_gb(self, device_idx: int = None) -> float:
        """Get available virtual space for device (None = total pool)."""
        ...

def enforce_memory_hierarchy(size_gb: float, device_idx: int, 
                             gpu_budgets: List[float], 
                             total_ram_gb: float,
                             total_pagefile_gb: float) -> Dict[str, str]:
    """Determine final allocation location respecting memory hierarchy.
    
    Returns:
        {
            'location': 'cuda:idx'|'cpu',
            'budget_type': 'vram'|'ram'|'pagefile',
            'reason': str
        }
    """
    ...

def calculate_total_virtual_vram(gpu_budgets: List[float], ram_gb: float, pagefile_gb: float) -> float:
    """Calculate total virtual VRAM including spillover."""
    ...
```

### Integration Points

1. **Device Selection:** `_pick_gpu_for_model()` uses `select_best_device()`
2. **Budget Validation:** `check_allocation_feasible()` before model loads
3. **Eviction Pipeline:** `enforce_memory_hierarchy()` for spillover decisions

### Priority Inputs
- `_GPU_PRIORITY`: Device selection order
- `_VRAM_PER_GPU`: Per-GPU budgets
- `_RAM_GB`: System RAM budget
- `_PAGEFILE_GB`: Pagefile budget

### Priority Outputs
- Device selection decisions
- Budget violation warnings
- Hierarchy enforcement results

---

## Module 3: umc_gpu_scheduler.py

### Responsibility
Scheduling metrics, load balancing decisions, eviction prioritization, and allocation timing optimization.

### Public API

```python
class GPUScheduler:
    def __init__(self, gpu_priority: List[int], gpu_budgets: List[float]):
        """Initialize scheduler with device configuration."""
        ...
    
    def calculate_load_distribution(self) -> Dict[int, float]:
        """Calculate load distribution percentage per GPU.
        
        Returns: {device_idx: load_percentage}
        """
        ...
    
    def prioritize_eviction_candidates(self, heat_profiles: Dict[int, float],
                                     model_sizes: Dict[int, float]) -> List[int]:
        """Rank models for eviction based on heat and size.
        
        Lower heat + smaller size = earlier eviction.
        """
        ...
    
    def should_trigger_eviction(self, device_idx: int, free_space_gb: float,
                                 phys_free_gb: float, threshold_gb: float) -> bool:
        """Determine if eviction should be triggered."""
        ...
    
    def get_optimal_prefetch_target(self, model_size_gb: float, 
                                     current_device: int) -> Optional[int]:
        """Find best device for prefetch based on available space."""
        ...
    
    def estimate_allocation_time_ms(self, size_gb: float, device_idx: int) -> float:
        """Estimate time to allocate/move model in milliseconds."""
        ...

def compute_scheduling_priority(component_type: str, model_size_gb: float,
                              device_loads: Dict[int, float]) -> int:
    """Compute priority for placement decision.
    
    Higher priority values = place first.
    
    Component types: 'unet', 'vae', 'text_encoder', 'intermediate'
    """
    ...

def balance_gpu_load(target_device: int, all_devices: List[int],
                     load_threshold_pct: float = 80.0) -> Dict[str, Any]:
    """Evaluate if load balancing should trigger migration.
    
    Returns:
        {
            'should_balance': bool,
            'source_device': int,
            'target_device': int,
            'model_ids': List[str]
        }
    """
    ...
```

### Integration Points

1. **Eviction Queue:** `prioritize_eviction_candidates()` orders eviction candidates
2. **Prefetch Decisions:** `get_optimal_prefetch_target()` selects prefetch destination
3. **Load Monitoring:** `calculate_load_distribution()` for diagnostic output
4. **Timing Optimization:** `estimate_allocation_time_ms()` for async operations

### Priority Inputs
- `_stats`: Allocation/frees/prefetch statistics
- `_PLACEMENT_CACHE`: Current model placements
- Heat profiles from `umc_heat.py`
- Model sizes from metadata

### Priority Outputs
- Eviction priorities
- Load distribution metrics
- Prefetch targets
- Scheduling decisions

---

## Module 4: umc_transfer_manager.py

### Responsibility
GPU-to-GPU transfers, GPU-to-RAM transfers, RAM-to-GPU transfers, transfer cost estimation, and P2P optimization.

### Public API

```python
def check_p2p_capable(device_a: int, device_b: int) -> bool:
    """Check if direct P2P memory access is possible between devices."""
    ...

def enable_p2p_access(device_a: int, device_b: int) -> bool:
    """Enable P2P access between device pair. Returns success status."""
    ...

def estimate_transfer_cost_gb_per_sec(device_a: int, device_b: int, 
                                      transfer_type: str = 'auto') -> float:
    """Estimate transfer bandwidth in GB/s.
    
    transfer_type: 'p2p', 'pcie', 'host', 'auto'
    """
    ...

def perform_gpu_to_gpu_transfer(src_tensor, dst_device: int, 
                                stream = None) -> Any:
    """Transfer tensor between GPU devices using P2P if possible."""
    ...

def perform_gpu_to_ram_transfer(tensor) -> Any:
    """Transfer tensor from GPU to CPU RAM."""
    ...

def perform_ram_to_gpu_transfer(tensor, device_idx: int,
                                stream = None) -> Any:
    """Transfer tensor from CPU RAM to GPU."""
    ...

def get_optimal_transfer_path(model_size_gb: float, src_device: int,
                              dst_device: int, available_ram_gb: float) -> Dict[str, Any]:
    """Determine optimal transfer strategy for model movement.
    
    Returns:
        {
            'path': 'direct'|'via_ram'|'staged',
            'estimated_time_ms': float,
            'ram_required_gb': float,
            'p2p_available': bool
        }
        """
    ...

def prefetch_model_async(model_weights: Dict[str, torch.Tensor], 
                        target_device: int, stream = None) -> None:
    """Asynchronously prefetch model weights to target device."""
    ...

def transfer_with_fallback(src, dst_device: int, 
                          fallback_to_cpu: bool = True) -> Any:
    """Perform transfer with automatic fallback if GPU transfer fails."""
    ...
```

### Integration Points

1. **Model Loading:** `prefetch_model_async()` preloads weights before activation
2. **Cold Migration:** `perform_gpu_to_gpu_transfer()` moves models between GPUs
3. **Load Balancing:** `get_optimal_transfer_path()` evaluates migration feasibility
4. **Eviction:** `perform_gpu_to_ram_transfer()` offloads models to CPU

### Priority Inputs
- Model tensor metadata (size, current location)
- Device topology (NVLink, PCIe)
- Available RAM/pagefile

### Priority Outputs
- Transfer results
- Time estimates for scheduling
- Fallback decisions

---

## Module 5: umc_cuda_runtime.py

### Responsibility
CUDA runtime interface abstraction, context management, stream operations, and low-level CUDA API wrappers.

### Public API

```python
class CudaContextManager:
    def __init__(self, device_idx: int):
        """Create context for device."""
        ...
    
    def __enter__(self):
        """Activate context."""
        ...
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Deactivate context."""
        ...

def get_available_streams(device_idx: int, count: int = 1) -> List[Any]:
    """Get or create CUDA streams for async operations."""
    ...

def stream_synchronize(stream) -> None:
    """Wait for stream completion."""
    ...

def cuda_event_create() -> Any:
    """Create CUDA event for timing."""
    ...

def cuda_event_elapsed_ms(event_start, event_end) -> float:
    """Measure elapsed time between events in milliseconds."""
    ...

def get_device_compute_capability(device_idx: int) -> Tuple[int, int]:
    """Get (major, minor) compute capability."""
    ...

def has_tensor_cores(device_idx: int) -> bool:
    """Check if device supports tensor cores."""
    ...

def query_free_memory_async(device_idx: int, stream) -> int:
    """Query free memory asynchronously (doesn't block stream)."""
    ...

def allocate_cuda_buffer(size_bytes: int, device_idx: int) -> ctypes.c_void_p:
    """Allocate raw CUDA memory buffer."""
    ...

def free_cuda_buffer(ptr: ctypes.c_void_p) -> None:
    """Free CUDA memory buffer."""
    ...

def get_cuda_error_string(error_code: int) -> str:
    """Convert CUDA error code to human-readable string."""
    ...
```

### Integration Points

1. **Async Operations:** All transfer functions use stream management
2. **Timing:** Event-based timing for performance metrics
3. **Memory Tracking:** Direct memory allocation for low-level hooks

### Priority Inputs
- Device selection
- Stream requirements
- Buffer sizes

### Priority Outputs
- Streams for async operations
- Memory pointers for native allocators
- Error status for diagnostics

---

## Module 6: umc_nvml_bridge.py

### Responsibility
NVML interface layer, device property abstraction, memory information querying, and hardware monitoring.

### Public API

```python
class NVMLBridge:
    def __init__(self):
        """Initialize NVML connection. Falls back gracefully if NVML unavailable."""
        ...
    
    @property
    def available(self) -> bool:
        """Check if NVML is initialized and functional."""
        ...
    
    def get_device_count(self) -> int:
        """Return number of GPU devices."""
        ...
    
    def get_device_handle(self, device_idx: int):
        """Get NVML device handle for index."""
        ...
    
    def get_device_properties(self, device_idx: int) -> Dict[str, Any]:
        """Get comprehensive device properties.
        
        Returns:
            {
                'name': str,
                'uuid': str,
                'total_vram_bytes': int,
                'memory_bus_width': int,
                'gpu_clock_mhz': int,
                'memory_clock_mhz': int,
                'compute_capability': (int, int),
                'multiprocessor_count': int,
                'max_threads_per_multiprocessor': int
            }
        }
        """
        ...
    
    def get_memory_info(self, device_idx: int) -> Dict[str, int]:
        """Get current memory usage.
        
        Returns: {'total': int, 'free': int, 'used': int} in bytes
        """
        ...
    
    def get_utilization_rates(self, device_idx: int) -> Dict[str, int]:
        """Get GPU utilization percentages.
        
        Returns: {'gpu': int, 'memory': int, 'compute': int, 'video': int}
        """
        ...
    
    def get_temperature(self, device_idx: int) -> int:
        """Get GPU temperature in Celsius."""
        ...
    
    def get_power_usage(self, device_idx: int) -> int:
        """Get power consumption in milliwatts."""
        ...
    
    def get_power_limit(self, device_idx: int) -> int:
        """Get power limit in milliwatts."""
        ...
    
    def get_process_info(self, device_idx: int) -> List[Dict[str, Any]]:
        """Get processes using the device.
        
        Returns list of: {'pid': int, 'name': str, 'used_memory': int}
        """
        ...
    
    def can_access_peer(self, device_a: int, device_b: int) -> bool:
        """Check P2P accessibility between devices."""
        ...
    
    def enable_peer_access(self, device_a: int, device_b: int) -> bool:
        """Enable P2P access from device_a to device_b."""
        ...

def get_physical_vram_bytes(device_idx: int) -> int:
    """Convenience function: get physical VRAM size in bytes."""
    ...

def get_physical_free_vram_bytes(device_idx: int) -> int:
    """Convenience function: get free physical VRAM in bytes."""
    ...

def nvml_fallback_available() -> bool:
    """Check if torch.cuda fallback is available when NVML fails."""
    ...
```

### Integration Points

1. **Physical VRAM Queries:** `get_physical_vram_bytes()` validates virtual budgets
2. **Diagnostic Mode:** Full device monitoring for `UMC_DEBUG_GPU_PLACEMENT`
3. **Device Selection:** Physical VRAM for allocation feasibility

### Priority Inputs
- Device index
- Process queries for attribution

### Priority Outputs
- Memory statistics
- Device properties
- Utilization metrics
- P2P capabilities

---

## Module 7: umc_multigpu_tools.py

### Responsibility
Multi-GPU orchestration utilities, GPU selection algorithms, placement strategies, and topology discovery.

### Public API

```python
def get_gpu_topology() -> Dict[int, List[int]]:
    """Discover NVLink/P2P topology between GPUs.
    
    Returns: {device_idx: [peer_indices, ...]}
    """
    ...

def select_device_by_priority(gpu_priority: List[int], 
                              gpu_budgets: List[float],
                              model_size_gb: float,
                              reserved_vram_bytes: int = 0) -> Optional[int]:
    """Select device following priority order with budget constraints.
    
    Implements Strategy A (data parallel) or Strategy B (model parallel).
    """
    ...

def calculate_vram_requirements(component_type: str, 
                                model_metadata: Dict[str, Any]) -> float:
    """Calculate VRAM needed for component loading.
    
    Components: 'unet', 'vae', 'text_encoder', 'clip', 't5'
    """
    ...

def determine_placement_strategy(device_count: int, 
                                  model_needs: Dict[str, float]) -> Dict[str, int]:
    """Determine optimal component placement strategy.
    
    Returns: {component: device_idx} mapping
    """
    ...

def validate_multi_gpu_configuration(gpu_priority: List[int],
                                      vram_per_gpu: List[float]) -> Dict[str, Any]:
    """Validate multi-GPU setup is feasible.
    
    Returns:
        {
            'is_valid': bool,
            'errors': List[str],
            'warnings': List[str],
            'recommendations': List[str]
        }
    """
    ...

def sync_device_states(device_indices: List[int]) -> None:
    """Synchronize events across multiple GPUs."""
    ...

def get_device_memory_barrier(device_idx: int) -> Any:
    """Get event for memory barrier synchronization."""
    ...

def batch_transfer_tensors(tensor_dict: Dict[str, torch.Tensor],
                          target_devices: Dict[str, int]) -> Dict[str, torch.Tensor]:
    """Transfer multiple tensors to their target devices in batch."""
    ...

def monitor_device_migration(device_from: int, device_to: int,
                            model_id: str) -> Dict[str, float]:
    """Monitor and record migration timing/metrics."""
    ...
```

### Integration Points

1. **Placement Engine:** `select_device_by_priority()` replaces inline logic
2. **Configuration Validation:** `validate_multi_gpu_configuration()` at startup
3. **Topology Awareness:** `get_gpu_topology()` for P2P optimization
4. **Strategy Selection:** `determine_placement_strategy()` for distribution decisions

### Priority Inputs
- `_GPU_PRIORITY`: Device priority list
- `_VRAM_PER_GPU`: Budgets per device
- Model component sizes
- Device topology

### Priority Outputs
- Device selection decisions
- Placement strategies
- Configuration validation
- Migration timing

---

## Integration Architecture

### Module Loading Order

```
1. umc_cuda_runtime.py     (foundation)
2. umc_nvml_bridge.py        (depends on cuda_runtime)
3. umc_gpu_diagnostics.py    (uses nvml_bridge)
4. umc_memory_manager.py     (uses diagnostics)
5. umc_transfer_manager.py   (uses cuda_runtime, nvml_bridge)
6. umc_multigpu_tools.py     (uses all above)
7. umc_gpu_scheduler.py     (uses multigpu_tools)
```

### Data Flow in Current UMC

```
start_umc_v4.py (arguments)
    │
    ├── Environment variables → umc_placement.py
    │       │
    │       ├── _init_multi_gpu() → reads env vars
    │       │       │
    │       │       ├── nvml_bridge.get_physical_vram() → validates budgets
    │       │       └── memory_manager.check_allocation_feasible()
    │       │
    │       └── _patch_device_selection() → patched functions
    │               │
    │               ├── get_torch_device() → multigpu_tools.select_device()
    │               ├── vae_device() → multigpu_tools.determine_placement_strategy()
    │               └── text_encoder_device() → scheduler.prioritize_eviction()
    │
    └── ComfyUI model load
            │
            └── _wrap_load() → transfer_manager.perform_transfer()
```

### Diagnostic Mode Integration

When `UMC_DEBUG_GPU_PLACEMENT=1`:

1. `GPUDiagnostics` module queries:
   - Physical VRAM per GPU (NVML)
   - Virtual budgets (UMC)
   - Discrepancy analysis

2. Results logged to:
   - Debug console
   - UMC log directory
   - JSON report file

3. Output includes:
   - Per-device memory comparison
   - Allocation feasibility analysis
   - Recommendations for budget tuning

---

## Key Design Principles

1. **Non-invasive:** Modules call into existing UMC state, don't replace it
2. **Graceful degradation:** NVML → torch.cuda → hardcoded defaults
3. **Budget-aware:** All decisions respect virtual VRAM budgets
4. **Multi-GPU native:** Device index always explicit, never assumed
5. **Observable:** All modules provide diagnostic output in debug mode
6. **Testable:** Each function has clear inputs/outputs for unit testing

---

## Future Extension Points

1. **AIMDO Compatibility:** Module 7 can detect and adapt to AIMDO constraints
2. **Multi-Instance GPU (MIG):** Module 2 can manage MIG device budgets
3. **Unified Memory:** Module 4 can optimize prefetch patterns
4. **Quantization:** Module 1 can report INT8/FP4 support
5. **Streaming:** Module 3 can schedule pipeline stage migrations

---

## Testing Requirements

Each module should be tested with:

| Test Case | Requirement |
|-----------|-------------|
| Single GPU | Works with `_MULTI_GPU=False` |
| Dual GPU | Correctly selects between 2 devices |
| Budget Exhaustion | Falls back to RAM/pagefile |
| NVML Unavailable | Uses torch.cuda fallback |
| P2P Disabled | Avoids GPU-to-GPU transfers |
| High Temperature | Throttles or migrates |
| OOM Condition | Triggers eviction pipeline |