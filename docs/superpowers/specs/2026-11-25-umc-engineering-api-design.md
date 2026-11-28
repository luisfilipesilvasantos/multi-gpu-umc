# UMC Engineering API — Architecture Specification

**Version:** 1.0  
**Date:** 2026-11-25  
**Status:** Specification Only — No Implementation  
**Compatibility:** UMC-COMFYUI-v2.1, umc-global, UMC_v4_Strata

---

## 1. Overview

### 1.1 Purpose

A reusable, flag-based engineering API for querying GPU and system diagnostic information from UMC (Unified Memory Controller) deployments. Designed as a **stable facade** over extensible category providers.

### 1.2 Scope

- **In scope:** Query API (`get_gpu_info`, `get_system_state`), category registry, flag system, return types, extension mechanism
- **Out of scope:** Implementation of category providers, UMC placement logic changes, native DLL modifications

### 1.3 Design Principles

| Principle | Application |
|-----------|-------------|
| **Stable facade** | Public API (`get_gpu_info`, `get_system_state`) never changes |
| **Registry extensibility** | New categories register themselves — zero core modification |
| **Type safety** | Dataclasses/TypedDicts with full IDE support |
| **Sync-only** | NVML/pynvml is blocking; no async overhead |
| **Graceful degradation** | Partial results on category failure; never crash the caller |
| **Multi-GPU ready** | Designed for RTX 5060 Ti + RTX 3060 and future topologies |

---

## 2. Public API Contract

### 2.1 Module Structure

```
umc/
  engineering/
    __init__.py              # ← ONLY public exports here
    flags.py                 # Category enum + string aliases
    result.py                # Result[T] type
    registry.py              # CategoryProvider protocol + registry
    categories/              # 16+ category modules (internal)
      physical_vram.py
      virtual_vram.py
      gpu_utilization.py
      temperature.py
      cuda_capabilities.py
      cuda_contexts.py
      cuda_streams.py
      p2p_status.py
      nvlink_status.py
      topology.py
      memory_pressure.py
      transfer_costs.py
      placement_info.py
      scheduler_state.py
      model_placement.py
      tensor_migration.py
      allocation_stats.py
      ram.py
      pagefile.py
```

### 2.2 Exported Symbols (`umc.engineering.__init__`)

```python
# Core query functions
from umc.engineering.query import get_gpu_info, get_system_state

# Flags & types
from umc.engineering.flags import Category, StringAlias, parse_flags
from umc.engineering.result import Result

# Extension protocol (for provider authors)
from umc.engineering.registry import CategoryProvider, register_category

# Convenience re-exports
__all__ = [
    "get_gpu_info",
    "get_system_state",
    "Category",
    "StringAlias",
    "parse_flags",
    "Result",
    "CategoryProvider",
    "register_category",
]
```

### 2.3 `get_gpu_info()`

```python
def get_gpu_info(
    gpu_id: int,
    flags: Category | Iterable[Category | str] = Category.ALL_GPU,
) -> Result[GPUInfo]:
    """
    Query GPU-specific diagnostic categories for a single device.

    Args:
        gpu_id: CUDA device index (0, 1, ...)
        flags: Category flags (bitwise OR) or string aliases.
               Default: Category.ALL_GPU (all GPU-relevant categories)

    Returns:
        Result[GPUInfo] — success: GPUInfo dataclass with requested fields populated;
                         failure: error message, partial=True if some categories succeeded.

    Example:
        >>> get_gpu_info(0, Category.PHYSICAL_VRAM | Category.GPU_UTILIZATION)
        >>> get_gpu_info(1, ["physical_vram", "temperature", "p2p_status"])
    """
```

### 2.4 `get_system_state()`

```python
def get_system_state(
    flags: Category | Iterable[Category | str] = Category.ALL_SYSTEM,
) -> Result[SystemState]:
    """
    Query system-wide diagnostic categories (not tied to a single GPU).

    Args:
        flags: Category flags or string aliases.
               Default: Category.ALL_SYSTEM (RAM, pagefile, topology, scheduler, etc.)

    Returns:
        Result[SystemState] — success: SystemState dataclass; failure: error message.

    Example:
        >>> get_system_state(Category.TOPOLOGY | Category.RAM | Category.PAGEFILE)
        >>> get_system_state(["scheduler_state", "memory_pressure"])
    """
```

---

## 3. Flag System Specification

### 3.1 Category Enum (`flags.py`)

```python
from enum import IntEnum, auto

class Category(IntEnum):
    """
    Bitwise flags for diagnostic categories.
    Each category = 1 bit. Combine with | operator.
    """
    # GPU-local categories (queried via get_gpu_info)
    PHYSICAL_VRAM      = 1 << 0   # NVML physical VRAM: total/free/used/temp/power
    VIRTUAL_VRAM       = 1 << 1   # UMC virtual VRAM budget: allocated/limit/pressure
    GPU_UTILIZATION    = 1 << 2   # GPU compute/memory utilization %
    TEMPERATURE        = 1 << 3   # GPU temperature (C), thresholds
    CUDA_CAPABILITIES  = 1 << 4   # Compute capability, driver version, CUDA runtime
    CUDA_CONTEXTS      = 1 << 5   # Active CUDA contexts, primary context state
    CUDA_STREAMS       = 1 << 6   # Stream count, priorities, capture state
    P2P_STATUS         = 1 << 7   # Peer access enable state per device pair
    NVLINK_STATUS      = 1 << 8   # NVLink active/inactive, link speed, topology
    TOPOLOGY           = 1 << 9   # PCIe topology, NUMA affinity, GPU-GPU connectivity
    MEMORY_PRESSURE    = 1 << 10  # Pressure level: normal/warning/critical/exhausted
    TRANSFER_COSTS     = 1 << 11  # Estimated transfer time (ms) per MB per path
    PLACEMENT_INFO     = 1 << 12  # UMC placement decisions: component→device mapping
    SCHEDULER_STATE    = 1 << 13  # UMC scheduler queue, pending ops, priority
    MODEL_PLACEMENT    = 1 << 14  # Model→device assignments (UNet, VAE, TE, etc.)
    TENSOR_MIGRATION   = 1 << 15  # Active/completed tensor migrations, bandwidth
    ALLOCATION_STATS   = 1 << 16  # Alloc/free counts, fragmentation, pool usage

    # System-wide categories (queried via get_system_state)
    RAM                = 1 << 17  # System RAM: total/available/used, swap pressure
    PAGEFILE           = 1 << 18  # Pagefile: size, usage, commit charge

    # Convenience groups (pre-computed bitmasks)
    ALL_GPU = (
        PHYSICAL_VRAM | VIRTUAL_VRAM | GPU_UTILIZATION | TEMPERATURE |
        CUDA_CAPABILITIES | CUDA_CONTEXTS | CUDA_STREAMS |
        P2P_STATUS | NVLINK_STATUS | TOPOLOGY |
        MEMORY_PRESSURE | TRANSFER_COSTS | PLACEMENT_INFO |
        SCHEDULER_STATE | MODEL_PLACEMENT | TENSOR_MIGRATION | ALLOCATION_STATS
    )

    ALL_SYSTEM = RAM | PAGEFILE | TOPOLOGY | SCHEDULER_STATE | MEMORY_PRESSURE

    ALL = ALL_GPU | ALL_SYSTEM  # All 18 categories
```

### 3.2 String Aliases (`flags.py`)

```python
# Human-readable aliases for config files, CLI, serialization
STRING_ALIASES: dict[str, Category] = {
    "physical_vram": Category.PHYSICAL_VRAM,
    "virtual_vram": Category.VIRTUAL_VRAM,
    "gpu_utilization": Category.GPU_UTILIZATION,
    "gpu_util": Category.GPU_UTILIZATION,
    "temperature": Category.TEMPERATURE,
    "temp": Category.TEMPERATURE,
    "cuda_capabilities": Category.CUDA_CAPABILITIES,
    "cuda_caps": Category.CUDA_CAPABILITIES,
    "cuda_contexts": Category.CUDA_CONTEXTS,
    "cuda_streams": Category.CUDA_STREAMS,
    "p2p_status": Category.P2P_STATUS,
    "p2p": Category.P2P_STATUS,
    "nvlink_status": Category.NVLINK_STATUS,
    "nvlink": Category.NVLINK_STATUS,
    "topology": Category.TOPOLOGY,
    "memory_pressure": Category.MEMORY_PRESSURE,
    "pressure": Category.MEMORY_PRESSURE,
    "transfer_costs": Category.TRANSFER_COSTS,
    "transfer": Category.TRANSFER_COSTS,
    "placement_info": Category.PLACEMENT_INFO,
    "placement": Category.PLACEMENT_INFO,
    "scheduler_state": Category.SCHEDULER_STATE,
    "scheduler": Category.SCHEDULER_STATE,
    "model_placement": Category.MODEL_PLACEMENT,
    "models": Category.MODEL_PLACEMENT,
    "tensor_migration": Category.TENSOR_MIGRATION,
    "migration": Category.TENSOR_MIGRATION,
    "allocation_stats": Category.ALLOCATION_STATS,
    "alloc_stats": Category.ALLOCATION_STATS,
    "ram": Category.RAM,
    "system_ram": Category.RAM,
    "pagefile": Category.PAGEFILE,
    "swap": Category.PAGEFILE,
    "all_gpu": Category.ALL_GPU,
    "all_system": Category.ALL_SYSTEM,
    "all": Category.ALL,
}

def parse_flags(flags: Category | Iterable[Category | str]) -> Category:
    """
    Normalize input to a single Category bitmask.
    Accepts: Category, str, Iterable[Category | str]
    """
    if isinstance(flags, Category):
        return flags
    if isinstance(flags, str):
        return STRING_ALIASES.get(flags.lower(), Category(0))
    result = Category(0)
    for f in flags:
        if isinstance(f, Category):
            result |= f
        elif isinstance(f, str):
            result |= STRING_ALIASES.get(f.lower(), Category(0))
    return result
```

---

## 4. Result Type Specification

### 4.1 `Result[T]` (`result.py`)

```python
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")

@dataclass(frozen=True, slots=True)
class Result(Generic[T]):
    """
    Result container for query operations.
    
    - Success: data populated, error=None, partial=False
    - Partial: data populated, error=None, partial=True (some categories failed)
    - Failure: data=None, error=str, partial=False
    """
    data: T | None
    error: str | None
    partial: bool = False

    def __bool__(self) -> bool:
        return self.error is None

    def unwrap(self) -> T:
        """Raise if error; otherwise return data."""
        if self.error:
            raise RuntimeError(f"Query failed: {self.error}")
        assert self.data is not None
        return self.data

    def unwrap_or(self, default: T) -> T:
        """Return data or default on error/partial."""
        if self.error or self.data is None:
            return default
        return self.data
```

### 4.2 Error Categories

| Error Type | When Raised | Handling |
|------------|-------------|----------|
| `NVMLNotAvailable` | pynvml not installed or driver too old | Expected — return partial result |
| `CUDANotAvailable` | torch.cuda not available | Expected — return partial result |
| `InvalidGPUID` | gpu_id >= device_count | Bug — raise `ValueError` |
| `CategoryNotRegistered` | Flag set but no provider registered | Bug — raise `RuntimeError` |
| `ProviderError` | Provider raised unexpected exception | Expected — log, return partial |

---

## 5. Registry Specification

### 5.1 Provider Protocol (`registry.py`)

```python
from typing import Protocol, Any
from umc.engineering.flags import Category

class CategoryProvider(Protocol):
    """
    Protocol for category data providers.
    Implement this to add a new diagnostic category.
    """
    # Required: which category this provider serves
    category: Category
    
    # Optional: human-readable name for logging
    name: str = ""
    
    # Optional: dependencies on other categories (for ordering)
    depends_on: tuple[Category, ...] = ()
    
    def query_gpu(self, gpu_id: int) -> Any:
        """
        Return data for a single GPU.
        Called by get_gpu_info() when this category is requested.
        Must be fast (<10ms typical).
        """
        ...
    
    def query_system(self) -> Any:
        """
        Return system-wide data.
        Called by get_system_state() when this category is requested.
        """
        ...
    
    def is_available(self) -> bool:
        """
        Quick check if provider can produce data.
        Used to skip unavailable categories gracefully.
        """
        ...

# Registry storage
_REGISTRY: dict[Category, CategoryProvider] = {}

def register_category(provider: CategoryProvider) -> None:
    """Register a category provider. Call at module import time."""
    if provider.category in _REGISTRY:
        raise RuntimeError(f"Category {provider.category} already registered")
    _REGISTRY[provider.category] = provider

def get_provider(category: Category) -> CategoryProvider | None:
    return _REGISTRY.get(category)

def list_registered() -> list[Category]:
    return list(_REGISTRY.keys())
```

### 5.2 Auto-Registration Pattern

Each category module **self-registers on import**:

```python
# umc/engineering/categories/physical_vram.py
from umc.engineering.registry import register_category, CategoryProvider
from umc.engineering.flags import Category
from umc.engineering.result import Result
from dataclasses import dataclass

@dataclass(slots=True)
class PhysicalVRAMInfo:
    total_gb: float
    free_gb: float
    used_gb: float
    utilization_pct: float
    temperature_c: float | None = None
    power_mw: float | None = None

class PhysicalVRAMProvider:
    category = Category.PHYSICAL_VRAM
    name = "Physical VRAM (NVML)"
    
    def is_available(self) -> bool:
        try:
            import pynvml
            pynvml.nvmlInit()
            return True
        except Exception:
            return False
    
    def query_gpu(self, gpu_id: int) -> PhysicalVRAMInfo:
        import pynvml
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        power = pynvml.nvmlDeviceGetPowerUsage(handle)
        return PhysicalVRAMInfo(
            total_gb=mem.total / 1024**3,
            free_gb=mem.free / 1024**3,
            used_gb=mem.used / 1024**3,
            utilization_pct=(mem.used / mem.total) * 100,
            temperature_c=temp,
            power_mw=power,
        )
    
    def query_system(self) -> None:
        return None  # Not a system-wide category

# AUTO-REGISTER ON IMPORT
register_category(PhysicalVRAMProvider())
```

### 5.3 Query Dispatch (`query.py`)

```python
from umc.engineering.registry import get_provider, _REGISTRY
from umc.engineering.flags import Category, parse_flags, STRING_ALIASES
from umc.engineering.result import Result

def get_gpu_info(gpu_id: int, flags: Category | Iterable[Category | str] = Category.ALL_GPU) -> Result[GPUInfo]:
    requested = parse_flags(flags)
    data = GPUInfo(gpu_id=gpu_id)
    errors = []
    partial = False
    
    for cat in Category:
        if not (requested & cat):
            continue
        provider = get_provider(cat)
        if not provider:
            errors.append(f"No provider for {cat.name}")
            partial = True
            continue
        if not provider.is_available():
            errors.append(f"Provider {cat.name} unavailable")
            partial = True
            continue
        try:
            value = provider.query_gpu(gpu_id)
            setattr(data, cat.name.lower(), value)
        except Exception as e:
            errors.append(f"{cat.name}: {e}")
            partial = True
    
    if errors and not any(getattr(data, c.name.lower()) is not None for c in Category if requested & c):
        return Result(None, "; ".join(errors), partial=False)
    return Result(data, "; ".join(errors) if errors else None, partial=partial)

def get_system_state(flags: Category | Iterable[Category | str] = Category.ALL_SYSTEM) -> Result[SystemState]:
    # Same pattern, calls provider.query_system()
    ...
```

---

## 6. Category Data Specifications

### 6.1 GPU-Local Categories (returned in `GPUInfo`)

| Category | Dataclass | Key Fields |
|----------|-----------|------------|
| `PHYSICAL_VRAM` | `PhysicalVRAMInfo` | total_gb, free_gb, used_gb, utilization_pct, temperature_c, power_mw |
| `VIRTUAL_VRAM` | `VirtualVRAMInfo` | budget_gb, allocated_gb, free_gb, pressure_level, pool_limit_gb |
| `GPU_UTILIZATION` | `GPUUtilizationInfo` | compute_pct, memory_pct, encoder_pct, decoder_pct |
| `TEMPERATURE` | `TemperatureInfo` | current_c, max_c, shutdown_c, is_throttling |
| `CUDA_CAPABILITIES` | `CUDACapabilitiesInfo` | compute_cap, driver_version, runtime_version, max_threads_per_block, sm_count |
| `CUDA_CONTEXTS` | `CUDAContextsInfo` | primary_ctx_active, context_count, current_ctx_device |
| `CUDA_STREAMS` | `CUDAStreamsInfo` | stream_count, default_stream_priority, capture_active |
| `P2P_STATUS` | `P2PStatusInfo` | peer_access_enabled[device_id], can_access_peer[device_id] |
| `NVLINK_STATUS` | `NVLinkStatusInfo` | links_active[link_id], link_speed_gbps, topology |
| `TOPOLOGY` | `TopologyInfo` | pcie_gen, pcie_width, numa_node, gpu_to_gpu_bandwidth_gbps |
| `MEMORY_PRESSURE` | `MemoryPressureInfo` | level: normal\|warning\|critical\|exhausted, threshold_pct |
| `TRANSFER_COSTS` | `TransferCostsInfo` | p2p_ms_per_mb, pcie_ms_per_mb, nvlink_ms_per_mb, cpu_ms_per_mb |
| `PLACEMENT_INFO` | `PlacementInfo` | component_device_map: dict[str, int], strategy_name |
| `SCHEDULER_STATE` | `SchedulerStateInfo` | queue_depth, pending_transfers, active_streams, priority |
| `MODEL_PLACEMENT` | `ModelPlacementInfo` | unet_device, vae_device, te_devices, intermediate_device |
| `TENSOR_MIGRATION` | `TensorMigrationInfo` | active_migrations, completed_count, bandwidth_gbps |
| `ALLOCATION_STATS` | `AllocationStatsInfo` | alloc_count, free_count, pool_usage_gb, fragmentation_pct |

### 6.2 System-Wide Categories (returned in `SystemState`)

| Category | Dataclass | Key Fields |
|----------|-----------|------------|
| `RAM` | `RAMInfo` | total_gb, available_gb, used_gb, utilization_pct |
| `PAGEFILE` | `PagefileInfo` | size_gb, used_gb, commit_charge_gb, peak_commit_gb |
| `TOPOLOGY` | `TopologyInfo` | (same as GPU-local, but system view) |
| `SCHEDULER_STATE` | `SchedulerStateInfo` | (system-wide scheduler view) |
| `MEMORY_PRESSURE` | `MemoryPressureInfo` | (aggregate across all GPUs + RAM) |

### 6.3 Aggregated Return Types

```python
# GPUInfo — returned by get_gpu_info()
@dataclass(slots=True)
class GPUInfo:
    gpu_id: int
    name: str
    # All GPU-local categories (None if not requested or failed)
    physical_vram: PhysicalVRAMInfo | None = None
    virtual_vram: VirtualVRAMInfo | None = None
    gpu_utilization: GPUUtilizationInfo | None = None
    temperature: TemperatureInfo | None = None
    cuda_capabilities: CUDACapabilitiesInfo | None = None
    cuda_contexts: CUDAContextsInfo | None = None
    cuda_streams: CUDAStreamsInfo | None = None
    p2p_status: P2PStatusInfo | None = None
    nvlink_status: NVLinkStatusInfo | None = None
    topology: TopologyInfo | None = None
    memory_pressure: MemoryPressureInfo | None = None
    transfer_costs: TransferCostsInfo | None = None
    placement_info: PlacementInfo | None = None
    scheduler_state: SchedulerStateInfo | None = None
    model_placement: ModelPlacementInfo | None = None
    tensor_migration: TensorMigrationInfo | None = None
    allocation_stats: AllocationStatsInfo | None = None

# SystemState — returned by get_system_state()
@dataclass(slots=True)
class SystemState:
    ram: RAMInfo | None = None
    pagefile: PagefileInfo | None = None
    topology: TopologyInfo | None = None
    scheduler_state: SchedulerStateInfo | None = None
    memory_pressure: MemoryPressureInfo | None = None
```

---

## 7. Extension Mechanism — Adding New Categories

### 7.1 Zero-Modification Extension

To add a new category (e.g., from a future CUDA PDF), create **one file**:

```python
# umc/engineering/categories/custom_metric.py
from umc.engineering.registry import register_category, CategoryProvider
from umc.engineering.flags import Category
from dataclasses import dataclass

# 1. Define NEW flag bit (extend Category enum in flags.py — ONLY change to core)
# Category.CUSTOM_METRIC = 1 << 19  # Add to flags.py

# 2. Define dataclass
@dataclass(slots=True)
class CustomMetricInfo:
    value: float
    unit: str
    timestamp_ns: int

# 3. Implement provider
class CustomMetricProvider:
    category = Category.CUSTOM_METRIC  # Uses new flag
    name = "Custom Metric"
    
    def is_available(self) -> bool:
        return True  # or check for required library
    
    def query_gpu(self, gpu_id: int) -> CustomMetricInfo:
        # ... query logic ...
        return CustomMetricInfo(value=42.0, unit="ms", timestamp_ns=time_ns())
    
    def query_system(self) -> None:
        return None

# 4. AUTO-REGISTER
register_category(CustomMetricProvider())
```

**That's it.** No changes to `query.py`, `get_gpu_info`, `get_system_state`, or any other core file.

### 7.2 Future CUDA PDF Provider Example

```python
# umc/engineering/categories/cuda_memory_advice.py
# Derived from: cuda_c_programming_guide.md → cudaMemAdvise / cudaMemPrefetchAsync
from umc.engineering.registry import register_category, CategoryProvider
from umc.engineering.flags import Category
from dataclasses import dataclass

@dataclass(slots=True)
class CUDAMemoryAdviceInfo:
    preferred_location: int  # device id
    advised_access: str      # "read_mostly", "prefetch", "unset"
    prefetch_active: bool
    last_prefetch_ms: float | None

class CUDAMemoryAdviceProvider:
    category = Category.CUDA_MEMORY_ADVICE  # New flag added to Category enum
    name = "CUDA Memory Advice / Prefetch"
    depends_on = (Category.CUDA_CAPABILITIES,)
    
    def is_available(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False
    
    def query_gpu(self, gpu_id: int) -> CUDAMemoryAdviceInfo:
        import torch
        # Query memory advice via torch.cuda or direct CUDA driver API
        # This would use cudaMemGetAdvise / cudaMemPrefetchAsync status
        return CUDAMemoryAdviceInfo(
            preferred_location=gpu_id,
            advised_access="read_mostly",
            prefetch_active=False,
            last_prefetch_ms=None,
        )
    
    def query_system(self) -> None:
        return None

register_category(CUDAMemoryAdviceProvider())
```

---

## 8. Integration Guide

### 8.1 UMC-COMFYUI-v2.1 Integration

```python
# In UMC v2.1 start script or hook
from umc.engineering import get_gpu_info, get_system_state, Category

# Diagnostic mode: UMC_DEBUG_GPU_PLACEMENT=1
def log_placement_diagnostics():
    # Query both GPUs
    for gpu_id in range(torch.cuda.device_count()):
        result = get_gpu_info(gpu_id, Category.ALL_GPU)
        if result:
            info = result.unwrap()
            print(f"[UMC_DEBUG] GPU {gpu_id} ({info.name}):")
            if info.physical_vram:
                print(f"  Physical VRAM: {info.physical_vram.used_gb:.1f}/{info.physical_vram.total_gb:.1f} GB")
            if info.virtual_vram:
                print(f"  Virtual VRAM:  {info.virtual_vram.allocated_gb:.1f}/{info.virtual_vram.budget_gb:.1f} GB")
            if info.model_placement:
                print(f"  Model Placement: {info.model_placement}")
            if info.memory_pressure:
                print(f"  Pressure: {info.memory_pressure.level}")
        elif result.partial:
            print(f"[UMC_DEBUG] GPU {gpu_id}: partial data - {result.error}")
        else:
            print(f"[UMC_DEBUG] GPU {gpu_id}: failed - {result.error}")
    
    # System state
    sys_result = get_system_state(Category.RAM | Category.PAGEFILE | Category.TOPOLOGY)
    if sys_result:
        print(f"[UMC_DEBUG] System RAM: {sys_result.unwrap().ram.used_gb:.1f} GB used")
```

### 8.2 umc-global Integration

```python
# In umc-global monitoring dashboard
from umc.engineering import get_gpu_info, Category

def collect_metrics():
    metrics = {}
    for gpu_id in range(torch.cuda.device_count()):
        result = get_gpu_info(gpu_id, [
            "physical_vram", "gpu_utilization", "temperature",
            "memory_pressure", "p2p_status", "nvlink_status"
        ])
        if result:
            metrics[f"gpu_{gpu_id}"] = result.unwrap()
    return metrics
```

### 8.3 UMC_v4_Strata Integration

```python
# In UMC v4 placement logic (umc_placement.py)
from umc.engineering import get_gpu_info, Category
from umc.engineering.flags import Category as Cat

def _pick_gpu_for_model(model_type: str = "unet") -> int | None:
    """Use engineering API for informed placement decisions."""
    # Get memory pressure on all GPUs
    pressure_data = {}
    for gpu_id in range(torch.cuda.device_count()):
        result = get_gpu_info(gpu_id, Cat.MEMORY_PRESSURE | Cat.PHYSICAL_VRAM | Cat.VIRTUAL_VRAM)
        if result and result.data:
            pressure_data[gpu_id] = {
                "pressure": result.data.memory_pressure.level if result.data.memory_pressure else "unknown",
                "physical_free": result.data.physical_vram.free_gb if result.data.physical_vram else 0,
                "virtual_free": result.data.virtual_vram.free_gb if result.data.virtual_vram else 0,
            }
    
    # Pick GPU with lowest pressure & most free VRAM
    # ... selection logic ...
    return best_gpu_id
```

### 8.4 Multi-GPU Topology Detection (RTX 5060 Ti + RTX 3060)

```python
from umc.engineering import get_gpu_info, get_system_state, Category

def detect_multi_gpu_topology():
    """Detect GPU topology for placement strategy."""
    sys = get_system_state(Category.TOPOLOGY).unwrap()
    topo = sys.topology
    
    gpu_info = []
    for gpu_id in range(torch.cuda.device_count()):
        result = get_gpu_info(gpu_id, Category.P2P_STATUS | Category.NVLINK_STATUS | Category.TOPOLOGY)
        if result:
            gpu_info.append(result.unwrap())
    
    # Analyze: NVLink? P2P? PCIe gen/width?
    for info in gpu_info:
        print(f"GPU {info.gpu_id}: {info.name}")
        if info.p2p_status:
            print(f"  P2P enabled to: {[i for i, v in enumerate(info.p2p_status.peer_access_enabled) if v]}")
        if info.nvlink_status:
            print(f"  NVLink: {info.nvlink_status.links_active}")
        if info.topology:
            print(f"  PCIe: Gen{info.topology.pcie_gen} x{info.topology.pcie_width}")
            print(f"  NUMA node: {info.topology.numa_node}")
    
    return gpu_info, topo
```

### 8.5 Model Parallelism Support

```python
from umc.engineering import get_gpu_info, Category

def check_model_parallelism_feasibility(model_layers: list[str]) -> dict:
    """
    Check if model parallelism across GPUs is feasible.
    Queries: VRAM per GPU, P2P bandwidth, transfer costs.
    """
    flags = Category.PHYSICAL_VRAM | Category.VIRTUAL_VRAM | Category.P2P_STATUS | Category.TRANSFER_COSTS | Category.TOPOLOGY
    
    gpu_data = {}
    for gpu_id in range(torch.cuda.device_count()):
        result = get_gpu_info(gpu_id, flags)
        if result:
            gpu_data[gpu_id] = result.unwrap()
    
    # Analyze: Can layer A on GPU 0 talk to layer B on GPU 1?
    # Check P2P enabled, bandwidth, latency
    feasibility = {
        "p2p_available": all(
            g.p2p_status and any(g.p2p_status.peer_access_enabled) 
            for g in gpu_data.values()
        ),
        "bandwidth_gbps": min(
            g.transfer_costs.p2p_gbps if g.transfer_costs else 0
            for g in gpu_data.values()
        ),
        "vram_per_gpu": {
            gpu_id: g.physical_vram.total_gb if g.physical_vram else 0
            for gpu_id, g in gpu_data.items()
        },
    }
    return feasibility
```

### 8.6 Spillover Monitoring (GPU→RAM→GPU)

```python
from umc.engineering import get_gpu_info, get_system_state, Category

def monitor_spillover():
    """Monitor GPU→RAM spillover and RAM→GPU restoration."""
    # GPU memory pressure + system RAM + pagefile
    gpu_flags = Category.MEMORY_PRESSURE | Category.VIRTUAL_VRAM | Category.ALLOCATION_STATS
    sys_flags = Category.RAM | Category.PAGEFILE
    
    for gpu_id in range(torch.cuda.device_count()):
        gpu_result = get_gpu_info(gpu_id, gpu_flags)
        if gpu_result and gpu_result.data:
            pressure = gpu_result.data.memory_pressure
            virtual = gpu_result.data.virtual_vram
            alloc = gpu_result.data.allocation_stats
            print(f"GPU {gpu_id}: pressure={pressure.level if pressure else 'N/A'}, "
                  f"virtual_used={virtual.allocated_gb if virtual else 'N/A'}GB, "
                  f"allocs={alloc.alloc_count if alloc else 'N/A'}")
    
    sys_result = get_system_state(sys_flags)
    if sys_result and sys_result.data:
        ram = sys_result.data.ram
        pf = sys_result.data.pagefile
        print(f"System: RAM={ram.used_gb:.1f}/{ram.total_gb:.1f}GB, "
              f"Pagefile={pf.used_gb:.1f}/{pf.size_gb:.1f}GB")
```

---

## 9. Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                      CALLER CODE                                │
│  (UMC v2.1, umc-global, UMC_v4_Strata, custom tools)           │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                    ┌──────────▼──────────┐
                    │  umc.engineering    │
                    │  (stable facade)    │
                    │                     │
                    │  get_gpu_info()     │
                    │  get_system_state() │
                    └──────────┬──────────┘
                               │
              ┌────────────────┼────────────────┐
              │                │                │
    ┌─────────▼─────┐ ┌────────▼────────┐ ┌────▼─────────┐
    │ Category A    │ │ Category B      │ │ Category N   │
    │ Provider      │ │ Provider        │ │ Provider     │
    │ (NVML)        │ │ (torch.cuda)    │ │ (UMC intern) │
    └───────────────┘ └─────────────────┘ └──────────────┘
              │                │                │
              └────────────────┼────────────────┘
                               │
                    ┌──────────▼──────────┐
                    │  Registry           │
                    │  (auto-discovery)   │
                    └─────────────────────┘
```

---

## 10. Compatibility Matrix

| Feature | UMC-COMFYUI-v2.1 | umc-global | UMC_v4_Strata |
|---------|------------------|------------|---------------|
| Physical VRAM (NVML) | ✅ | ✅ | ✅ |
| Virtual VRAM (UMC budget) | ✅ | ✅ | ✅ |
| GPU Utilization | ✅ | ✅ | ✅ |
| Temperature | ✅ | ✅ | ✅ |
| CUDA Capabilities | ✅ | ✅ | ✅ |
| CUDA Contexts/Streams | ⚠️ (basic) | ✅ | ✅ |
| P2P Status | ⚠️ | ✅ | ✅ |
| NVLink Status | ⚠️ | ✅ | ✅ |
| Topology | ⚠️ | ✅ | ✅ |
| Memory Pressure | ❌ | ✅ | ✅ |
| Transfer Costs | ❌ | ✅ | ✅ |
| Placement Info | ❌ | ⚠️ | ✅ |
| Scheduler State | ❌ | ⚠️ | ✅ |
| Model Placement | ❌ | ⚠️ | ✅ |
| Tensor Migration | ❌ | ❌ | ✅ |
| Allocation Stats | ❌ | ⚠️ | ✅ |
| System RAM/Pagefile | ✅ | ✅ | ✅ |

**Legend:** ✅ Full support, ⚠️ Partial/basic, ❌ Not available in that version

---

## 11. Future-Proofing Checklist

- [ ] Category enum uses `IntEnum` — new bits never conflict
- [ ] Registry accepts any `CategoryProvider` — zero core changes
- [ ] `get_gpu_info`/`get_system_state` signatures frozen
- [ ] Result type supports partial success — graceful degradation
- [ ] String aliases enable config-file-driven queries
- [ ] Provider `depends_on` enables ordering for dependent categories
- [ ] Multi-GPU topology queried per-device + system-wide
- [ ] Spillover monitoring uses RAM + PAGEFILE + GPU pressure
- [ ] Model parallelism feasibility uses P2P + TRANSFER_COSTS + TOPOLOGY

---

## 12. Specification Approval

**Review Checklist:**

- [ ] Public API (`get_gpu_info`, `get_system_state`) is stable and minimal
- [ ] All 18 categories defined with dataclasses
- [ ] Flag system supports bitwise OR + string aliases
- [ ] Registry pattern allows zero-modification extensions
- [ ] Result type handles success/partial/failure
- [ ] Integration examples cover all 3 UMC variants
- [ ] Future CUDA PDF provider example included
- [ ] Multi-GPU topology, spillover, model parallelism addressed

**Approved by:** ________________  
**Date:** ________________

---

*End of Specification*