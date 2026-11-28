# Phase 1: GPU Diagnostics — Technical Specification

**Version:** 1.0  
**Date:** 2026-11-25  
**Status:** Specification Only — No Implementation  
**Module:** `src/umc_gpu_diagnostics.py`  
**Dependencies:** `umc_nvml_bridge.py` (for physical VRAM), `umc_cuda_runtime.py` (for CUDA capabilities)

---

## 1. Purpose

Provide comprehensive GPU diagnostic capabilities that serve as the **foundation layer** for all other UMC v4 modules. This module establishes ground-truth physical metrics against which virtual VRAM budgets are validated.

## 2. Scope

| In Scope | Out of Scope |
|----------|--------------|
| Physical VRAM queries (NVML + fallback) | Model placement decisions |
| Virtual vs physical discrepancy detection | Memory allocation |
| GPU utilization, temperature, power | Transfer execution |
| CUDA capability enumeration | Scheduler logic |
| Memory pressure level classification | AIMDO coexistence |

---

## 3. Architecture Constraints

### 3.1 Non-Negotiable Rules
- **Never modify** `ComfyUI/` core files
- **Graceful degradation**: NVML → torch.cuda → hardcoded defaults
- **Context-dependent queries**: `cudaSetDevice()` before `cudaMemGetInfo()`
- **Physical metrics preferred**: Always validate virtual budgets against physical VRAM

### 3.2 Integration Points
- Called by `UMC_DEBUG_GPU_PLACEMENT=1` diagnostic mode
- Used in `_init_multi_gpu()` for device validation
- Feeds `umc_memory_manager.py` for budget validation
- Feeds `umc_gpu_scheduler.py` for pressure-aware decisions

---

## 4. Public API Specification

### 4.1 Core Functions

```python
# src/umc_gpu_diagnostics.py

from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from enum import Enum

class MemoryPressureLevel(Enum):
    """Memory pressure classification based on utilization percentage."""
    NORMAL = "normal"        # < 70% utilized
    WARNING = "warning"      # 70-85% utilized
    CRITICAL = "critical"    # 85-95% utilized
    EXHAUSTED = "exhausted"  # > 95% utilized

@dataclass(slots=True)
class PhysicalVRAMInfo:
    """Ground-truth physical VRAM from NVML."""
    total_gb: float
    free_gb: float
    used_gb: float
    utilization_pct: float
    temperature_c: Optional[int] = None
    power_mw: Optional[int] = None

@dataclass(slots=True)
class VirtualVRAMInfo:
    """UMC virtual VRAM budget accounting."""
    budget_gb: float
    allocated_gb: float
    free_gb: float
    pressure_level: MemoryPressureLevel
    pool_limit_gb: float  # cudaMemPool allocation limit

@dataclass(slots=True)
class GPUDiagnostics:
    """Complete diagnostic snapshot for a single GPU."""
    device_idx: int
    name: str
    physical: PhysicalVRAMInfo
    virtual: VirtualVRAMInfo
    cuda_capability: tuple[int, int]  # (major, minor)
    driver_version: str
    runtime_version: str
    multiprocessor_count: int
    memory_bus_width: int
    pcie_gen: int
    pcie_width: int
    numa_node: int
    discrepancy: Dict[str, Any]  # virtual vs physical analysis

def get_gpu_count() -> int:
    """
    Return number of available CUDA devices.
    
    Returns:
        Device count from torch.cuda (falls back to NVML if torch unavailable)
    """
    ...

def get_device_name(device_idx: int) -> str:
    """
    Get human-readable GPU name.
    
    Args:
        device_idx: CUDA device index
        
    Returns:
        GPU name (e.g., "NVIDIA GeForce RTX 5060 Ti") or "Unknown" on error
    """
    ...

def get_physical_vram_gb(device_idx: int) -> float:
    """
    Query actual physical VRAM in GiB via NVML with fallback chain.
    
    Fallback Chain:
        1. pynvml.nvmlDeviceGetMemoryInfo() — ground truth
        2. torch.cuda.get_device_properties().total_memory — if NVML unavailable
        3. Hardcoded defaults per known GPU — last resort
    
    Args:
        device_idx: CUDA device index
        
    Returns:
        Physical VRAM in GiB
        
    Raises:
        RuntimeError: If all query methods fail
    """
    ...

def get_virtual_budget_gb(
    device_idx: int, 
    gpu_priority: List[int], 
    vram_per_gpu: List[float]
) -> float:
    """
    Get UMC virtual VRAM budget for device in GiB.
    
    Args:
        device_idx: CUDA device index
        gpu_priority: UMC_V4_GPU_PRIORITY list (e.g., [0, 1])
        vram_per_gpu: UMC_V4_VRAM_PER_GPU list (e.g., [16.0, 12.0])
        
    Returns:
        Virtual budget in GiB for this device
        
    Note:
        Returns 0.0 if device not in priority list or index out of bounds
    """
    ...

def get_per_device_memory_stats(
    device_idx: int, 
    gpu_priority: List[int], 
    vram_per_gpu: List[float]
) -> Dict[str, Any]:
    """
    Return comprehensive memory stats for a device.
    
    Args:
        device_idx: CUDA device index
        gpu_priority: UMC_V4_GPU_PRIORITY list
        vram_per_gpu: UMC_V4_VRAM_PER_GPU list
        
    Returns:
        Dictionary with keys:
        - 'physical_total_gb': float
        - 'physical_free_gb': float
        - 'physical_used_gb': float
        - 'virtual_budget_gb': float
        - 'virtual_used_estimate_gb': float
        - 'discrepancy_gb': float (virtual - physical)
        - 'utilization_pct': float
        - 'temperature_c': int
        - 'power_watts': int
    """
    ...

def detect_memory_discrepancy(
    device_idx: int, 
    threshold_gb: float = 0.1,
    gpu_priority: List[int] = None,
    vram_per_gpu: List[float] = None
) -> Dict[str, Any]:
    """
    Detect and report virtual vs physical memory discrepancies.
    
    Args:
        device_idx: CUDA device index
        threshold_gb: Alert threshold for virtual > physical discrepancy
        gpu_priority: Optional priority list (uses global if None)
        vram_per_gpu: Optional VRAM budget list (uses global if None)
        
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

def get_memory_pressure_level(device_idx: int) -> MemoryPressureLevel:
    """
    Return current memory pressure level based on virtual VRAM utilization.
    
    Args:
        device_idx: CUDA device index
        
    Returns:
        MemoryPressureLevel enum value
        
    Thresholds:
        - NORMAL: < 70% virtual budget utilized
        - WARNING: 70-85%
        - CRITICAL: 85-95%
        - EXHAUSTED: > 95%
    """
    ...

def get_full_diagnostics(
    gpu_priority: List[int], 
    vram_per_gpu: List[float]
) -> List[GPUDiagnostics]:
    """
    Generate complete diagnostic report for all GPUs.
    
    Args:
        gpu_priority: UMC_V4_GPU_PRIORITY list
        vram_per_gpu: UMC_V4_VRAM_PER_GPU list
        
    Returns:
        List of GPUDiagnostics for each device in priority order
    """
    ...

def log_diagnostic_report(
    gpu_priority: List[int], 
    vram_per_gpu: List[float],
    log_dir: Optional[str] = None
) -> str:
    """
    Generate and log diagnostic report (for UMC_DEBUG_GPU_PLACEMENT=1).
    
    Args:
        gpu_priority: UMC_V4_GPU_PRIORITY list
        vram_per_gpu: UMC_V4_VRAM_PER_GPU list
        log_dir: Optional directory for JSON report output
        
    Returns:
        Path to generated JSON report file
    """
    ...
```

---

## 5. Data Flow

```
Environment Variables (UMC_V4_*) 
         │
         ▼
get_full_diagnostics(priority, vram_per_gpu)
         │
         ├──► get_physical_vram_gb() ──► NVML (pynvml)
         │       │
         │       └──► Fallback: torch.cuda.get_device_properties()
         │
         ├──► get_virtual_budget_gb() ──► UMC config arrays
         │
         ├──► detect_memory_discrepancy() ──► Compare virtual vs physical
         │
         └──► get_memory_pressure_level() ──► Classify utilization
                 
         ▼
GPUDiagnostics objects (one per GPU)
         │
         ├──► Console logging (UMC_DEBUG_GPU_PLACEMENT=1)
         ├──► JSON report file (UMC_V4_LOG_DIR)
         └──► Returned to caller for downstream modules
```

---

## 6. NVML Integration Details

### 6.1 Initialization
```python
def _init_nvml() -> bool:
    """Initialize NVML with graceful fallback."""
    try:
        import pynvml
        pynvml.nvmlInit()
        return True
    except Exception as e:
        logger.debug(f"NVML init failed: {e}")
        return False
```

### 6.2 Physical VRAM Query
```python
def _query_nvml_memory(device_idx: int) -> tuple[int, int, int]:
    """Query memory via NVML. Returns (total, free, used) in bytes."""
    import pynvml
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    return mem.total, mem.free, mem.used
```

### 6.3 Temperature & Power
```python
def _query_nvml_temp_power(device_idx: int) -> tuple[int, int]:
    """Query temperature (C) and power (mW) via NVML."""
    import pynvml
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    power = pynvml.nvmlDeviceGetPowerUsage(handle)
    return temp, power
```

### 6.4 Device Properties
```python
def _query_nvml_properties(device_idx: int) -> Dict[str, Any]:
    """Query comprehensive device properties via NVML."""
    import pynvml
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
    return {
        'name': pynvml.nvmlDeviceGetName(handle).decode(),
        'uuid': pynvml.nvmlDeviceGetUUID(handle).decode(),
        'total_vram_bytes': pynvml.nvmlDeviceGetMemoryInfo(handle).total,
        'memory_bus_width': pynvml.nvmlDeviceGetMemoryBusWidth(handle),
        'gpu_clock_mhz': pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS),
        'memory_clock_mhz': pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_MEM),
        'compute_capability': _get_compute_capability(handle),
        'multiprocessor_count': pynvml.nvmlDeviceGetNumMultiprocessors(handle),
    }
```

---

## 7. Fallback Chain Implementation

```python
FALLBACK_CHAIN = [
    ("NVML", _query_nvml),
    ("torch.cuda", _query_torch_cuda),
    ("Hardcoded", _query_hardcoded_defaults),
]

def get_physical_vram_gb(device_idx: int) -> float:
    for name, query_fn in FALLBACK_CHAIN:
        try:
            total_bytes = query_fn(device_idx)
            return total_bytes / (1024**3)
        except Exception as e:
            logger.debug(f"{name} query failed for GPU {device_idx}: {e}")
            continue
    raise RuntimeError(f"All VRAM query methods failed for GPU {device_idx}")
```

### 7.1 Hardcoded Defaults (Last Resort)
```python
HARDCODED_VRAM_GB = {
    # Common GPUs by name substring
    "5060": 16.0,
    "5070": 12.0,
    "5080": 16.0,
    "5090": 24.0,
    "4060": 8.0,
    "4070": 12.0,
    "4080": 16.0,
    "4090": 24.0,
    "3060": 12.0,
    "3070": 8.0,
    "3080": 10.0,
    "3090": 24.0,
}

def _query_hardcoded_defaults(device_idx: int) -> int:
    name = get_device_name(device_idx).upper()
    for key, vram_gb in HARDCODED_VRAM_GB.items():
        if key in name:
            return int(vram_gb * 1024**3)
    return int(8.0 * 1024**3)  # Conservative default
```

---

## 8. Discrepancy Detection Algorithm

```python
def detect_memory_discrepancy(device_idx: int, threshold_gb: float = 0.1, ...) -> Dict:
    physical = get_physical_vram_gb(device_idx)
    virtual = get_virtual_budget_gb(device_idx, gpu_priority, vram_per_gpu)
    
    discrepancy_gb = virtual - physical
    
    if abs(discrepancy_gb) < threshold_gb:
        return {
            'is_discrepancy': False,
            'severity': 'none',
            'virtual_excess_gb': 0.0,
            'physical_shortage_gb': 0.0,
            'recommendations': []
        }
    
    if discrepancy_gb > 0:
        # Virtual exceeds physical — dangerous
        if discrepancy_gb > 2.0:
            severity = 'high'
        elif discrepancy_gb > 1.0:
            severity = 'medium'
        else:
            severity = 'low'
        return {
            'is_discrepancy': True,
            'severity': severity,
            'virtual_excess_gb': discrepancy_gb,
            'physical_shortage_gb': 0.0,
            'recommendations': [
                f"Reduce UMC_V4_VRAM_PER_GPU[{device_idx}] by {discrepancy_gb:.1f} GB",
                "Virtual budget exceeds physical VRAM — OOM risk",
                "Enable UMC_V4_PHYS_RESERVE for safety margin"
            ]
        }
    else:
        # Physical exceeds virtual — conservative but safe
        return {
            'is_discrepancy': True,
            'severity': 'low',
            'virtual_excess_gb': 0.0,
            'physical_shortage_gb': abs(discrepancy_gb),
            'recommendations': [
                f"Consider increasing UMC_V4_VRAM_PER_GPU[{device_idx}] by {abs(discrepancy_gb):.1f} GB",
                "Physical VRAM available but not utilized"
            ]
        }
```

---

## 9. Diagnostic Output Format (UMC_DEBUG_GPU_PLACEMENT=1)

### 9.1 Console Output
```
[UMC v4][DIAG] GPU 0: NVIDIA GeForce RTX 5060 Ti
[UMC v4][DIAG]   Physical VRAM:  16.28 GB total, 15.23 GB free, 1.05 GB used (6.4%)
[UMC v4][DIAG]   Virtual Budget: 16.00 GB allocated, 12.23 GB used, 3.77 GB free
[UMC v4][DIAG]   Discrepancy:    -0.28 GB (virtual < physical — SAFE)
[UMC v4][DIAG]   Pressure:       NORMAL (76.4% utilized)
[UMC v4][DIAG]   Temperature:    42°C | Power: 45W
[UMC v4][DIAG]   CUDA Cap:       8.9 (Ada) | SMs: 48 | PCIe: Gen4 x16

[UMC v4][DIAG] GPU 1: NVIDIA GeForce RTX 3060
[UMC v4][DIAG]   Physical VRAM:  12.29 GB total, 11.98 GB free, 0.31 GB used (2.5%)
[UMC v4][DIAG]   Virtual Budget: 12.00 GB allocated, 0.09 GB used, 11.91 GB free
[UMC v4][DIAG]   Discrepancy:    -0.29 GB (virtual < physical — SAFE)
[UMC v4][DIAG]   Pressure:       NORMAL (0.8% utilized)
[UMC v4][DIAG]   Temperature:    35°C | Power: 28W
[UMC v4][DIAG]   CUDA Cap:       8.6 (Ampere) | SMs: 28 | PCIe: Gen4 x8
```

### 9.2 JSON Report Structure
```json
{
  "timestamp": "2026-11-25T14:50:49.123Z",
  "umc_version": "v4-strata",
  "gpu_priority": [0, 1],
  "vram_per_gpu": [16.0, 12.0],
  "ram_gb": 48.0,
  "pagefile_gb": 40.0,
  "gpus": [
    {
      "device_idx": 0,
      "name": "NVIDIA GeForce RTX 5060 Ti",
      "physical_vram_gb": 16.28,
      "virtual_budget_gb": 16.0,
      "discrepancy_gb": -0.28,
      "pressure_level": "normal",
      "utilization_pct": 76.4,
      "temperature_c": 42,
      "power_w": 45,
      "cuda_capability": [8, 9],
      "pcie_gen": 4,
      "pcie_width": 16,
      "numa_node": 0
    },
    {
      "device_idx": 1,
      "name": "NVIDIA GeForce RTX 3060",
      "physical_vram_gb": 12.29,
      "virtual_budget_gb": 12.0,
      "discrepancy_gb": -0.29,
      "pressure_level": "normal",
      "utilization_pct": 0.8,
      "temperature_c": 35,
      "power_w": 28,
      "cuda_capability": [8, 6],
      "pcie_gen": 4,
      "pcie_width": 8,
      "numa_node": 0
    }
  ],
  "system": {
    "ram_total_gb": 64.0,
    "ram_available_gb": 42.3,
    "pagefile_total_gb": 40.0,
    "pagefile_used_gb": 2.1
  }
}
```

---

## 10. Configuration Parameters

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `UMC_V4_GPU_PRIORITY` | `[0, 1]` | JSON array of GPU indices by priority |
| `UMC_V4_VRAM_PER_GPU` | `[16, 12]` | JSON array of virtual VRAM budgets (GiB) |
| `UMC_V4_RAM_GB` | `48` | System RAM budget for spillover (GiB) |
| `UMC_V4_PAGEFILE_GB` | `40` | Pagefile budget for spillover (GiB) |
| `UMC_V4_PHYS_RESERVE` | `512` | Physical VRAM reserve threshold (MiB) |
| `UMC_DEBUG_GPU_PLACEMENT` | `0` | Enable diagnostic logging (1=on) |
| `UMC_V4_LOG_DIR` | `./logs` | Directory for JSON diagnostic reports |

---

## 11. Testing Requirements

| Test Case | Expected Behavior |
|-----------|-------------------|
| Single GPU (no multi-GPU config) | Returns diagnostics for GPU 0 only |
| Dual GPU (RTX 5060 Ti + RTX 3060) | Returns diagnostics for both, correct budgets |
| NVML unavailable | Falls back to torch.cuda, logs warning |
| torch.cuda unavailable | Falls back to hardcoded defaults, logs warning |
| Virtual > Physical budget | Reports HIGH severity discrepancy |
| Virtual < Physical budget | Reports LOW severity, recommends budget increase |
| UMC_DEBUG_GPU_PLACEMENT=1 | Produces console output + JSON report |

---

## 12. Integration with Downstream Modules

```python
# umc_memory_manager.py usage
from umc_gpu_diagnostics import get_physical_vram_gb, get_memory_pressure_level

def check_allocation_feasible(self, device_idx: int, size_gb: float) -> bool:
    physical = get_physical_vram_gb(device_idx)
    if size_gb > physical * 0.9:  # 10% safety margin
        return False
    pressure = get_memory_pressure_level(device_idx)
    if pressure in (MemoryPressureLevel.CRITICAL, MemoryPressureLevel.EXHAUSTED):
        return False
    return self._check_virtual_budget(device_idx, size_gb)

# umc_gpu_scheduler.py usage
from umc_gpu_diagnostics import get_memory_pressure_level, get_per_device_memory_stats

def calculate_load_distribution(self) -> Dict[int, float]:
    for device_idx in self.gpu_priority:
        stats = get_per_device_memory_stats(device_idx, ...)
        # Use physical + virtual for load calculation
```

---

## 13. Extension Points

Future enhancements (no core changes needed):
- **MIG support**: Add `get_mig_device_info()` for Multi-Instance GPU
- **Quantization reporting**: Add `get_quantization_support()` for INT8/FP4
- **Unified memory page faults**: Add `get_page_fault_stats()` for PME monitoring
- **Custom sensors**: Plugin architecture for vendor-specific metrics

---

*End of Phase 1 Specification*