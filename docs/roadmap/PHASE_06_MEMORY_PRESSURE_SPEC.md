# Phase 6: Memory Pressure — Technical Specification

**Version:** 1.0
**Date:** 2026-11-25
**Status:** Specification Only — No Implementation
**Module:** `src/umc_memory_pressure.py`
**Dependencies:** `umc_gpu_diagnostics.py` (physical VRAM), `umc_memory_manager.py` (virtual budgets), `umc_nvml_bridge.py` (utilization)

---

## 1. Purpose

Provide real-time memory pressure monitoring across the complete UMC memory hierarchy (GPU VRAM → System RAM → Pagefile). Detect pressure levels, predict OOM conditions, and trigger eviction/prefetch decisions before allocation failures occur.

## 2. Scope

| In Scope | Out of Scope |
|----------|--------------|
| Multi-tier pressure detection (VRAM/RAM/Pagefile) | Memory allocation (memory_manager) |
| Pressure level classification & thresholds | Transfer execution (transfer_manager) |
| Predictive OOM warning (lookahead windows) | Scheduler decisions (scheduler_metrics) |
| Automatic eviction triggering | Model placement (multigpu_tools) |
| Cross-tier pressure correlation | ComfyUI model loading hooks |

---

## 3. Architecture Constraints

### 3.1 Non-Negotiable Rules
- **Physical metrics preferred**: Pressure calculated against physical VRAM (NVML), not just virtual budgets
- **Context-dependent queries**: `cudaSetDevice()` before `cudaMemGetInfo()` for per-GPU accuracy
- **Hierarchical awareness**: GPU pressure may trigger RAM spillover; RAM pressure triggers pagefile
- **No source modification**: Never modify `ComfyUI/` core files
- **Graceful degradation**: If NVML unavailable, use torch.cuda; if unavailable, estimate from allocation tracking

### 3.2 Integration Points
- Called by `umc_gpu_scheduler.py` for eviction timing decisions
- Used by `umc_memory_manager.py` for allocation feasibility
- Feeds `umc_gpu_diagnostics.py` for diagnostic reports
- Consumed by `umc_transfer_manager.py` for transfer urgency

---

## 4. Public API Specification

### 4.1 Core Types

```python
# src/umc_memory_pressure.py

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import time
import threading

class PressureTier(Enum):
    """Memory tier in UMC hierarchy."""
    GPU_VRAM = "gpu_vram"
    SYSTEM_RAM = "system_ram"
    PAGEFILE = "pagefile"

class PressureLevel(Enum):
    """Pressure classification based on utilization percentage."""
    NORMAL = "normal"        # < 70% utilized
    WARNING = "warning"      # 70-85% utilized
    CRITICAL = "critical"    # 85-95% utilized
    EXHAUSTED = "exhausted"  # > 95% utilized

class PressureTrend(Enum):
    """Pressure direction over time."""
    STABLE = "stable"
    INCREASING = "increasing"
    DECREASING = "decreasing"
    SPIKING = "spiking"      # Rapid increase (>10% in sampling window)

@dataclass(slots=True)
class TierPressure:
    """Pressure state for a single memory tier."""
    tier: PressureTier
    device_idx: Optional[int]     # For GPU_VRAM: which GPU; None for RAM/Pagefile
    total_gb: float
    used_gb: float
    free_gb: float
    utilization_pct: float
    level: PressureLevel
    trend: PressureTrend
    lookahead_gb: float           # Estimated usage in next window
    timestamp: float              # time.time()

@dataclass(slots=True)
class DevicePressureProfile:
    """Complete pressure profile for one GPU device."""
    device_idx: int
    vram: TierPressure
    ram_pressure: TierPressure    # System RAM pressure when this GPU spills
    pagefile_pressure: TierPressure
    combined_level: PressureLevel # Worst of all tiers
    oom_risk_score: float         # 0.0-1.0 probability of OOM in next window
    recommended_actions: List[str]

@dataclass(slots=True)
class SystemPressureReport:
    """Complete system-wide pressure snapshot."""
    timestamp: float
    devices: Dict[int, DevicePressureProfile]
    system_ram: TierPressure
    pagefile: TierPressure
    global_level: PressureLevel
    critical_devices: List[int]   # Devices at CRITICAL/EXHAUSTED
    eviction_candidates: List[Tuple[int, str, float]]  # (device, model_id, size_gb)
    prefetch_blocked: List[int]   # Devices where prefetch should be deferred

class PressureMonitor:
    """
    Continuous memory pressure monitoring with configurable sampling.
    
    Usage:
        monitor = PressureMonitor(sample_interval_ms=1000)
        monitor.start()
        # ... during operation ...
        report = monitor.get_current_report()
        monitor.stop()
    """
    
    def __init__(
        self,
        gpu_priority: List[int],
        vram_per_gpu: List[float],
        ram_gb: float = 48.0,
        pagefile_gb: float = 40.0,
        sample_interval_ms: int = 1000,
        lookahead_windows: int = 3,
        trend_window_samples: int = 10
    ):
        """
        Initialize pressure monitor.
        
        Args:
            gpu_priority: GPU indices in priority order
            vram_per_gpu: Virtual VRAM budget per GPU (GiB)
            ram_gb: System RAM budget for spillover (GiB)
            pagefile_gb: Pagefile budget for spillover (GiB)
            sample_interval_ms: Sampling interval in milliseconds
            lookahead_windows: Number of windows to project for OOM prediction
            trend_window_samples: Samples used for trend calculation
        """
        ...
    
    def start(self) -> None:
        """Start background monitoring thread."""
        ...
    
    def stop(self) -> None:
        """Stop background monitoring thread."""
        ...
    
    def get_current_report(self) -> SystemPressureReport:
        """Get latest pressure snapshot (thread-safe)."""
        ...
    
    def get_device_pressure(self, device_idx: int) -> DevicePressureProfile:
        """Get pressure profile for specific GPU."""
        ...
    
    def get_tier_pressure(self, tier: PressureTier, device_idx: Optional[int] = None) -> TierPressure:
        """Get pressure for specific tier."""
        ...
    
    def check_oom_risk(self, device_idx: int, planned_allocation_gb: float = 0.0) -> Dict[str, Any]:
        """
        Check OOM risk for planned allocation.
        
        Args:
            device_idx: Target GPU
            planned_allocation_gb: Size of planned allocation
            
        Returns:
            {
                'risk_score': float,           # 0.0-1.0
                'risk_level': PressureLevel,
                'time_to_oom_ms': Optional[float],
                'can_accommodate': bool,
                'recommended_action': str      # 'proceed'|'defer'|'evict_first'|'spillover'
            }
        """
        ...
    
    def register_allocation(self, device_idx: int, size_gb: float, model_id: str) -> None:
        """Register an allocation for pressure tracking."""
        ...
    
    def register_free(self, device_idx: int, size_gb: float, model_id: str) -> None:
        """Register a deallocation for pressure tracking."""
        ...
    
    def get_eviction_recommendations(self, device_idx: int) -> List[Dict[str, Any]]:
        """
        Get models recommended for eviction based on pressure.
        
        Returns:
            List of {model_id, size_gb, heat_score, priority}
        """
        ...
    
    def should_defer_prefetch(self, target_device: int, model_size_gb: float) -> bool:
        """Check if prefetch should be deferred due to pressure."""
        ...
    
    def get_pressure_history(self, device_idx: int, seconds: float = 60.0) -> List[TierPressure]:
        """Get pressure history for analysis."""
        ...
```

### 4.2 Standalone Functions

```python
# Stateless functions for direct use without monitor instance

def sample_gpu_vram_pressure(device_idx: int, vram_budget_gb: float) -> TierPressure:
    """
    Sample current GPU VRAM pressure.
    
    Args:
        device_idx: CUDA device index
        vram_budget_gb: Virtual VRAM budget for this device
        
    Returns:
        TierPressure with current VRAM state
        
    Note:
        Calls cudaSetDevice(device_idx) before cudaMemGetInfo()
    """
    ...

def sample_system_ram_pressure(ram_budget_gb: float) -> TierPressure:
    """Sample current system RAM pressure against UMC budget."""
    ...

def sample_pagefile_pressure(pagefile_budget_gb: float) -> TierPressure:
    """Sample current pagefile pressure against UMC budget."""
    ...

def classify_pressure_level(utilization_pct: float) -> PressureLevel:
    """Classify utilization percentage into pressure level."""
    ...

def calculate_trend(history: List[float], window: int) -> PressureTrend:
    """Calculate pressure trend from utilization history."""
    ...

def project_lookahead(current_gb: float, trend: PressureTrend, 
                      rate_gb_per_sec: float, windows: int, 
                      interval_ms: int) -> float:
    """Project future memory usage based on trend."""
    ...

def calculate_oom_risk_score(pressure: TierPressure, 
                              planned_allocation_gb: float,
                              lookahead_gb: float) -> float:
    """Calculate OOM risk probability (0.0-1.0)."""
    ...

def get_cross_tier_pressure(device_idx: int, 
                            gpu_budget_gb: float,
                            ram_budget_gb: float,
                            pagefile_budget_gb: float) -> DevicePressureProfile:
    """Get combined pressure across all tiers for a device."""
    ...
```

### 4.3 Pressure Thresholds & Configuration

```python
# Default thresholds (configurable via environment)

PRESSURE_THRESHOLDS = {
    PressureLevel.NORMAL: (0.0, 70.0),
    PressureLevel.WARNING: (70.0, 85.0),
    PressureLevel.CRITICAL: (85.0, 95.0),
    PressureLevel.EXHAUSTED: (95.0, 100.0),
}

# Environment variable overrides
# UMC_V4_PRESSURE_NORMAL_MAX=70
# UMC_V4_PRESSURE_WARNING_MAX=85
# UMC_V4_PRESSURE_CRITICAL_MAX=95
# UMC_V4_PRESSURE_SAMPLE_MS=1000
# UMC_V4_PRESSURE_LOOKAHEAD_WINDOWS=3
# UMC_V4_PRESSURE_TREND_WINDOW=10

def load_pressure_config() -> Dict[str, Any]:
    """Load pressure thresholds from environment with defaults."""
    ...
```

---

## 5. Data Flow

```
PressureMonitor.start()
        │
        ▼
┌───────────────────┐
│ Background Thread │ (daemon, sample_interval_ms)
│  (while running)  │
└─────────┬─────────┘
          │
          ├──► For each GPU in gpu_priority:
          │       ├──► cudaSetDevice(idx)
          │       ├──► cudaMemGetInfo() → vram_used, vram_free
          │       ├──► NVML: get_utilization_rates(), get_temperature()
          │       └──► Build TierPressure(GPU_VRAM, idx)
          │
          ├──► System RAM:
          │       ├──► psutil.virtual_memory() → ram_used, ram_free
          │       └──► Build TierPressure(SYSTEM_RAM, None)
          │
          ├──► Pagefile:
          │       ├──► psutil.swap_memory() → pf_used, pf_free
          │       └──► Build TierPressure(PAGEFILE, None)
          │
          ├──► Update history buffers (ring buffer per device/tier)
          ├──► Calculate trends (PressureTrend)
          ├──► Project lookahead (lookahead_gb)
          ├──► Calculate OOM risk scores
          ├──► Generate eviction recommendations
          ├──► Build DevicePressureProfile per GPU
          └──► Build SystemPressureReport
                  │
                  ├──► Store as _latest_report (thread-safe)
                  ├──► Log if level >= WARNING (UMC_V4_PRESSURE_LOG=1)
                  └──► Trigger callbacks if registered
```

---

## 6. Pressure Level Classification Algorithm

```python
def classify_pressure_level(utilization_pct: float) -> PressureLevel:
    """Classify utilization into pressure level."""
    if utilization_pct >= 95.0:
        return PressureLevel.EXHAUSTED
    elif utilization_pct >= 85.0:
        return PressureLevel.CRITICAL
    elif utilization_pct >= 70.0:
        return PressureLevel.WARNING
    return PressureLevel.NORMAL

def calculate_trend(history: List[float], window: int) -> PressureTrend:
    """Calculate trend from recent utilization history."""
    if len(history) < window:
        return PressureTrend.STABLE
    
    recent = history[-window:]
    # Linear regression slope
    n = len(recent)
    x = list(range(n))
    y = recent
    
    sum_x = sum(x)
    sum_y = sum(y)
    sum_xy = sum(x[i] * y[i] for i in range(n))
    sum_x2 = sum(x[i] * x[i] for i in range(n))
    
    slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x)
    
    # Change per sample (window samples = window * interval_ms)
    change_per_sample = slope
    
    if change_per_sample > 1.0:       # >1% per sample
        return PressureTrend.SPIKING
    elif change_per_sample > 0.1:     # >0.1% per sample
        return PressureTrend.INCREASING
    elif change_per_sample < -0.1:
        return PressureTrend.DECREASING
    return PressureTrend.STABLE
```

---

## 7. OOM Risk Calculation

```python
def calculate_oom_risk_score(pressure: TierPressure,
                              planned_allocation_gb: float,
                              lookahead_gb: float) -> float:
    """
    Calculate OOM risk probability 0.0-1.0.
    
    Factors:
    - Current utilization (weight: 0.4)
    - Projected lookahead utilization (weight: 0.3)
    - Planned allocation impact (weight: 0.2)
    - Trend direction (weight: 0.1)
    """
    current_util = pressure.utilization_pct / 100.0
    projected_util = (pressure.used_gb + lookahead_gb) / pressure.total_gb
    allocation_impact = planned_allocation_gb / pressure.total_gb
    
    trend_weight = {
        PressureTrend.SPIKING: 0.15,
        PressureTrend.INCREASING: 0.05,
        PressureTrend.STABLE: 0.0,
        PressureTrend.DECREASING: -0.05,
    }[pressure.trend]
    
    risk = (
        0.4 * current_util +
        0.3 * projected_util +
        0.2 * allocation_impact +
        0.1 * max(0, trend_weight)
    )
    
    return min(1.0, max(0.0, risk))

def check_oom_risk(device_idx: int, planned_allocation_gb: float = 0.0) -> Dict:
    """Standalone OOM risk check."""
    vram_budget = _get_vram_budget(device_idx)
    pressure = sample_gpu_vram_pressure(device_idx, vram_budget)
    risk_score = calculate_oom_risk_score(pressure, planned_allocation_gb, pressure.lookahead_gb)
    
    if risk_score >= 0.9:
        risk_level = PressureLevel.EXHAUSTED
        action = "spillover"
    elif risk_score >= 0.75:
        risk_level = PressureLevel.CRITICAL
        action = "evict_first"
    elif risk_score >= 0.5:
        risk_level = PressureLevel.WARNING
        action = "defer"
    else:
        risk_level = PressureLevel.NORMAL
        action = "proceed"
    
    return {
        'risk_score': risk_score,
        'risk_level': risk_level,
        'can_accommodate': risk_score < 0.75,
        'recommended_action': action,
        'time_to_oom_ms': _estimate_time_to_oom(pressure) if risk_score > 0.5 else None
    }
```

---

## 8. Eviction Recommendation Logic

```python
def get_eviction_recommendations(device_idx: int) -> List[Dict[str, Any]]:
    """
    Recommend models for eviction based on:
    1. Heat score (access frequency, recency) - from umc_heat.py
    2. Model size (larger = more space freed)
    3. Current pressure level
    4. Transfer cost to evict (P2P vs host-staged)
    """
    from umc_gpu_scheduler import GPUScheduler
    from umc_heat import get_model_heat
    
    scheduler = GPUScheduler(_GPU_PRIORITY, _VRAM_PER_GPU)
    pressure = get_device_pressure(device_idx)
    
    candidates = []
    for model_id, placement in _PLACEMENT_CACHE.items():
        if placement.device_idx != device_idx:
            continue
        
        heat = get_model_heat(model_id)
        size_gb = _get_model_size(model_id)
        
        # Eviction priority: low heat + large size = high priority
        priority = (1.0 - heat) * 0.6 + (size_gb / pressure.vram.total_gb) * 0.4
        
        # Transfer cost estimate
        transfer_cost = _estimate_eviction_transfer_cost(model_id, device_idx)
        
        candidates.append({
            'model_id': model_id,
            'size_gb': size_gb,
            'heat_score': heat,
            'priority': priority,
            'transfer_cost_ms': transfer_cost,
            'pressure_relief_gb': size_gb
        })
    
    # Sort by priority descending
    candidates.sort(key=lambda x: x['priority'], reverse=True)
    return candidates
```

---

## 9. Configuration Parameters

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `UMC_V4_PRESSURE_SAMPLE_MS` | `1000` | Sampling interval in milliseconds |
| `UMC_V4_PRESSURE_NORMAL_MAX` | `70` | Normal max utilization % |
| `UMC_V4_PRESSURE_WARNING_MAX` | `85` | Warning max utilization % |
| `UMC_V4_PRESSURE_CRITICAL_MAX` | `95` | Critical max utilization % |
| `UMC_V4_PRESSURE_LOOKAHEAD_WINDOWS` | `3` | Number of windows to project |
| `UMC_V4_PRESSURE_TREND_WINDOW` | `10` | Samples for trend calculation |
| `UMC_V4_PRESSURE_LOG` | `1` | Log pressure changes (WARNING+) |
| `UMC_V4_PRESSURE_AUTO_EVICT` | `1` | Auto-trigger eviction at CRITICAL |
| `UMC_V4_PRESSURE_DEFER_PREFETCH` | `1` | Defer prefetch at WARNING+ |

---

## 10. Integration with Downstream Modules

```python
# umc_gpu_scheduler.py usage
from umc_memory_pressure import PressureMonitor, check_oom_risk, PressureLevel

class GPUScheduler:
    def __init__(self, gpu_priority, gpu_budgets, ram_gb, pagefile_gb):
        self.monitor = PressureMonitor(gpu_priority, gpu_budgets, ram_gb, pagefile_gb)
        self.monitor.start()
    
    def should_trigger_eviction(self, device_idx: int, free_space_gb: float, 
                                 phys_free_gb: float, threshold_gb: float) -> bool:
        pressure = self.monitor.get_device_pressure(device_idx)
        
        # Eviction triggers
        if pressure.combined_level in (PressureLevel.CRITICAL, PressureLevel.EXHAUSTED):
            return True
        if pressure.vram.utilization_pct >= 90.0:
            return True
        if free_space_gb < threshold_gb:
            return True
        return False
    
    def get_optimal_prefetch_target(self, model_size_gb: float, 
                                     current_device: int) -> Optional[int]:
        # Don't prefetch to devices under pressure
        for device_idx in self.gpu_priority:
            if device_idx == current_device:
                continue
            if self.monitor.should_defer_prefetch(device_idx, model_size_gb):
                continue
            pressure = self.monitor.get_device_pressure(device_idx)
            if pressure.vram.free_gb >= model_size_gb * 1.1:  # 10% margin
                return device_idx
        return None
    
    def prioritize_eviction_candidates(self, heat_profiles, model_sizes) -> List[int]:
        # Combine heat with pressure-driven urgency
        for device_idx in self.gpu_priority:
            pressure = self.monitor.get_device_pressure(device_idx)
            if pressure.combined_level >= PressureLevel.CRITICAL:
                # Urgent: return eviction recommendations from pressure monitor
                return [r['model_id'] for r in self.monitor.get_eviction_recommendations(device_idx)]
        # Normal: use heat-based prioritization
        ...
```

```python
# umc_memory_manager.py usage
from umc_memory_pressure import check_oom_risk, PressureLevel

class VirtualMemoryPool:
    def check_allocation_feasible(self, device_idx: int, size_gb: float, 
                                   gpu_budgets: List[float]) -> bool:
        # Check virtual budget first
        if not self._check_virtual_budget(device_idx, size_gb):
            return False
        
        # Check physical pressure
        risk = check_oom_risk(device_idx, size_gb)
        if risk['risk_level'] in (PressureLevel.CRITICAL, PressureLevel.EXHAUSTED):
            return False
        if risk['recommended_action'] == 'spillover':
            # Allow but force spillover path
            return True
        return True
    
    def enforce_memory_hierarchy(self, size_gb: float, device_idx: int, ...) -> Dict:
        risk = check_oom_risk(device_idx, size_gb)
        
        if risk['recommended_action'] == 'spillover':
            return {'location': 'cpu', 'budget_type': 'ram', 'reason': 'VRAM pressure'}
        elif risk['recommended_action'] == 'evict_first':
            # Trigger eviction then retry
            self._trigger_eviction(device_idx, size_gb)
            return self.enforce_memory_hierarchy(size_gb, device_idx, ...)
        return {'location': f'cuda:{device_idx}', 'budget_type': 'vram', 'reason': 'normal'}
```

```python
# umc_transfer_manager.py usage
from umc_memory_pressure import PressureMonitor, should_defer_prefetch

class TransferManager:
    def prefetch_model_async(self, model_weights, target_device, stream=None):
        # Check if prefetch should be deferred
        model_size_gb = sum(t.numel() * t.element_size() for t in model_weights.values()) / 1e9
        
        if self.pressure_monitor.should_defer_prefetch(target_device, model_size_gb):
            logger.warning(f"Deferring prefetch to cuda:{target_device} due to memory pressure")
            return False
        
        # Proceed with prefetch
        ...
```

---

## 11. Testing Requirements

| Test Case | Expected Behavior |
|-----------|-------------------|
| Single GPU, low utilization | NORMAL pressure, no eviction candidates |
| Dual GPU, GPU0 at 90% VRAM | GPU0=CRITICAL, eviction recommended |
| System RAM near budget | RAM tier=WARNING, spillover triggered |
| Pagefile exhausted | PAGEFILE=EXHAUSTED, allocations fail |
| Rapid allocation spike | SPIKING trend detected, lookahead projects OOM |
| NVML unavailable | Falls back to torch.cuda allocation tracking |
| Pressure monitor start/stop | Clean thread lifecycle, no leaks |
| Concurrent access | Thread-safe report retrieval |
| OOM risk with planned allocation | Risk score increases with allocation size |

---

## 12. Relationship to Other Phases

| Phase | Relationship |
|-------|--------------|
| Phase 1 (Diagnostics) | Consumes physical VRAM from diagnostics |
| Phase 2 (Runtime) | Uses CUDA context for accurate memory queries |
| Phase 3 (Topology) | Transfer cost estimates for eviction recommendations |
| Phase 4 (Scheduler) | Primary consumer for eviction/prefetch decisions |
| Phase 5 (Transfer) | Prefetch deferral based on pressure |
| Phase 7 (Placement) | Pressure-aware device selection |
| Phase 8 (Engineering API) | Exposes pressure metrics via `get_system_state()` |

---

## 13. Extension Points

Future enhancements (no core changes needed):
- **ML-based prediction**: Train on allocation patterns for better lookahead
- **Custom pressure tiers**: Add VRAM compression tier (zRAM)
- **Per-process pressure**: Track pressure per ComfyUI process
- **Pressure callbacks**: Event-driven notifications for external tools

---

*End of Phase 6 Specification*