# Phase 7: Placement Validation — Technical Specification

**Version:** 1.0
**Date:** 2026-11-25
**Status:** Specification Only — No Implementation
**Module:** `src/umc_placement_validator.py`
**Dependencies:** `umc_gpu_diagnostics.py`, `umc_memory_pressure.py`, `umc_gpu_scheduler.py`, `umc_topology.py`, `umc_cuda_runtime.py`

---

## 1. Purpose

Validate and enforce correct model placement decisions across the UMC multi-GPU system. Ensure AIMDO VRAM virtualization and UMC multi-GPU placement coexist correctly. Provide runtime verification that placement decisions match actual GPU memory state.

## 2. Scope

| In Scope | Out of Scope |
|----------|--------------|
| AIMDO/UMC coexistence strategy | Model loading execution |
| Placement decision validation | Transfer execution (transfer_manager) |
| Runtime placement verification | Scheduler policy (scheduler_metrics) |
| Physical vs virtual budget reconciliation | Memory allocation (memory_manager) |
| Diagnostic placement evidence | ComfyUI patching logic |

---

## 3. Architecture Constraints

### 3.1 Non-Negotiable Rules
- **AIMDO compatibility is paramount**: UMC placement CANNOT break AIMDO's VRAM virtualization
- **Physical metrics preferred**: Validation uses NVML physical VRAM, not just virtual accounting
- **No ComfyUI source modification**: Validation runs as overlay, not patch
- **VBAR/HostBuffer are device-bound**: Cross-GPU relocation of AIMDO-managed models is blocked
- **aimdo_enabled flag is authoritative**: When True, UMC placement defers to AIMDO for device assignment

### 3.2 Coexistence Strategy

Based on AIMDO integration analysis (AIMDO_INTEGRATION_ARCHITECTURE_REPORT.md):

```
CURRENT (Problematic):
  ComfyUI → AIMDO (aimdo_enabled=True) → CoreModelPatcher → cuda:0 ONLY

PROPOSED (Validated Coexistence):
  ComfyUI → UMC Placement (device selection) → AIMDO (VRAM virtualization on selected device) → CUDA
```

**Key Insight**: UMC placement decides *which GPU*; AIMDO manages *VRAM virtualization on that GPU*. These are orthogonal responsibilities.

### 3.3 Minimal Changes Required

1. **In `umc_placement.py`**: Allow `_pick_gpu_for_model()` to execute even when `aimdo_enabled=True`
2. **In `umc_placement.py`**: Allow `_patched_get_torch_device()` to return UMC-selected device when AIMDO active
3. **In `umc_placement.py`**: Block cross-GPU relocation for AIMDO-managed models (VBAR/HostBuffer constraint)
4. **Add validation hook**: Verify AIMDO context exists on selected device before placement

---

## 4. Public API Specification

### 4.1 Core Types

```python
# src/umc_placement_validator.py

from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field
from enum import Enum
import time
import threading

class CoexistenceMode(Enum):
    """AIMDO/UMC coexistence strategy."""
    UMC_ONLY = "umc_only"              # AIMDO disabled, UMC manages everything
    AIMDO_ONLY = "aimdo_only"          # UMC placement disabled, AIMDO manages VRAM
    COEXIST_PLACEMENT = "coexist_placement"  # UMC selects device, AIMDO virtualizes VRAM on that device
    COEXIST_FULL = "coexist_full"      # Experimental: UMC placement + AIMDO cross-GPU (not recommended)

class ValidationResult(Enum):
    """Result of placement validation."""
    VALID = "valid"
    WARNING = "warning"
    INVALID = "invalid"
    CONFLICT = "conflict"              # AIMDO/UMC conflict detected

class PlacementConstraint(Enum):
    """Constraints on model placement."""
    NONE = "none"
    AIMDO_BOUND = "aimdo_bound"        # Model bound to device by AIMDO (VBAR/HostBuffer)
    P2P_REQUIRED = "p2p_required"      # Model needs P2P to peer
    NUMA_PREFERRED = "numa_preferred"  # Prefer same NUMA node
    VRAM_EXCLUSIVE = "vram_exclusive"  # Requires exclusive VRAM access

@dataclass(slots=True)
class PlacementDecision:
    """A single model placement decision."""
    model_id: str
    model_type: str              # "unet", "vae", "text_encoder", "clip", "controlnet", etc.
    size_gb: float
    target_device: int
    constraint: PlacementConstraint
    aimdo_managed: bool
    virtual_budget_gb: float
    physical_vram_free_gb: float
    timestamp: float
    reasoning: str

@dataclass(slots=True)
class ValidationReport:
    """Complete placement validation report."""
    timestamp: float
    coexistence_mode: CoexistenceMode
    aimdo_enabled: bool
    decisions: List[PlacementDecision]
    conflicts: List[Dict[str, Any]]
    warnings: List[str]
    physical_vs_virtual: Dict[int, Dict[str, float]]  # per GPU
    overall_result: ValidationResult
    recommendations: List[str]

@dataclass(slots=True)
class AimdoContextStatus:
    """AIMDO context status per device."""
    device_idx: int
    context_exists: bool
    context_initialized: bool
    vbar_allocated_gb: float
    host_buffer_gb: float
    models_bound: List[str]
    can_accept_new_model: bool
    max_model_size_gb: float

class PlacementValidator:
    """
    Validates UMC placement decisions against physical reality and AIMDO constraints.
    
    Usage:
        validator = PlacementValidator(gpu_priority, vram_budgets, ram_gb, pagefile_gb)
        report = validator.validate_all_placements(current_placements)
        if report.overall_result != ValidationResult.VALID:
            logger.warning(f"Placement issues: {report.conflicts}")
    """
    
    def __init__(
        self,
        gpu_priority: List[int],
        vram_per_gpu: List[float],
        ram_gb: float = 48.0,
        pagefile_gb: float = 40.0,
        coexistence_mode: CoexistenceMode = CoexistenceMode.COEXIST_PLACEMENT
    ):
        """
        Initialize placement validator.
        
        Args:
            gpu_priority: GPU indices in priority order
            vram_per_gpu: Virtual VRAM budget per GPU (GiB)
            ram_gb: System RAM budget for spillover (GiB)
            pagefile_gb: Pagefile budget for spillover (GiB)
            coexistence_mode: AIMDO/UMC coexistence strategy
        """
        ...
    
    def validate_all_placements(self, placements: Dict[str, Dict[str, Any]]) -> ValidationReport:
        """
        Validate all current model placements.
        
        Args:
            placements: {model_id: {device_idx, model_type, size_gb, aimdo_managed, ...}}
            
        Returns:
            ValidationReport with conflicts, warnings, recommendations
        """
        ...
    
    def validate_single_placement(
        self, 
        model_id: str,
        model_type: str,
        size_gb: float,
        target_device: int,
        aimdo_managed: bool = False,
        current_placements: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Validate a single proposed placement.
        
        Args:
            model_id: Model identifier
            model_type: Type of model
            size_gb: Model size in GiB
            target_device: Proposed target GPU
            aimdo_managed: Whether AIMDO will manage this model
            current_placements: Existing placements for conflict check
            
        Returns:
            {
                'valid': bool,
                'conflicts': List[str],
                'warnings': List[str],
                'reasoning': str,
                'physical_free_after': float,
                'virtual_free_after': float,
                'constraint': PlacementConstraint
            }
        """
        ...
    
    def get_aimdo_context_status(self, device_idx: int) -> AimdoContextStatus:
        """
        Get AIMDO context status for a device.
        
        Queries AIMDO control module for per-device context state.
        
        Args:
            device_idx: CUDA device index
            
        Returns:
            AimdoContextStatus with context state
        """
        ...
    
    def check_aimdo_context_ready(self, device_idx: int, required_gb: float) -> bool:
        """
        Check if AIMDO context on device can accept a model of given size.
        
        Args:
            device_idx: Target GPU
            required_gb: Model size needed
            
        Returns:
            True if context exists and has capacity
        """
        ...
    
    def reconcile_physical_virtual(self) -> Dict[int, Dict[str, float]]:
        """
        Reconcile physical VRAM (NVML) vs virtual budgets (UMC accounting).
        
        Returns:
            Per-GPU dict with: physical_total, physical_free, virtual_budget, 
            virtual_used, discrepancy_gb, discrepancy_pct
        """
        ...
    
    def detect_placement_conflicts(self, placements: Dict) -> List[Dict[str, Any]]:
        """
        Detect conflicts in current placements.
        
        Conflicts:
        - AIMDO-bound model on device without AIMDO context
        - Multiple models exceeding physical VRAM
        - P2P required but not enabled
        - NUMA mismatch for related models
        - Cross-GPU AIMDO relocation attempt
        """
        ...
    
    def get_recommended_device(
        self, 
        model_size_gb: float,
        model_type: str,
        aimdo_managed: bool = False,
        related_models: Optional[List[str]] = None
    ) -> Tuple[int, str]:
        """
        Get recommended device for a model considering all constraints.
        
        Returns:
            (device_idx, reasoning)
        """
        ...
    
    def verify_placement_execution(self, model_id: str, expected_device: int) -> Dict[str, Any]:
        """
        Verify a model was actually placed on expected device.
        
        Checks: torch.cuda.device_of(model), actual VRAM allocation, AIMDO binding.
        
        Returns:
            {'verified': bool, 'actual_device': int, 'discrepancy': str}
        """
        ...

# Standalone functions

def detect_coexistence_mode() -> CoexistenceMode:
    """Detect current AIMDO/UMC coexistence mode from runtime state."""
    ...

def get_aimdo_enabled_state() -> bool:
    """Get current aimdo_enabled flag from ComfyUI memory_management."""
    ...

def validate_aimdo_umc_compatibility() -> Dict[str, Any]:
    """Validate AIMDO and UMC can coexist with current configuration."""
    ...

def check_cross_gpu_relocation_blocked(model_id: str, from_device: int, to_device: int) -> bool:
    """Check if AIMDO VBAR/HostBuffer blocks cross-GPU relocation."""
    ...
```

### 4.2 Coexistence Mode Logic

```python
def detect_coexistence_mode() -> CoexistenceMode:
    """
    Determine coexistence mode from runtime state.
    
    Logic:
    1. If aimdo_enabled == False → UMC_ONLY
    2. If UMC_V4_AIMDO_MULTIGPU == 1 → COEXIST_FULL (experimental)
    3. If UMC_V4_MULTI_GPU == 0 → AIMDO_ONLY
    4. Default → COEXIST_PLACEMENT (recommended)
    """
    import os
    from comfy.memory_management import aimdo_enabled
    
    if not aimdo_enabled:
        return CoexistenceMode.UMC_ONLY
    
    if os.environ.get("UMC_V4_AIMDO_MULTIGPU") == "1":
        return CoexistenceMode.COEXIST_FULL
    
    if os.environ.get("UMC_V4_MULTI_GPU") == "0":
        return CoexistenceMode.AIMDO_ONLY
    
    return CoexistenceMode.COEXIST_PLACEMENT
```

---

## 5. Coexistence Strategy Detail

### 5.1 COEXIST_PLACEMENT (Recommended)

```
┌─────────────────────────────────────────────────────────────────┐
│                    PLACEMENT DECISION FLOW                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Model Load Request                                             │
│       │                                                         │
│       ▼                                                         │
│  ┌─────────────┐                                                │
│  │ UMC Placement│  ──► Selects target GPU based on:            │
│  │  Validator   │      - VRAM budget availability               │
│  └──────┬──────┘      - Model priority (UNet first)            │
│         │           - Topology affinity (P2P, NUMA)            │
│         │           - AIMDO context readiness                  │
│         ▼                                                         │
│  ┌─────────────┐                                                │
│  │ AIMDO Check  │  ──► Verify AIMDO context exists on          │
│  │              │      target device, has capacity             │
│  └──────┬──────┘                                                │
│         │                                                         │
│         ▼                                                         │
│  ┌─────────────┐                                                │
│  │ Device       │  ──► Return selected device to ComfyUI       │
│  │ Assignment   │      (patched_get_torch_device)              │
│  └─────────────┘                                                │
│         │                                                         │
│         ▼                                                         │
│  ┌─────────────┐                                                │
│  │ AIMDO Init   │  ──► AIMDO creates VBAR/HostBuffer on        │
│  │ (on device)  │      SELECTED device, manages VRAM           │
│  └─────────────┘                                                │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 Constraint Enforcement

| Constraint | Enforcement Point | Action if Violated |
|------------|-------------------|-------------------|
| `AIMDO_BOUND` | `_pick_gpu_for_model()` | Restrict to device with AIMDO context |
| `P2P_REQUIRED` | `_pick_gpu_for_model()` | Only GPUs with P2P to peer |
| `VRAM_EXCLUSIVE` | `validate_single_placement()` | Reject if shared VRAM would exceed |
| Cross-GPU relocation | `_try_move_cold_to_next_gpu()` | Block if `aimdo_managed=True` |

---

## 6. Validation Algorithms

### 6.1 Physical vs Virtual Reconciliation

```python
def reconcile_physical_virtual(self) -> Dict[int, Dict[str, float]]:
    """Compare NVML physical VRAM against UMC virtual accounting."""
    from umc_gpu_diagnostics import get_physical_vram_info
    from umc_memory_manager import get_virtual_usage
    
    results = {}
    for idx in self.gpu_priority:
        phys = get_physical_vram_info(idx)
        virt = get_virtual_usage(idx)
        
        results[idx] = {
            'physical_total_gb': phys.total_gb,
            'physical_free_gb': phys.free_gb,
            'physical_used_gb': phys.used_gb,
            'virtual_budget_gb': self.vram_budgets[idx],
            'virtual_used_gb': virt.used_gb,
            'virtual_free_gb': virt.free_gb,
            'discrepancy_gb': self.vram_budgets[idx] - phys.total_gb,
            'discrepancy_pct': ((self.vram_budgets[idx] - phys.total_gb) / phys.total_gb) * 100,
            'utilization_physical_pct': (phys.used_gb / phys.total_gb) * 100,
            'utilization_virtual_pct': (virt.used_gb / self.vram_budgets[idx]) * 100,
        }
    
    return results
```

### 6.2 AIMDO Context Validation

```python
def check_aimdo_context_ready(self, device_idx: int, required_gb: float) -> bool:
    """
    Verify AIMDO context exists and can accommodate model.
    
    Queries: comfy_aimdo.control.get_device_context(device_idx)
    """
    try:
        import comfy_aimdo.control as aimdo_control
        
        # Check if context exists for this device
        context = aimdo_control.get_device_context(device_idx)
        if context is None:
            return False
        
        # Check if initialized
        if not context.initialized:
            return False
        
        # Check VBAR capacity
        vbar_free = context.vbar_total_gb - context.vbar_used_gb
        if vbar_free < required_gb:
            return False
        
        # Check Host Buffer capacity
        hb_free = context.host_buffer_total_gb - context.host_buffer_used_gb
        if hb_free < required_gb * 0.1:  # 10% host buffer reserve
            return False
        
        return True
        
    except (ImportError, AttributeError):
        # AIMDO not available or API changed
        return False
```

### 6.3 Cross-GPU Relocation Blocking

```python
def check_cross_gpu_relocation_blocked(model_id: str, from_device: int, to_device: int) -> bool:
    """
    Check if AIMDO VBAR/HostBuffer prevents cross-GPU move.
    
    AIMDO creates per-device VBAR (Virtual Buffer Address Range) and HostBuffer.
    These are bound to the device context at creation time.
    Moving a model to a different GPU would require recreating VBAR/HostBuffer.
    """
    if from_device == to_device:
        return False
    
    # Check if model is AIMDO-managed
    from umc_placement import _PLACEMENT_CACHE
    placement = _PLACEMENT_CACHE.get(model_id)
    if placement and placement.get('aimdo_managed'):
        return True  # BLOCKED: AIMDO models cannot cross GPUs
    
    return False
```

---

## 7. Diagnostic Output Format

### 7.1 Console Output (UMC_DEBUG_GPU_PLACEMENT=1)

```
=== PLACEMENT VALIDATION REPORT ===
Timestamp: 2026-11-25 14:32:15
Coexistence Mode: COEXIST_PLACEMENT
AIMDO Enabled: True

DECISIONS:
  model: flux1-dev-unet (unet, 12.4 GB) → cuda:0
    constraint: NONE, aimdo_managed: True
    physical_free: 3.2 GB, virtual_free: 2.8 GB
    reasoning: Largest model → primary GPU (RTX 5060 Ti), AIMDO context ready

  model: ae.safetensors (vae, 0.3 GB) → cuda:1
    constraint: NONE, aimdo_managed: True
    physical_free: 10.8 GB, virtual_free: 11.2 GB
    reasoning: Secondary model → secondary GPU (RTX 3060), AIMDO context ready

  model: t5xxl_fp16.safetensors (text_encoder, 4.7 GB) → cuda:1
    constraint: NONE, aimdo_managed: True
    physical_free: 10.8 GB, virtual_free: 11.2 GB
    reasoning: Text encoder → secondary GPU, fits with VAE

PHYSICAL vs VIRTUAL RECONCILIATION:
  cuda:0 (RTX 5060 Ti): physical=16.0GB, virtual=16.0GB, discrepancy=0.0GB (0%)
  cuda:1 (RTX 3060):   physical=12.0GB, virtual=12.0GB, discrepancy=0.0GB (0%)

CONFLICTS: 0
WARNINGS: 0
OVERALL: VALID
RECOMMENDATIONS: None
```

### 7.2 JSON Output (for tooling)

```json
{
  "timestamp": 1732554735.123,
  "coexistence_mode": "coexist_placement",
  "aimdo_enabled": true,
  "decisions": [
    {
      "model_id": "flux1-dev-unet",
      "model_type": "unet",
      "size_gb": 12.4,
      "target_device": 0,
      "constraint": "none",
      "aimdo_managed": true,
      "virtual_budget_gb": 16.0,
      "physical_vram_free_gb": 3.2,
      "reasoning": "Largest model → primary GPU, AIMDO context ready"
    }
  ],
  "conflicts": [],
  "warnings": [],
  "physical_vs_virtual": {
    "0": {"physical_total_gb": 16.0, "physical_free_gb": 3.2, "virtual_budget_gb": 16.0, "discrepancy_gb": 0.0},
    "1": {"physical_total_gb": 12.0, "physical_free_gb": 10.8, "virtual_budget_gb": 12.0, "discrepancy_gb": 0.0}
  },
  "overall_result": "valid",
  "recommendations": []
}
```

---

## 8. Configuration Parameters

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `UMC_V4_COEXISTENCE_MODE` | `coexist_placement` | `umc_only`, `aimdo_only`, `coexist_placement`, `coexist_full` |
| `UMC_V4_AIMDO_MULTIGPU` | `0` | Enable experimental AIMDO cross-GPU (1=on) |
| `UMC_V4_VALIDATE_PLACEMENT` | `1` | Enable placement validation |
| `UMC_V4_VALIDATION_LOG` | `1` | Log validation results |
| `UMC_V4_PHYSICAL_VS_VIRTUAL_ALERT` | `10` | Alert threshold % for physical/virtual discrepancy |
| `UMC_V4_BLOCK_CROSS_GPU_AIMDO` | `1` | Block cross-GPU relocation for AIMDO models |

---

## 9. Testing Requirements

| Test Case | Expected Behavior |
|-----------|-------------------|
| AIMDO disabled | COEXIST_MODE=UMC_ONLY, full UMC placement |
| AIMDO enabled, single GPU | COEXIST_MODE=COEXIST_PLACEMENT, device 0 only |
| AIMDO enabled, dual GPU | COEXIST_MODE=COEXIST_PLACEMENT, UMC selects device |
| AIMDO context missing on device | Placement redirected to device with context |
| Cross-GPU move attempted on AIMDO model | Blocked, warning logged |
| Physical > Virtual VRAM budget | WARNING, discrepancy alert |
| Virtual > Physical VRAM budget | CRITICAL, allocation blocked |
| P2P required but disabled | Placement avoids that GPU pair |

---

## 10. Integration with Other Phases

| Phase | Integration Point |
|-------|-------------------|
| Phase 1 (Diagnostics) | Consumes physical VRAM for reconciliation |
| Phase 2 (Runtime) | Uses CUDA context for device queries |
| Phase 3 (Topology) | Consumes P2P/NUMA for constraint checking |
| Phase 4 (Scheduler) | Validates scheduler placement decisions |
| Phase 5 (Transfer) | Verifies transfer target device readiness |
| Phase 6 (Pressure) | Considers pressure in validation |
| Phase 8 (Engineering API) | Exposes validation via `get_system_state()` |

---

## 11. Minimal Code Changes Required

### 11.1 In `src/umc_placement.py` - `_pick_gpu_for_model()`

```python
# CURRENT (lines 131-142):
def _pick_gpu_for_model(model_type: str = "unet") -> Optional[torch.device]:
    global aimdo_enabled
    if aimdo_enabled:
        return None  # <-- THIS BLOCKS UMC PLACEMENT

# PROPOSED:
def _pick_gpu_for_model(model_type: str = "unet") -> Optional[torch.device]:
    global aimdo_enabled
    from umc_placement_validator import detect_coexistence_mode, CoexistenceMode
    
    mode = detect_coexistence_mode()
    if mode == CoexistenceMode.AIMDO_ONLY:
        return None  # UMC placement explicitly disabled
    
    # COEXIST_PLACEMENT and COEXIST_FULL: ALLOW placement
    # UMC_ONLY: aimdo_enabled is False anyway
    # Continue with UMC placement logic...
```

### 11.2 In `src/umc_placement.py` - `_patched_get_torch_device()`

```python
# CURRENT (line ~278):
if _MULTI_GPU and len(_GPU_PRIORITY) > 1:
    picked = _pick_gpu_for_model()
    if picked is not None:
        return picked
# Falls through to primary GPU

# PROPOSED:
if _MULTI_GPU and len(_GPU_PRIORITY) > 1:
    from umc_placement_validator import validate_single_placement, CoexistenceMode
    
    picked = _pick_gpu_for_model()
    if picked is not None:
        # Validate placement before committing
        validation = validate_single_placement(
            model_id=_current_model_id,
            model_type="unet",
            size_gb=_estimate_model_size(_current_model_id),
            target_device=picked.index,
            aimdo_managed=aimdo_enabled
        )
        if validation['valid']:
            return picked
        else:
            logger.warning(f"Placement validation failed for {_current_model_id}: {validation['conflicts']}")
            # Fall through to next best device or primary
```

### 11.3 In `src/umc_placement.py` - `_try_move_cold_to_next_gpu()`

```python
# ADD at start of function:
from umc_placement_validator import check_cross_gpu_relocation_blocked

if check_cross_gpu_relocation_blocked(model_id, src_device, dst_device):
    logger.info(f"Cross-GPU relocation blocked for {model_id} (AIMDO-bound)")
    return False
```

---

## 12. Extension Points

Future enhancements:
- **Dynamic coexistence switching**: Change mode at runtime without restart
- **Per-model coexistence policy**: Some models UMC-only, others AIMDO-managed
- **Validation hooks**: Custom validation rules via plugin system
- **Predictive validation**: Validate placement before model load request

---

*End of Phase 7 Specification*