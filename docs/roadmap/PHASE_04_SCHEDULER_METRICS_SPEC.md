# Phase 4: GPU Scheduler Metrics — Technical Specification

**Version:** 1.0
**Date:** 2026-11-25
**Status:** Specification Only — No Implementation
**Module:** `src/umc_scheduler_metrics.py`
**Dependencies:** `umc_gpu_diagnostics.py` (physical metrics), `umc_memory_manager.py` (budget tracking), `umc_topology.py` (transfer estimates), `umc_multigpu_tools.py` (placement strategies)

---

## 1. Purpose

Provide GPU scheduling metrics and decision-making utilities for intelligent model placement, load balancing, eviction prioritization, and allocation timing optimization. This module serves as the decision engine for multi-GPU orchestration.

## 2. Scope

| In Scope | Out of Scope |
|----------|--------------|
| GPU load calculation & distribution | ComfyUI execution engine modification |
| Eviction candidate prioritization | Actual model migration (transfer_manager) |
| Prefetch target selection | Kernel scheduling (CUDA-level) |
| Allocation time estimation | AIMDO internal scheduling |
| Placement scoring & strategy selection | Physical memory allocation (memory_manager) |

---

## 3. Architecture Constraints

### 3.1 Non-Negotiable Rules
- **Budget-aware**: All decisions respect `UMC_V4_VRAM_PER_GPU` virtual budgets
- **Physical validation**: Cross-reference with `umc_gpu_diagnostics.get_physical_vram_gb()`
- **Topology-aware**: Use `umc_topology.get_optimal_transfer_path()` for transfer cost estimates
- **AIMDO coexistence**: When `aimdo_enabled=True`, defer relocation decisions but allow initial placement
- **Graceful degradation**: If metrics unavailable, use safe defaults (first-fit)

### 3.2 Integration Points
- Called by `umc_placement.py:_pick_gpu_for_model()` for placement decisions
- Called by `umc_placement.py:_try_move_cold_to_next_gpu()` for migration
- Used by `umc_transfer_manager.py` for prefetch scheduling
- Feeds `umc_gpu_diagnostics.get_full_diagnostics()` for reporting

---

## 4. Public API Specification

### 4.1 Core Types

```python
# src/umc_scheduler_metrics.py

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import time

class ComponentType(Enum):
    """Model component types for placement priority."""
    UNET = "unet"
    VAE = "vae"
    TEXT_ENCODER = "text_encoder"
    CLIP = "clip"
    T5 = "t5"
    CONTROLNET = "controlnet"
    INTERMEDIATE = "intermediate"  # Latents, attention masks, etc.
    UNKNOWN = "unknown"

class PlacementStrategy(Enum):
    """Placement strategy classification."""
    STRATEGY_A_DATA_PARALLEL = "data_parallel"      # Same model replicated
    STRATEGY_B_MODEL_PARALLEL = "model_parallel"    # Components split across GPUs
    STRATEGY_C_HYBRID = "hybrid"                    # Mix based on component sizes
    STRATEGY_D_SINGLE_GPU = "single_gpu"            # All on primary GPU

class EvictionReason(Enum):
    """Reasons for model eviction."""
    BUDGET_EXCEEDED = "budget_exceeded"
    PRESSURE_CRITICAL = "pressure_critical"
    PRIORITY_PREEMPTION = "priority_preemption"
    IDLE_TIMEOUT = "idle_timeout"
    MANUAL = "manual"

@dataclass(slots=True)
class GPULoadSnapshot:
    """Point-in-time GPU load measurement."""
    device_idx: int
    timestamp_ns: int
    virtual_used_gb: float
    virtual_budget_gb: float
    physical_used_gb: float
    physical_total_gb: float
    utilization_pct: float
    pressure_level: str  # normal, warning, critical, exhausted
    active_models: List[str]  # model_ids currently on this GPU

@dataclass(slots=True)
class LoadDistribution:
    """Load distribution across all GPUs."""
    per_gpu: Dict[int, GPULoadSnapshot]
    total_virtual_used_gb: float
    total_virtual_budget_gb: float
    total_physical_used_gb: float
    total_physical_total_gb: float
    max_pressure_level: str
    is_balanced: bool
    imbalance_ratio: float  # max_load / min_load (1.0 = perfect)

@dataclass(slots=True)
class PlacementScore:
    """Score for placing a model on a specific device."""
    device_idx: int
    component_type: ComponentType
    model_size_gb: float
    score: float  # Higher = better fit
    free_after_gb: float
    pressure_after: str
    transfer_cost_ms: float  # Estimated cost if moving from another GPU
    topology_bonus: float  # Bonus for NVLink/same-root-complex
    reasoning: List[str]

@dataclass(slots=True)
class EvictionCandidate:
    """Model candidate for eviction."""
    model_id: str
    device_idx: int
    size_gb: float
    heat_score: float  # 0=cold, 1=hot (access frequency × recency)
    last_access_ns: int
    component_type: ComponentType
    eviction_reason: EvictionReason
    estimated_free_gb: float  # Space freed if evicted

@dataclass(slots=True)
class PrefetchPlan:
    """Prefetch scheduling plan."""
    model_id: str
    target_device: int
    size_gb: float
    priority: int  # Higher = more urgent
    estimated_transfer_ms: float
    recommended_start_ns: int  # When to start prefetch
    deadline_ns: int  # Must complete by this time
    dependencies: List[str]  # Other model_ids that must be prefetched first

@dataclass(slots=True)
class AllocationEstimate:
    """Time/cost estimate for allocation."""
    size_gb: float
    target_device: int
    estimated_ms: float
    breakdown: Dict[str, float]  # 'alloc', 'transfer', 'prefetch', 'sync'
    requires_eviction: bool
    eviction_candidates: List[EvictionCandidate]
    fallback_device: Optional[int]
```

### 4.2 Scheduler Class

```python
class GPUScheduler:
    """
    Multi-GPU scheduling engine for placement, eviction, and prefetch decisions.
    
    Maintains internal state for load tracking and heat profiles.
    Thread-safe for concurrent access from placement hooks.
    """
    
    def __init__(
        self,
        gpu_priority: List[int],
        gpu_budgets: List[float],  # virtual VRAM per GPU in GB
        topology_module = None,  # umc_topology module reference
        diagnostics_module = None,  # umc_gpu_diagnostics module reference
        memory_manager_module = None,  # umc_memory_manager module reference
    ):
        """
        Initialize scheduler with device configuration.
        
        Args:
            gpu_priority: Ordered list of GPU indices by priority (e.g., [0, 1])
            gpu_budgets: Virtual VRAM budget per GPU in GB (same order as priority)
            topology_module: Optional umc_topology module for transfer estimates
            diagnostics_module: Optional umc_gpu_diagnostics for physical metrics
            memory_manager_module: Optional umc_memory_manager for budget checks
        """
        ...
    
    def calculate_load_distribution(self) -> LoadDistribution:
        """
        Calculate current load distribution across all GPUs.
        
        Returns:
            LoadDistribution with per-GPU snapshots and aggregate metrics
            
        Side Effects:
            - Queries physical VRAM via diagnostics module
            - Reads virtual allocations from memory manager
            - Updates internal load cache
        """
        ...
    
    def get_device_load(self, device_idx: int) -> GPULoadSnapshot:
        """
        Get load snapshot for a specific device.
        
        Args:
            device_idx: CUDA device index
            
        Returns:
            GPULoadSnapshot with current metrics
        """
        ...
    
    def calculate_placement_scores(
        self,
        component_type: ComponentType,
        model_size_gb: float,
        candidate_devices: Optional[List[int]] = None,
        current_device: Optional[int] = None,
    ) -> List[PlacementScore]:
        """
        Score all candidate devices for placing a model component.
        
        Args:
            component_type: Type of model component (UNET, VAE, etc.)
            model_size_gb: Estimated VRAM requirement in GB
            candidate_devices: Devices to evaluate (default: all in priority)
            current_device: Current device if migrating (for transfer cost)
            
        Returns:
            List of PlacementScore sorted by score descending (best first)
            
        Scoring Factors:
            1. Budget fit (free space after allocation) — weight 0.4
            2. Pressure level after allocation — weight 0.2
            3. Transfer cost from current_device — weight 0.2
            4. Topology bonus (NVLink/same root) — weight 0.1
            5. Priority order preference — weight 0.1
        """
        ...
    
    def select_best_device(
        self,
        component_type: ComponentType,
        model_size_gb: float,
        candidate_devices: Optional[List[int]] = None,
    ) -> Optional[int]:
        """
        Select optimal device for model placement.
        
        Args:
            component_type: Type of model component
            model_size_gb: VRAM requirement in GB
            candidate_devices: Devices to consider (default: priority order)
            
        Returns:
            Best device index or None if no device fits
        """
        ...
    
    def prioritize_eviction_candidates(
        self,
        device_idx: int,
        required_gb: float,
        heat_profiles: Dict[str, float],
        model_sizes: Dict[str, float],
        model_types: Dict[str, ComponentType],
        model_last_access: Dict[str, int],
    ) -> List[EvictionCandidate]:
        """
        Rank models for eviction to free required space.
        
        Args:
            device_idx: GPU to evict from
            required_gb: Minimum GB to free
            heat_profiles: {model_id: heat_score} 0=cold, 1=hot
            model_sizes: {model_id: size_gb}
            model_types: {model_id: ComponentType}
            model_last_access: {model_id: timestamp_ns}
            
        Returns:
            Ordered list of EvictionCandidate (coldest first)
            Stops when cumulative freed >= required_gb
            
        Priority Order:
            1. Lowest heat score (coldest)
            2. Smallest size (easier to re-prefetch)
            3. Lowest component priority (INTERMEDIATE first, UNET last)
            4. Oldest last access
        """
        ...
    
    def should_trigger_eviction(
        self,
        device_idx: int,
        free_space_gb: float,
        phys_free_gb: float,
        threshold_gb: float = 0.5,
    ) -> bool:
        """
        Determine if eviction should be triggered proactively.
        
        Args:
            device_idx: GPU to check
            free_space_gb: Virtual free space
            phys_free_gb: Physical free VRAM (from NVML)
            threshold_gb: Proactive threshold (default 512MB)
            
        Returns:
            True if eviction should run now
        """
        ...
    
    def get_optimal_prefetch_target(
        self,
        model_size_gb: float,
        current_device: Optional[int] = None,
        exclude_devices: Optional[List[int]] = None,
    ) -> Optional[int]:
        """
        Find best device for prefetch based on available space.
        
        Args:
            model_size_gb: Size of model to prefetch
            current_device: Current device (prefer different for redundancy)
            exclude_devices: Devices to skip
            
        Returns:
            Best device index or None
        """
        ...
    
    def estimate_allocation_time_ms(
        self,
        size_gb: float,
        device_idx: int,
        current_device: Optional[int] = None,
        transfer_type: str = "auto",  # auto, p2p, host, unified
    ) -> AllocationEstimate:
        """
        Estimate time to allocate/move model.
        
        Args:
            size_gb: Model size in GB
            device_idx: Target device
            current_device: Source device if migrating
            transfer_type: Transfer method preference
            
        Returns:
            AllocationEstimate with detailed breakdown
        """
        ...
    
    def create_prefetch_plan(
        self,
        model_id: str,
        model_size_gb: float,
        target_device: int,
        deadline_ns: int,
        dependencies: Optional[List[str]] = None,
    ) -> PrefetchPlan:
        """
        Create prefetch scheduling plan.
        
        Args:
            model_id: Unique model identifier
            model_size_gb: Model size in GB
            target_device: Target GPU for prefetch
            deadline_ns: Must be ready by this timestamp
            dependencies: Other models that must prefetch first
            
        Returns:
            PrefetchPlan with timing recommendations
        """
        ...
    
    def record_model_access(self, model_id: str, device_idx: int) -> None:
        """
        Record model access for heat tracking.
        
        Args:
            model_id: Model identifier
            device_idx: GPU where accessed
        """
        ...
    
    def record_model_load(self, model_id: str, device_idx: int, size_gb: float, component_type: ComponentType) -> None:
        """Record model load for load tracking."""
        ...
    
    def record_model_free(self, model_id: str, device_idx: int) -> None:
        """Record model free for load tracking."""
        ...
    
    def compute_scheduling_priority(
        self,
        component_type: ComponentType,
        model_size_gb: float,
        device_loads: Dict[int, float],
    ) -> int:
        """
        Compute placement priority for component.
        
        Higher priority = place first.
        
        Priority Rules:
            - UNET: 1000 (largest, most compute-intensive)
            - VAE: 500 (medium, needed for decode)
            - TEXT_ENCODER/CLIP/T5: 300 (smaller, can be on slower GPU)
            - CONTROLNET: 400 (depends on pipeline)
            - INTERMEDIATE: 100 (transient)
            
        Args:
            component_type: Model component type
            model_size_gb: Size in GB
            device_loads: Current load per device
            
        Returns:
            Priority integer (higher = more important)
        """
        ...
    
    def balance_gpu_load(
        self,
        target_device: int,
        all_devices: List[int],
        load_threshold_pct: float = 80.0,
    ) -> Dict[str, Any]:
        """
        Evaluate if load balancing migration should trigger.
        
        Args:
            target_device: Device to evaluate
            all_devices: All available devices
            load_threshold_pct: Load % to trigger balancing
            
        Returns:
            {
                'should_balance': bool,
                'source_device': int,
                'target_device': int,
                'model_ids': List[str],
                'estimated_gain_pct': float
            }
        """
        ...
    
    def get_scheduler_stats(self) -> Dict[str, Any]:
        """
        Get scheduler statistics for diagnostics.
        
        Returns:
            Dictionary with placement/eviction/prefetch stats
        """
        ...
```

### 4.3 Standalone Functions

```python
def compute_scheduling_priority(
    component_type: ComponentType,
    model_size_gb: float,
    device_loads: Dict[int, float],
) -> int:
    """
    Standalone priority computation (used by placement hooks).
    
    See GPUScheduler.compute_scheduling_priority for details.
    """
    ...

def balance_gpu_load(
    target_device: int,
    all_devices: List[int],
    load_threshold_pct: float = 80.0,
) -> Dict[str, Any]:
    """
    Standalone load balancing evaluation.
    
    See GPUScheduler.balance_gpu_load for details.
    """
    ...

def select_device_by_priority(
    gpu_priority: List[int],
    gpu_budgets: List[float],
    model_size_gb: float,
    reserved_vram_bytes: int = 0,
    used_vram: Optional[Dict[int, float]] = None,
) -> Optional[int]:
    """
    Select device following priority order with budget constraints.
    
    Implements Strategy A (data parallel) or Strategy B (model parallel).
    
    Args:
        gpu_priority: Ordered GPU indices
        gpu_budgets: Virtual VRAM budget per GPU (GB)
        model_size_gb: Required VRAM
        reserved_vram_bytes: Safety margin
        used_vram: Optional current usage per GPU
        
    Returns:
        Selected device index or None
    """
    ...

def determine_placement_strategy(
    device_count: int,
    model_needs: Dict[str, float],
    gpu_budgets: List[float],
    gpu_priority: List[int],
    topology_type: Optional[str] = None,
) -> Dict[str, int]:
    """
    Determine optimal component placement strategy.
    
    Args:
        device_count: Number of GPUs
        model_needs: {component_type: size_gb}
        gpu_budgets: Virtual budget per GPU
        gpu_priority: Priority order
        topology_type: From umc_topology.TopologyType
        
    Returns:
        {component: device_idx} mapping
        
    Strategy Selection:
        - 1 GPU: All on GPU 0
        - 2 GPUs, NVLink: Model parallel (UNET on GPU0, VAE+TE on GPU1)
        - 2 GPUs, PCIe same root: Model parallel if UNET > 10GB
        - 2 GPUs, different root: Data parallel or single GPU
        - 3+ GPUs: Hybrid based on component sizes
    """
    ...

def validate_multi_gpu_configuration(
    gpu_priority: List[int],
    vram_per_gpu: List[float],
    physical_vram: Optional[Dict[int, float]] = None,
) -> Dict[str, Any]:
    """
    Validate multi-GPU setup is feasible.
    
    Args:
        gpu_priority: Device priority list
        vram_per_gpu: Virtual budget per GPU
        physical_vram: Optional physical VRAM per GPU (for discrepancy check)
        
    Returns:
        {
            'is_valid': bool,
            'errors': List[str],
            'warnings': List[str],
            'recommendations': List[str]
        }
    """
    ...
```

---

## 5. Data Flow

```
GPUScheduler Initialization
         │
         ├──► gpu_priority, gpu_budgets → internal state
         ├──► topology_module → transfer estimates
         ├──► diagnostics_module → physical VRAM
         └──► memory_manager_module → virtual budgets
                  │
                  ▼
        Placement Decision
                  │
                  ├──► calculate_placement_scores()
                  │       │
                  │       ├──► For each device: free space, pressure, transfer cost
                  │       ├──► Apply scoring weights
                  │       └──► Sort by score
                  │
                  ├──► select_best_device() → device_idx
                  │
                  └──► record_model_load() → update load cache
                           │
                           ▼
                    Eviction Decision
                           │
                           ├──► should_trigger_eviction()
                           ├──► prioritize_eviction_candidates()
                           │       │
                           │       ├──► Heat scores from access tracking
                           │       ├──► Component type priorities
                           │       └──► Size efficiency
                           │
                           └──► Returns ordered candidates
                                    │
                                    ▼
                             Prefetch Scheduling
                                    │
                                    ├──► create_prefetch_plan()
                                    │       │
                                    │       ├──► estimate_allocation_time_ms()
                                    │       ├──► deadline - transfer_time = start_time
                                    │       └──► Priority based on execution graph
                                    │
                                    └──► Returns PrefetchPlan
```

---

## 6. Scoring Algorithms

### 6.1 Placement Scoring

```python
def _calculate_placement_score(
    self,
    device_idx: int,
    component_type: ComponentType,
    model_size_gb: float,
    current_device: Optional[int],
) -> PlacementScore:
    
    # Get current load
    load = self.get_device_load(device_idx)
    free_after = load.virtual_budget_gb - load.virtual_used_gb - model_size_gb
    
    # Factor 1: Budget fit (0.4 weight)
    if free_after < 0:
        budget_score = -1000  # Impossible
    else:
        budget_score = min(free_after / model_size_gb, 2.0) * 100  # 0-200
    
    # Factor 2: Pressure after (0.2 weight)
    pressure_after = self._predict_pressure(load, model_size_gb)
    pressure_scores = {"normal": 100, "warning": 50, "critical": 10, "exhausted": -100}
    pressure_score = pressure_scores.get(pressure_after, 0)
    
    # Factor 3: Transfer cost (0.2 weight)
    transfer_cost = 0.0
    if current_device is not None and current_device != device_idx:
        transfer_cost = self._estimate_transfer_time(current_device, device_idx, model_size_gb)
    transfer_score = max(100 - transfer_cost / 10, 0)  # Lower cost = higher score
    
    # Factor 4: Topology bonus (0.1 weight)
    topo_bonus = 0.0
    if current_device is not None:
        path = self.topology.get_optimal_transfer_path(current_device, device_idx)
        if path.path_type == "p2p_direct":
            topo_bonus = 20
        elif path.path_type == "p2p_via_host":
            topo_bonus = 10
    
    # Factor 5: Priority order (0.1 weight)
    priority_idx = self.gpu_priority.index(device_idx) if device_idx in self.gpu_priority else 999
    priority_score = max(100 - priority_idx * 20, 0)
    
    # Weighted total
    total_score = (
        budget_score * 0.4 +
        pressure_score * 0.2 +
        transfer_score * 0.2 +
        topo_bonus * 0.1 +
        priority_score * 0.1
    )
    
    return PlacementScore(
        device_idx=device_idx,
        component_type=component_type,
        model_size_gb=model_size_gb,
        score=total_score,
        free_after_gb=free_after,
        pressure_after=pressure_after,
        transfer_cost_ms=transfer_cost,
        topology_bonus=topo_bonus,
        reasoning=[
            f"budget_fit={budget_score:.0f}",
            f"pressure={pressure_after}",
            f"transfer_ms={transfer_cost:.0f}",
            f"topo_bonus={topo_bonus:.0f}",
            f"priority={priority_score:.0f}",
        ]
    )
```

### 6.2 Heat Score Calculation

```python
def _calculate_heat_score(
    self,
    model_id: str,
    component_type: ComponentType,
    last_access_ns: int,
    access_count: int,
    current_time_ns: int,
) -> float:
    """
    Calculate heat score (0=cold, 1=hot).
    
    Factors:
    - Recency: Exponential decay from last access
    - Frequency: Log scale of access count
    - Component type: UNET stays hotter longer
    """
    time_since_access_ms = (current_time_ns - last_access_ns) / 1_000_000
    
    # Recency decay (half-life: 30 seconds for UNET, 10s for others)
    half_life_ms = 30_000 if component_type == ComponentType.UNET else 10_000
    recency = 0.5 ** (time_since_access_ms / half_life_ms)
    
    # Frequency (log scale, caps at 100 accesses)
    frequency = min(math.log10(access_count + 1) / 2.0, 1.0)
    
    # Component type base heat
    base_heat = {
        ComponentType.UNET: 0.8,
        ComponentType.VAE: 0.5,
        ComponentType.TEXT_ENCODER: 0.4,
        ComponentType.CLIP: 0.4,
        ComponentType.T5: 0.3,
        ComponentType.CONTROLNET: 0.6,
        ComponentType.INTERMEDIATE: 0.1,
        ComponentType.UNKNOWN: 0.2,
    }.get(component_type, 0.2)
    
    # Weighted combination
    heat = base_heat * 0.4 + recency * 0.4 + frequency * 0.2
    return min(max(heat, 0.0), 1.0)
```

### 6.3 Eviction Prioritization

```python
def _prioritize_eviction_candidates(
    self,
    device_idx: int,
    required_gb: float,
    candidates: List[EvictionCandidate],
) -> List[EvictionCandidate]:
    """Sort candidates by eviction priority."""
    
    def eviction_key(c: EvictionCandidate) -> Tuple[float, float, int, int]:
        # Primary: heat score (coldest first)
        # Secondary: size (smallest first - easier to re-prefetch)
        # Tertiary: component priority (INTERMEDIATE=0, UNET=5)
        # Quaternary: last access (oldest first)
        comp_priority = {
            ComponentType.INTERMEDIATE: 0,
            ComponentType.T5: 1,
            ComponentType.CLIP: 1,
            ComponentType.TEXT_ENCODER: 1,
            ComponentType.CONTROLNET: 2,
            ComponentType.VAE: 3,
            ComponentType.UNET: 4,
            ComponentType.UNKNOWN: 2,
        }
        return (
            c.heat_score,  # Ascending (cold first)
            c.size_gb,     # Ascending (small first)
            comp_priority.get(c.component_type, 2),
            c.last_access_ns,
        )
    
    sorted_candidates = sorted(candidates, key=eviction_key)
    
    # Take minimum set to meet required_gb
    result = []
    cumulative = 0.0
    for c in sorted_candidates:
        result.append(c)
        cumulative += c.size_gb
        if cumulative >= required_gb:
            break
    
    return result
```

---

## 7. Configuration Parameters

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `UMC_V4_EVICTION_THRESHOLD_GB` | `0.5` | Proactive eviction threshold (GB) |
| `UMC_V4_HEAT_HALFLIFE_UNET_SEC` | `30` | Heat decay half-life for UNET (seconds) |
| `UMC_V4_HEAT_HALFLIFE_OTHER_SEC` | `10` | Heat decay half-life for other components |
| `UMC_V4_PREFETCH_LEAD_TIME_SEC` | `5.0` | Seconds before deadline to start prefetch |
| `UMC_V4_LOAD_BALANCE_THRESHOLD_PCT` | `80.0` | Load % to trigger balancing |
| `UMC_V4_SCHEDULER_LOG` | `1` | Log scheduler decisions |

---

## 8. Testing Requirements

| Test Case | Expected Behavior |
|-----------|-------------------|
| Single GPU | select_best_device returns GPU 0 if fits |
| Dual GPU, UNET fits GPU0 | UNET placed on GPU0 (priority) |
| Dual GPU, UNET > GPU0 budget | UNET placed on GPU1 if fits |
| Eviction: cold INTERMEDIATE first | INTERMEDIATE evicted before VAE/UNET |
| Prefetch plan: deadline respected | start_time = deadline - transfer_estimate |
| Load balancing trigger | Triggers when GPU > 80% and peer < 50% |
| AIMDO coexistence | Defer relocation, allow initial placement |
| Physical VRAM validation | Rejects placement if virtual > physical |

---

## 9. Integration with Downstream Modules

```python
# umc_placement.py usage
from umc_scheduler_metrics import GPUScheduler, ComponentType, select_device_by_priority

# In _init_multi_gpu():
_scheduler = GPUScheduler(
    gpu_priority=_GPU_PRIORITY,
    gpu_budgets=_VRAM_PER_GPU,
    topology_module=umc_topology,
    diagnostics_module=umc_gpu_diagnostics,
    memory_manager_module=umc_memory_manager,
)

# In _pick_gpu_for_model():
def _pick_gpu_for_model(model_type: str = "unet") -> Optional[int]:
    if not _MULTI_GPU or len(_GPU_PRIORITY) <= 1:
        return None
    
    # Map model_type to ComponentType
    comp_type = {
        "unet": ComponentType.UNET,
        "vae": ComponentType.VAE,
        "text_encoder": ComponentType.TEXT_ENCODER,
        "clip": ComponentType.CLIP,
        "t5": ComponentType.T5,
    }.get(model_type, ComponentType.UNKNOWN)
    
    # Estimate model size (from metadata or heuristic)
    model_size_gb = _estimate_model_size(model_type)
    
    # Get scheduler recommendation
    device_idx = _scheduler.select_best_device(comp_type, model_size_gb)
    
    if device_idx is not None:
        _scheduler.record_model_load(f"{model_type}_{id}", device_idx, model_size_gb, comp_type)
    
    return device_idx

# In _try_move_cold_to_next_gpu():
def _try_move_cold_to_next_gpu(device_idx: int) -> bool:
    if not _MULTI_GPU:
        return False
    
    # Check if eviction needed
    load = _scheduler.get_device_load(device_idx)
    if _scheduler.should_trigger_eviction(device_idx, load.virtual_budget_gb - load.virtual_used_gb, 0):
        candidates = _scheduler.prioritize_eviction_candidates(
            device_idx,
            required_gb=1.0,  # Free at least 1GB
            heat_profiles=_heat_profiles,
            model_sizes=_model_sizes,
            model_types=_model_types,
            model_last_access=_model_last_access,
        )
        for candidate in candidates:
            _evict_model(candidate.model_id)
            return True
    return False
```

---

## 10. Relationship to Other Phases

| Phase | Relationship |
|-------|--------------|
| Phase 1 (Diagnostics) | Consumes physical VRAM, pressure levels |
| Phase 2 (Runtime) | Uses CUDA streams for async prefetch timing |
| Phase 3 (Topology) | Consumes transfer path estimates, P2P status |
| Phase 5 (Transfer) | Provides prefetch plans, transfer cost estimates |
| Phase 6 (Memory Pressure) | Consumes pressure levels for eviction triggers |
| Phase 7 (Placement) | Core decision engine for placement validation |
| Phase 8 (Engineering API) | Exposes scheduler stats via public API |

---

## 11. Extension Points

Future enhancements (no core changes needed):
- **Graph-aware scheduling**: Parse ComfyUI execution graph for precise prefetch deadlines
- **Dynamic priority adjustment**: Adjust component priorities based on pipeline type
- **Multi-model batch scheduling**: Optimize placement for concurrent workflow runs
- **Power-aware scheduling**: Consider GPU power limits for sustained workloads
- **ML-based heat prediction**: Replace heuristic heat with learned access patterns

---

*End of Phase 4 Specification*