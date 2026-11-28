# Phase 3: GPU Topology — Technical Specification

**Version:** 1.0  
**Date:** 2026-11-25  
**Status:** Specification Only — No Implementation  
**Module:** `src/umc_topology.py`  
**Dependencies:** `umc_cuda_runtime.py` (P2P capability), `umc_nvml_bridge.py` (PCIe info)

---

## 1. Purpose

Discover and characterize GPU-to-GPU interconnect topology including PCIe hierarchy, NVLink presence, P2P capability, and NUMA affinity. This enables intelligent placement decisions and optimal transfer path selection.

## 2. Scope

| In Scope | Out of Scope |
|----------|--------------|
| Device-to-device PCIe topology | Physical hardware modification |
| NVLink detection & bandwidth | Driver/firmware updates |
| P2P access enablement/disablement | Transfer execution (transfer_manager) |
| NUMA node mapping | Memory allocation (memory_manager) |
| Root complex identification | Scheduler decisions (scheduler_metrics) |

---

## 3. Architecture Constraints

### 3.1 Non-Negotiable Rules
- **P2P enablement required before cudaMemcpyPeer()**: Both directions must be enabled
- **Same root complex required**: Direct P2P only works within same PCIe root complex
- **Context-dependent**: `cudaSetDevice(src)` before `cudaDeviceCanAccessPeer(src, dst)`
- **No source modification**: Never modify `ComfyUI/` core files
- **Graceful degradation**: If topology query fails, assume no P2P/NVLink

### 3.2 Integration Points
- Called by `_init_multi_gpu()` during UMC startup
- Used by `umc_transfer_manager.py` for transfer path selection
- Used by `umc_gpu_scheduler.py` for placement affinity scoring
- Feeds `umc_gpu_diagnostics.py` for complete diagnostic report

---

## 4. Public API Specification

### 4.1 Core Types

```python
# src/umc_topology.py

from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json

class PciLinkType(Enum):
    """PCIe link type between devices."""
    UNKNOWN = "unknown"
    PCIe = "pcie"
    NVLINK = "nvlink"
    NVSWITCH = "nvswitch"
    INTEGRATED = "integrated"  # Same die (e.g., GH200)

class P2PStatus(Enum):
    """Peer-to-peer access status."""
    UNKNOWN = "unknown"
    SUPPORTED = "supported"
    ENABLED = "enabled"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"

class TopologyType(Enum):
    """Overall topology classification."""
    SINGLE_GPU = "single_gpu"
    PCIe_SAME_ROOT = "pcie_same_root"      # Same root complex, P2P possible
    PCIe_DIFFERENT_ROOT = "pcie_diff_root"  # Different root complexes, no P2P
    NVLINK_CONNECTED = "nvlink_connected"   # Direct NVLink
    NVSWITCH_FABRIC = "nvswitch_fabric"     # NVSwitch fabric

@dataclass(slots=True)
class PciTopologyInfo:
    """PCIe topology information for a device."""
    device_idx: int
    pci_bus_id: int
    pci_device_id: int
    pci_domain_id: int
    numa_node: int
    pcie_gen: int          # 1, 2, 3, 4, 5
    pcie_width: int        # 1, 2, 4, 8, 16, 32
    max_link_speed_mbps: int
    max_link_width: int
    current_link_speed_mbps: int
    current_link_width: int

@dataclass(slots=True)
class DeviceLink:
    """Link between two devices."""
    src_idx: int
    dst_idx: int
    link_type: PciLinkType
    bandwidth_gbps: float      # Theoretical max bandwidth
    latency_ns: int            # Estimated latency
    p2p_status: P2PStatus
    numa_distance: int         # NUMA distance (0=same node, 10=local, 20=remote)

@dataclass(slots=True)
class TopologyReport:
    """Complete topology analysis."""
    device_count: int
    topology_type: TopologyType
    devices: Dict[int, PciTopologyInfo]
    links: List[DeviceLink]
    p2p_matrix: Dict[Tuple[int, int], P2PStatus]  # (src, dst) -> status
    numa_nodes: Dict[int, List[int]]  # numa_node -> [device_idx]
    root_complexes: Dict[int, List[int]]  # root_complex_id -> [device_idx]
    nvlink_bridges: List[Dict[str, Any]]  # NVLink bridge info if present
    recommendations: List[str]

@dataclass(slots=True)
class TransferPath:
    """Optimal transfer path between two devices."""
    src_idx: int
    dst_idx: int
    path_type: str  # "p2p_direct", "p2p_via_host", "host_staged"
    estimated_bandwidth_gbps: float
    estimated_latency_ns: int
    requires_p2p_enable: bool
    intermediate_devices: List[int] = field(default_factory=list)
```

### 4.2 Discovery Functions

```python
def discover_topology() -> TopologyReport:
    """
    Discover complete GPU topology.
    
    Returns:
        TopologyReport with all devices, links, and analysis
        
    Side Effects:
        - Enables P2P access for all supported pairs
        - Caches results for subsequent calls
    """
    ...

def get_device_pci_info(device_idx: int) -> PciTopologyInfo:
    """
    Get PCIe topology info for a single device.
    
    Args:
        device_idx: CUDA device index
        
    Returns:
        PciTopologyInfo with bus/device/domain, NUMA node, link speeds
    """
    ...

def get_p2p_status(src_idx: int, dst_idx: int) -> P2PStatus:
    """
    Check P2P access status between two devices.
    
    Args:
        src_idx: Source device index
        dst_idx: Destination device index
        
    Returns:
        P2PStatus enum value
        
    Note:
        Calls cudaDeviceCanAccessPeer(src, dst) with context set to src
    """
    ...

def enable_p2p_access(src_idx: int, dst_idx: int) -> bool:
    """
    Enable P2P access in both directions.
    
    Args:
        src_idx: Source device index
        dst_idx: Destination device index
        
    Returns:
        True if successfully enabled in both directions
        
    Note:
        Must call cudaDeviceEnablePeerAccess() on BOTH devices
    """
    ...

def disable_p2p_access(src_idx: int, dst_idx: int) -> bool:
    """Disable P2P access in both directions."""
    ...

def get_numa_node(device_idx: int) -> int:
    """
    Get NUMA node for device.
    
    Args:
        device_idx: CUDA device index
        
    Returns:
        NUMA node ID (0, 1, ...) or -1 if unknown
    """
    ...

def get_root_complex_id(device_idx: int) -> int:
    """
    Get PCIe root complex identifier.
    
    Devices with same root complex ID can do direct P2P.
    
    Args:
        device_idx: CUDA device index
        
    Returns:
        Root complex ID (derived from PCI domain/bus)
    """
    ...

def is_same_root_complex(src_idx: int, dst_idx: int) -> bool:
    """Check if two devices share the same PCIe root complex."""
    ...
```

### 4.3 Path Selection

```python
def get_optimal_transfer_path(src_idx: int, dst_idx: int) -> TransferPath:
    """
    Determine optimal transfer path between devices.
    
    Args:
        src_idx: Source device index
        dst_idx: Destination device index
        
    Returns:
        TransferPath with path type, bandwidth, latency estimates
        
    Path Selection Priority:
        1. NVLink direct (highest bandwidth, lowest latency)
        2. P2P over PCIe same root complex
        3. Host-staged (pinned memory) via system RAM
        4. Pagefile fallback (last resort)
    """
    ...

def get_transfer_bandwidth_estimate(src_idx: int, dst_idx: int) -> float:
    """
    Get estimated transfer bandwidth in GB/s.
    
    Args:
        src_idx: Source device index
        dst_idx: Destination device index
        
    Returns:
        Estimated bandwidth in GB/s
    """
    ...

def get_transfer_latency_estimate(src_idx: int, dst_idx: int) -> int:
    """
    Get estimated transfer latency in nanoseconds.
    
    Args:
        src_idx: Source device index
        dst_idx: Destination device index
        
    Returns:
        Estimated latency in ns
    """
    ...
```

### 4.4 NVLink Detection

```python
def detect_nvlink() -> Dict[str, Any]:
    """
    Detect NVLink connections and topology.
    
    Returns:
        Dictionary with:
        - 'present': bool
        - 'bridges': List of NVLink bridge info
        - 'links': List of device pairs with NVLink
        - 'topology': 'mesh' | 'ring' | 'tree' | 'unknown'
    """
    ...

def get_nvlink_bandwidth(device_idx: int) -> float:
    """
    Get NVLink bandwidth for device in GB/s.
    
    Args:
        device_idx: CUDA device index
        
    Returns:
        Bandwidth in GB/s (0 if no NVLink)
    """
    ...

def get_nvlink_link_status(device_idx: int, link_idx: int) -> Dict[str, Any]:
    """
    Get status of specific NVLink link.
    
    Args:
        device_idx: CUDA device index
        link_idx: NVLink index (0-17 typically)
        
    Returns:
        Dict with 'active', 'speed_gbps', 'width', 'error_count'
    """
    ...
```

### 4.5 Topology Caching

```python
# Module-level cache
_TOPOLOGY_CACHE: Optional[TopologyReport] = None
_CACHE_LOCK = threading.Lock()

def get_cached_topology() -> Optional[TopologyReport]:
    """Get cached topology report (thread-safe)."""
    ...

def invalidate_topology_cache() -> None:
    """Invalidate topology cache (call on GPU hot-plug)."""
    ...

def set_topology_cache(report: TopologyReport) -> None:
    """Set topology cache (for testing)."""
    ...
```

---

## 5. Data Flow

```
discover_topology()
    │
    ├──► For each device:
    │       ├──► get_device_pci_info() ──► NVML / cudaDeviceGetAttribute
    │       ├──► get_numa_node()
    │       └──► get_root_complex_id()
    │
    ├──► For each device pair (i, j):
    │       ├──► get_p2p_status(i, j) ──► cudaDeviceCanAccessPeer
    │       ├──► If supported: enable_p2p_access(i, j)
    │       ├──► Determine link_type (NVLink vs PCIe)
    │       └──► Build DeviceLink
    │
    ├──► Analyze:
    │       ├──► Group by NUMA node
    │       ├──► Group by root complex
    │       ├──► Detect NVLink bridges
    │       └──► Classify TopologyType
    │
    └──► Build TopologyReport
         │
         ├──► Cache for reuse
         ├──► Return to caller
         └──► Log summary (UMC_DEBUG_GPU_PLACEMENT=1)
```

---

## 6. P2P Enablement Protocol

```python
def _enable_p2p_bidirectional(src_idx: int, dst_idx: int) -> bool:
    """
    Enable P2P access in both directions.
    
    CRITICAL: Must enable on BOTH devices:
    - cudaSetDevice(src); cudaDeviceEnablePeerAccess(dst, 0)
    - cudaSetDevice(dst); cudaDeviceEnablePeerAccess(src, 0)
    
    Returns:
        True if both directions enabled successfully
    """
    import umc_cuda_runtime as cur
    
    # Enable src -> dst
    with cur._with_device_context(src_idx):
        err = cudaDeviceEnablePeerAccess(dst_idx, 0)
        if err not in (0, 0x46):  # 0=success, 0x46=already enabled
            logger.warning(f"P2P enable {src_idx}->{dst_idx} failed: {err}")
            return False
    
    # Enable dst -> src
    with cur._with_device_context(dst_idx):
        err = cudaDeviceEnablePeerAccess(src_idx, 0)
        if err not in (0, 0x46):
            logger.warning(f"P2P enable {dst_idx}->{src_idx} failed: {err}")
            # Try to rollback src->dst
            with cur._with_device_context(src_idx):
                cudaDeviceDisablePeerAccess(dst_idx)
            return False
    
    return True
```

---

## 7. Bandwidth & Latency Estimates

### 7.1 PCIe Bandwidth Table
| PCIe Gen | x1 | x2 | x4 | x8 | x16 |
|----------|-----|-----|-----|-----|------|
| Gen 1 | 0.25 | 0.5 | 1.0 | 2.0 | 4.0 |
| Gen 2 | 0.5 | 1.0 | 2.0 | 4.0 | 8.0 |
| Gen 3 | 0.985 | 1.97 | 3.94 | 7.88 | 15.75 |
| Gen 4 | 1.969 | 3.94 | 7.88 | 15.75 | 31.5 |
| Gen 5 | 3.938 | 7.88 | 15.75 | 31.5 | 63.0 |

### 7.2 NVLink Bandwidth Table
| NVLink Gen | Per Link (GB/s) | Max Links | Total (GB/s) |
|------------|-----------------|-----------|--------------|
| NVLink 1.0 (Pascal) | 20 | 4 | 80 |
| NVLink 2.0 (Volta) | 25 | 6 | 150 |
| NVLink 3.0 (Ampere) | 50 | 12 | 600 |
| NVLink 4.0 (Hopper) | 100 | 18 | 1800 |
| NVLink 5.0 (Blackwell) | 200 | 18 | 3600 |

### 7.3 Latency Estimates
| Path Type | Latency (ns) | Notes |
|-----------|--------------|-------|
| NVLink direct | 200-500 | GPU-to-GPU direct |
| PCIe P2P (same root) | 1000-3000 | Depends on gen/width |
| PCIe P2P (diff root) | N/A | Not supported |
| Host-staged (pinned) | 5000-15000 | PCIe → RAM → PCIe |
| Host-staged (pageable) | 15000-50000 | Includes page pinning |

---

## 8. Configuration Parameters

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `UMC_V4_ENABLE_P2P` | `1` | Auto-enable P2P on topology discovery |
| `UMC_V4_P2P_FORCE` | `0` | Force P2P even if unsupported (dangerous) |
| `UMC_V4_NUMA_AWARE` | `1` | Consider NUMA affinity in placement |
| `UMC_V4_TOPOLOGY_LOG` | `1` | Log topology discovery details |

---

## 9. Testing Requirements

| Test Case | Expected Behavior |
|-----------|-------------------|
| Single GPU | TopologyType.SINGLE_GPU, no links |
| Dual GPU same root complex | PCIe_SAME_ROOT, P2P enabled |
| Dual GPU different root | PCIe_DIFFERENT_ROOT, no P2P |
| NVLink connected | NVLINK_CONNECTED, high bandwidth |
| P2P enable/disable cycle | Clean state transitions |
| NUMA node detection | Correct node per device |
| Cache invalidation | Fresh discovery on re-init |

---

## 10. Integration with Downstream Modules

```python
# umc_transfer_manager.py usage
from umc_topology import get_optimal_transfer_path, TransferPath

class TransferManager:
    def select_transfer_method(self, src: int, dst: int, size_bytes: int) -> str:
        path = get_optimal_transfer_path(src, dst)
        
        if path.path_type == "p2p_direct":
            return "cudaMemcpyPeerAsync"
        elif path.path_type == "host_staged":
            if size_bytes > 100 * 1024 * 1024:  # >100MB
                return "pinned_memory_async"
            return "pageable_memory_sync"
        return "pageable_memory_sync"
```

```python
# umc_gpu_scheduler.py usage
from umc_topology import get_transfer_bandwidth_estimate, is_same_root_complex

class GPUScheduler:
    def calculate_placement_score(self, model_size_gb: int, src_idx: int, dst_idx: int) -> float:
        """Score placement considering transfer cost."""
        bandwidth = get_transfer_bandwidth_estimate(src_idx, dst_idx)
        transfer_time_s = (model_size_gb * 1024**3) / (bandwidth * 1024**3)
        
        # Prefer same root complex for related models
        affinity_bonus = 0.1 if is_same_root_complex(src_idx, dst_idx) else 0.0
        
        return 1.0 / (transfer_time_s + 0.001) + affinity_bonus
```

---

## 11. Extension Points

Future enhancements (no core changes needed):
- **Fabric manager integration**: For NVSwitch fabrics
- **GPUDirect RDMA**: NIC-to-GPU direct transfers
- **CXL support**: For CXL-attached memory devices
- **Dynamic topology**: Hot-plug GPU detection

---

## 12. Relationship to Other Phases

| Phase | Relationship |
|-------|--------------|
| Phase 1 (Diagnostics) | Consumes PCIe info from topology |
| Phase 2 (Runtime) | Uses CUDA P2P APIs |
| Phase 4 (Scheduler) | Consumes transfer path estimates |
| Phase 5 (Transfer) | Uses optimal path selection |
| Phase 7 (Placement) | Consumes affinity scoring |

---

*End of Phase 3 Specification*