# Phase 5: Transfer Manager — Technical Specification

**Version:** 1.0
**Date:** 2026-11-25
**Status:** Specification Only — No Implementation
**Module:** `src/umc_transfer_manager.py`
**Dependencies:** `umc_topology.py` (path selection), `umc_cuda_runtime.py` (streams/events), `umc_scheduler_metrics.py` (prefetch plans), `umc_gpu_diagnostics.py` (physical validation)

---

## 1. Purpose

Execute all memory transfers between GPUs, system RAM, and pagefile. Supports multiple transfer paths with automatic selection based on topology, size, and performance characteristics. Provides async execution with completion callbacks and progress tracking.

## 2. Scope

| In Scope | Out of Scope |
|----------|--------------|
| GPU↔GPU (P2P, NVLink, host-staged) | Scheduler decisions (scheduler_metrics) |
| GPU↔RAM (pinned/pageable async) | Memory allocation (memory_manager) |
| RAM↔Pagefile (memory-mapped I/O) | Topology discovery (topology) |
| Transfer queuing & prioritization | Prefetch scheduling (scheduler_metrics) |
| Progress tracking & callbacks | AIMDO integration |

---

## 3. Architecture Constraints

### 3.1 Non-Negotiable Rules
- **P2P enablement required**: Must verify `umc_topology.get_p2p_status()` before `cudaMemcpyPeer`
- **Source GPU stream**: P2P transfers MUST use source device stream for throughput
- **Pinned memory for async**: Host-staged async transfers require pinned host buffers
- **Context-dependent**: `cudaSetDevice(src)` before any peer operation
- **No partial transfers**: Full tensor or model transfer only (no streaming/chunking at this layer)
- **Prefetch MUST complete**: Synchronous wait before model execution (ComfyUI event loop doesn't cycle)

### 3.2 Integration Points
- Called by `umc_scheduler_metrics.GPUScheduler.create_prefetch_plan()` for prefetch execution
- Called by `umc_placement.py:_move_model_to_device()` for relocation
- Used by `umc_memory_manager.py` for spillover to RAM/pagefile
- Reports to `umc_gpu_diagnostics.get_full_diagnostics()` for transfer stats

---

## 4. Public API Specification

### 4.1 Core Types

```python
# src/umc_transfer_manager.py

from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, field
from enum import Enum
import threading
import time

class TransferType(Enum):
    """Transfer path classification."""
    P2P_DIRECT = "p2p_direct"           # cudaMemcpyPeerAsync (NVLink or PCIe P2P)
    P2P_VIA_HOST = "p2p_via_host"       # cudaMemcpyPeerAsync with host staging
    HOST_STAGED_PINNED = "host_staged_pinned"  # cudaMemcpyAsync with pinned memory
    HOST_STAGED_PAGEABLE = "host_staged_pageable"  # cudaMemcpy with pageable memory
    PAGEFILE_MAP = "pagefile_map"       # Memory-mapped pagefile I/O
    UNIFIED_MEMORY = "unified_memory"   # cudaMemPrefetchAsync (managed memory)

class TransferStatus(Enum):
    """Transfer execution status."""
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

class TransferPriority(Enum):
    """Transfer priority for queue ordering."""
    LOW = 0       # Background prefetch, speculative
    NORMAL = 50   # Standard model loads
    HIGH = 100    # Explicit user request, critical path
    CRITICAL = 200 # Eviction-driven, blocking execution

@dataclass(slots=True)
class TransferRequest:
    """Single transfer request."""
    request_id: str
    src_device: int           # Source device (-1 for host, -2 for pagefile)
    dst_device: int           # Destination device (-1 for host, -2 for pagefile)
    src_ptr: int              # Source pointer (CUDA or host)
    dst_ptr: int              # Destination pointer (CUDA or host)
    size_bytes: int           # Transfer size in bytes
    transfer_type: TransferType
    priority: TransferPriority = TransferPriority.NORMAL
    stream: Optional[int] = None       # CUDA stream handle (optional)
    callback: Optional[Callable[['TransferResult'], None]] = None
    user_data: Any = None              # Arbitrary user data
    deadline_ns: Optional[int] = None  # Absolute deadline (for scheduling)

@dataclass(slots=True)
class TransferResult:
    """Transfer completion result."""
    request_id: str
    status: TransferStatus
    bytes_transferred: int
    elapsed_ms: float
    bandwidth_gbps: float
    error_message: Optional[str] = None
    transfer_type_used: Optional[TransferType] = None

@dataclass(slots=True)
class TransferProgress:
    """Progress update for long transfers."""
    request_id: str
    bytes_transferred: int
    total_bytes: int
    percent_complete: float
    current_bandwidth_gbps: float
    estimated_remaining_ms: float

@dataclass(slots=True)
class BandwidthBenchmark:
    """Bandwidth measurement result."""
    src_device: int
    dst_device: int
    transfer_type: TransferType
    size_bytes: int
    bandwidth_gbps: float
    latency_ns: int
    timestamp_ns: int

@dataclass(slots=True)
class TransferStats:
    """Aggregate transfer statistics."""
    total_transfers: int
    total_bytes: int
    total_time_ms: float
    avg_bandwidth_gbps: float
    by_type: Dict[TransferType, Dict[str, float]]  # count, bytes, avg_bw
    by_priority: Dict[TransferPriority, int]
    errors: int
    last_transfer_ns: int
```

### 4.2 TransferManager Class

```python
class TransferManager:
    """
    Multi-path memory transfer execution engine.
    
    Thread-safe for concurrent transfers. Maintains internal queues per priority.
    Automatically selects optimal transfer path based on topology and size.
    """
    
    def __init__(
        self,
        topology_module = None,    # umc_topology module
        cuda_runtime_module = None, # umc_cuda_runtime module
        diagnostics_module = None,  # umc_gpu_diagnostics module
    ):
        """
        Initialize transfer manager.
        
        Args:
            topology_module: For get_optimal_transfer_path(), P2P status
            cuda_runtime_module: For stream/event management, CUDA API calls
            diagnostics_module: For physical VRAM validation before transfer
        """
        ...
    
    def submit_transfer(self, request: TransferRequest) -> str:
        """
        Submit transfer for execution.
        
        Args:
            request: TransferRequest with all parameters
            
        Returns:
            request_id for tracking
            
        Side Effects:
            - Validates pointers and devices
            - Auto-selects transfer_type if not specified
            - Queues by priority
            - Starts worker if not running
        """
        ...
    
    def submit_transfer_async(
        self,
        src_device: int,
        dst_device: int,
        src_ptr: int,
        dst_ptr: int,
        size_bytes: int,
        priority: TransferPriority = TransferPriority.NORMAL,
        callback: Optional[Callable[[TransferResult], None]] = None,
        user_data: Any = None,
    ) -> str:
        """
        Convenience method for async transfer submission.
        
        Args:
            src_device: Source device index (-1=host, -2=pagefile)
            dst_device: Destination device index (-1=host, -2=pagefile)
            src_ptr: Source memory pointer
            dst_ptr: Destination memory pointer
            size_bytes: Transfer size
            priority: Queue priority
            callback: Completion callback
            user_data: Passed to callback
            
        Returns:
            request_id
        """
        ...
    
    def wait_for_transfer(self, request_id: str, timeout_ms: float = -1) -> TransferResult:
        """
        Block until transfer completes.
        
        Args:
            request_id: ID from submit_transfer()
            timeout_ms: Timeout in ms (-1 = infinite)
            
        Returns:
            TransferResult
            
        Raises:
            TimeoutError: If timeout exceeded
            ValueError: If request_id not found
        """
        ...
    
    def wait_for_all(self, request_ids: List[str], timeout_ms: float = -1) -> List[TransferResult]:
        """Wait for multiple transfers to complete."""
        ...
    
    def cancel_transfer(self, request_id: str) -> bool:
        """
        Cancel pending or running transfer.
        
        Args:
            request_id: Transfer to cancel
            
        Returns:
            True if cancelled, False if already completed
        """
        ...
    
    def get_transfer_status(self, request_id: str) -> Optional[TransferStatus]:
        """Get current status of a transfer."""
        ...
    
    def get_transfer_progress(self, request_id: str) -> Optional[TransferProgress]:
        """Get progress for long-running transfer (if supported)."""
        ...
    
    def get_stats(self) -> TransferStats:
        """Get aggregate transfer statistics."""
        ...
    
    def benchmark_transfer(
        self,
        src_device: int,
        dst_device: int,
        sizes_bytes: List[int] = None,
        iterations: int = 3,
    ) -> List[BandwidthBenchmark]:
        """
        Benchmark transfer paths between devices.
        
        Args:
            src_device: Source GPU
            dst_device: Destination GPU
            sizes_bytes: Test sizes (default: 1MB, 10MB, 100MB, 1GB)
            iterations: Runs per size
            
        Returns:
            List of BandwidthBenchmark results
        """
        ...
    
    def warmup_transfer_paths(self) -> None:
        """
        Warm up all transfer paths (allocate pinned buffers, enable P2P).
        
        Call during initialization to reduce first-transfer latency.
        """
        ...
    
    def set_max_concurrent_transfers(self, max_concurrent: int) -> None:
        """Limit concurrent transfers (default: 2 per GPU pair)."""
        ...
    
    def shutdown(self, wait: bool = True) -> None:
        """
        Shutdown transfer manager.
        
        Args:
            wait: If True, wait for pending transfers
        """
        ...
```

### 4.3 Standalone Transfer Functions

```python
def execute_p2p_transfer(
    src_idx: int,
    dst_idx: int,
    src_ptr: int,
    dst_ptr: int,
    size_bytes: int,
    stream: Optional[int] = None,
) -> TransferResult:
    """
    Execute direct P2P transfer (cudaMemcpyPeerAsync).
    
    CRITICAL: Uses SOURCE device stream for maximum throughput.
    
    Args:
        src_idx: Source GPU index
        dst_idx: Destination GPU index
        src_ptr: Source device pointer
        dst_ptr: Destination device pointer
        size_bytes: Transfer size
        stream: CUDA stream (created on src_idx if None)
        
    Returns:
        TransferResult with timing
        
    Raises:
        RuntimeError: If P2P not enabled or devices incompatible
    """
    ...

def execute_host_staged_transfer(
    src_idx: int,
    dst_idx: int,
    src_ptr: int,
    dst_ptr: int,
    size_bytes: int,
    use_pinned: bool = True,
    stream: Optional[int] = None,
) -> TransferResult:
    """
    Execute host-staged transfer (GPU → pinned host → GPU).
    
    Used when P2P unavailable (different root complex).
    
    Args:
        src_idx: Source GPU
        dst_idx: Destination GPU
        src_ptr: Source device pointer
        dst_ptr: Destination device pointer
        size_bytes: Transfer size
        use_pinned: Use pinned host memory (async) vs pageable (sync)
        stream: CUDA stream for async operations
        
    Returns:
        TransferResult
    """
    ...

def execute_gpu_to_host(
    device_idx: int,
    device_ptr: int,
    host_ptr: int,
    size_bytes: int,
    pinned: bool = True,
    stream: Optional[int] = None,
) -> TransferResult:
    """Transfer GPU → Host (RAM)."""
    ...

def execute_host_to_gpu(
    device_idx: int,
    host_ptr: int,
    device_ptr: int,
    size_bytes: int,
    pinned: bool = True,
    stream: Optional[int] = None,
) -> TransferResult:
    """Transfer Host (RAM) → GPU."""
    ...

def allocate_pinned_buffer(size_bytes: int) -> int:
    """
    Allocate pinned (page-locked) host memory.
    
    Args:
        size_bytes: Buffer size
        
    Returns:
        Host pointer (int)
        
    Note:
        Must be freed with free_pinned_buffer()
    """
    ...

def free_pinned_buffer(host_ptr: int) -> None:
    """Free pinned host buffer."""
    ...

def get_pinned_buffer_pool(size_bytes: int) -> int:
    """Get buffer from pinned pool (reuses allocations)."""
    ...

def return_pinned_buffer_to_pool(host_ptr: int) -> None:
    """Return buffer to pool."""
    ...

def execute_pagefile_transfer(
    src_ptr: int,
    dst_path: str,
    size_bytes: int,
    offset: int = 0,
) -> TransferResult:
    """
    Transfer to/from pagefile using memory-mapped I/O.
    
    Args:
        src_ptr: Source (GPU or host) pointer
        dst_path: Pagefile path
        size_bytes: Transfer size
        offset: File offset
        
    Returns:
        TransferResult
    """
    ...

def execute_unified_memory_prefetch(
    ptr: int,
    size_bytes: int,
    device_idx: int,
    stream: Optional[int] = None,
) -> TransferResult:
    """
    Prefetch unified memory to target device.
    
    Uses cudaMemPrefetchAsync for managed memory.
    
    Args:
        ptr: Managed memory pointer
        size_bytes: Size to prefetch
        device_idx: Target GPU
        stream: CUDA stream
        
    Returns:
        TransferResult
    """
    ...

def select_transfer_method(
    src_device: int,
    dst_device: int,
    size_bytes: int,
    topology_module = None,
) -> TransferType:
    """
    Auto-select optimal transfer method.
    
    Selection Logic:
        1. Same GPU: No transfer needed (return NONE)
        2. NVLink available: P2P_DIRECT
        3. P2P enabled same root: P2P_DIRECT
        4. P2P supported but not enabled: Try enable, then P2P_DIRECT
        5. Different root / no P2P: HOST_STAGED_PINNED if >10MB else HOST_STAGED_PAGEABLE
        6. To/from host: HOST_STAGED_PINNED for async
        7. To/from pagefile: PAGEFILE_MAP
        8. Unified memory ptr: UNIFIED_MEMORY
    """
    ...

def estimate_transfer_time(
    src_device: int,
    dst_device: int,
    size_bytes: int,
    topology_module = None,
) -> float:
    """
    Estimate transfer time in milliseconds.
    
    Uses topology bandwidth estimates + latency.
    
    Returns:
        Estimated time in ms
    """
    ...
```

---

## 5. Data Flow

```
TransferManager.submit_transfer()
         │
         ├──► Validate request (pointers, devices, size)
         │
         ├──► Auto-select transfer type
         │       └──► select_transfer_method() → topology.get_optimal_transfer_path()
         │
         ├──► Priority queue insertion
         │       └──► Separate queues per priority
         │
         ├──► Worker thread picks request
         │       │
         │       ├──► P2P_DIRECT: execute_p2p_transfer()
         │       │       ├──► cudaSetDevice(src)
         │       │       ├──► cudaMemcpyPeerAsync(dst, dst_idx, src, src_idx, size, stream)
         │       │       └──► cudaStreamSynchronize(stream)
         │       │
         │       ├──► HOST_STAGED: execute_host_staged_transfer()
         │       │       ├──► allocate_pinned_buffer() / get_pinned_buffer_pool()
         │       │       ├──► cudaMemcpyAsync(host, device, stream)
         │       │       ├──► cudaStreamSynchronize(stream)
         │       │       ├──► cudaMemcpyAsync(device, host, stream)
         │       │       └──► return_pinned_buffer_to_pool()
         │       │
         │       ├──► PAGEFILE_MAP: execute_pagefile_transfer()
         │       │       ├──► Memory-map file region
         │       │       ├──► memcpy (host) or cudaMemcpy (GPU→host→file)
         │       │       └──► Unmap
         │       │
         │       └──► UNIFIED_MEMORY: execute_unified_memory_prefetch()
         │               └──► cudaMemPrefetchAsync(ptr, size, device, stream)
         │
         ├──► Record timing, bandwidth
         ├──► Invoke callback if provided
         └──► Update TransferStats
```

---

## 6. Transfer Path Selection Details

### 6.1 Decision Tree

```python
def _select_transfer_type(self, req: TransferRequest) -> TransferType:
    src, dst = req.src_device, req.dst_device
    
    # Same device - no transfer
    if src == dst and src >= 0:
        return TransferType.P2P_DIRECT  # Will be no-op
    
    # To/from host
    if src == -1 or dst == -1:
        return TransferType.HOST_STAGED_PINNED
    
    # To/from pagefile
    if src == -2 or dst == -2:
        return TransferType.PAGEFILE_MAP
    
    # GPU to GPU
    path = self.topology.get_optimal_transfer_path(src, dst)
    
    if path.path_type == "p2p_direct":
        return TransferType.P2P_DIRECT
    elif path.path_type == "p2p_via_host":
        return TransferType.P2P_VIA_HOST
    else:  # host_staged
        # Use pinned for large transfers (>10MB), pageable for small
        if req.size_bytes > 10 * 1024 * 1024:
            return TransferType.HOST_STAGED_PINNED
        return TransferType.HOST_STAGED_PAGEABLE
```

### 6.2 P2P Transfer Implementation

```python
def _execute_p2p_direct(self, req: TransferRequest) -> TransferResult:
    """
    Execute P2P transfer with source-device stream.
    
    CRITICAL: cudaMemcpyPeerAsync MUST use source GPU's stream
    for maximum throughput (NVIDIA best practice).
    """
    import umc_cuda_runtime as cur
    
    src_idx = req.src_device
    dst_idx = req.dst_device
    size = req.size_bytes
    
    # Ensure P2P enabled
    if self.topology.get_p2p_status(src_idx, dst_idx) != P2PStatus.ENABLED:
        if not self.topology.enable_p2p_access(src_idx, dst_idx):
            raise RuntimeError(f"P2P not available {src_idx}->{dst_idx}")
    
    # Get/create stream on SOURCE device
    with cur._with_device_context(src_idx):
        stream = req.stream or cur.cudaStreamCreate()
        
        # Execute peer copy: dst_ptr, dst_device, src_ptr, src_device
        start_ns = time.perf_counter_ns()
        err = cur.cudaMemcpyPeerAsync(
            req.dst_ptr, dst_idx,
            req.src_ptr, src_idx,
            size, stream
        )
        if err != 0:
            raise RuntimeError(f"cudaMemcpyPeerAsync failed: {err}")
        
        # Synchronize on source stream
        err = cur.cudaStreamSynchronize(stream)
        if err != 0:
            raise RuntimeError(f"cudaStreamSynchronize failed: {err}")
        
        elapsed_ns = time.perf_counter_ns() - start_ns
    
    bandwidth_gbps = (size / (1024**3)) / (elapsed_ns / 1e9)
    
    return TransferResult(
        request_id=req.request_id,
        status=TransferStatus.COMPLETED,
        bytes_transferred=size,
        elapsed_ms=elapsed_ns / 1e6,
        bandwidth_gbps=bandwidth_gbps,
        transfer_type_used=TransferType.P2P_DIRECT,
    )
```

### 6.3 Host-Staged Transfer Implementation

```python
def _execute_host_staged(self, req: TransferRequest) -> TransferResult:
    """
    Execute GPU → pinned host → GPU transfer.
    
    Uses pinned memory pool for async copies.
    """
    import umc_cuda_runtime as cur
    
    src_idx = req.src_device
    dst_idx = req.dst_device
    size = req.size_bytes
    
    # Get pinned buffer from pool
    host_ptr = get_pinned_buffer_pool(size)
    
    try:
        # Stage 1: GPU → Host (on source device stream)
        with cur._with_device_context(src_idx):
            stream = req.stream or cur.cudaStreamCreate()
            start_ns = time.perf_counter_ns()
            
            err = cur.cudaMemcpyAsync(
                host_ptr, req.src_ptr, size,
                cur.cudaMemcpyDeviceToHost, stream
            )
            if err != 0:
                raise RuntimeError(f"GPU→Host failed: {err}")
            err = cur.cudaStreamSynchronize(stream)
            if err != 0:
                raise RuntimeError(f"Sync failed: {err}")
        
        # Stage 2: Host → GPU (on destination device stream)
        with cur._with_device_context(dst_idx):
            stream = cur.cudaStreamCreate()
            
            err = cur.cudaMemcpyAsync(
                req.dst_ptr, host_ptr, size,
                cur.cudaMemcpyHostToDevice, stream
            )
            if err != 0:
                raise RuntimeError(f"Host→GPU failed: {err}")
            err = cur.cudaStreamSynchronize(stream)
            if err != 0:
                raise RuntimeError(f"Sync failed: {err}")
            
            elapsed_ns = time.perf_counter_ns() - start_ns
    
    finally:
        return_pinned_buffer_to_pool(host_ptr)
    
    bandwidth_gbps = (size / (1024**3)) / (elapsed_ns / 1e9)
    
    return TransferResult(
        request_id=req.request_id,
        status=TransferStatus.COMPLETED,
        bytes_transferred=size,
        elapsed_ms=elapsed_ns / 1e6,
        bandwidth_gbps=bandwidth_gbps,
        transfer_type_used=TransferType.HOST_STAGED_PINNED,
    )
```

---

## 7. Configuration Parameters

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `UMC_V4_TRANSFER_WORKERS` | `2` | Worker threads per GPU pair |
| `UMC_V4_PINNED_POOL_SIZE_MB` | `512` | Pinned memory pool size |
| `UMC_V4_PINNED_BUFFER_MAX_MB` | `256` | Max single pinned buffer |
| `UMC_V4_TRANSFER_TIMEOUT_SEC` | `30` | Transfer timeout |
| `UMC_V4_BENCHMARK_ON_START` | `0` | Run benchmarks at init |
| `UMC_V4_P2P_ENABLE` | `1` | Enable P2P transfers |
| `UMC_V4_HOST_STAGED_THRESHOLD_MB` | `10` | Use pinned > this size |

---

## 8. Testing Requirements

| Test Case | Expected Behavior |
|-----------|-------------------|
| P2P transfer same root | Uses cudaMemcpyPeerAsync, source stream |
| P2P transfer different root | Falls back to host-staged |
| NVLink transfer | Higher bandwidth than PCIe P2P |
| Host-staged small (<10MB) | Uses pageable memory (sync) |
| Host-staged large (>10MB) | Uses pinned memory (async) |
| Pagefile transfer | Memory-mapped I/O, no CUDA |
| Unified memory prefetch | Uses cudaMemPrefetchAsync |
| Concurrent transfers | Respects max_concurrent limit |
| Transfer cancellation | Stops in-flight transfer cleanly |
| Progress callback | Called periodically for large transfers |
| Bandwidth benchmark | Returns realistic measurements |

---

## 9. Integration with Downstream Modules

```python
# umc_scheduler_metrics.py usage
from umc_transfer_manager import TransferManager, TransferPriority

class GPUScheduler:
    def create_prefetch_plan(self, model_id: str, model_size_gb: float, 
                             target_device: int, deadline_ns: int) -> PrefetchPlan:
        # Estimate transfer time
        transfer_ms = self.transfer_manager.estimate_transfer_time(
            current_device, target_device, int(model_size_gb * 1024**3)
        )
        
        start_ns = deadline_ns - int(transfer_ms * 1_000_000)
        
        return PrefetchPlan(
            model_id=model_id,
            target_device=target_device,
            size_gb=model_size_gb,
            priority=TransferPriority.HIGH.value,
            estimated_transfer_ms=transfer_ms,
            recommended_start_ns=start_ns,
            deadline_ns=deadline_ns,
            dependencies=[],
        )

# umc_placement.py usage
from umc_transfer_manager import TransferManager, TransferRequest, TransferPriority

def _move_model_to_device(model_id: str, src_device: int, dst_device: int) -> bool:
    # Get model tensors
    tensors = _get_model_tensors(model_id)
    
    for tensor in tensors:
        req = TransferRequest(
            request_id=f"{model_id}_{tensor.name}",
            src_device=src_device,
            dst_device=dst_device,
            src_ptr=tensor.data_ptr(),
            dst_ptr=_allocate_on_device(dst_device, tensor.size()),
            size_bytes=tensor.numel() * tensor.element_size(),
            priority=TransferPriority.HIGH,
        )
        _transfer_manager.submit_transfer(req)
    
    # Wait for all
    _transfer_manager.wait_for_all([r.request_id for r in requests])
    return True
```

---

## 10. Relationship to Other Phases

| Phase | Relationship |
|-------|--------------|
| Phase 1 (Diagnostics) | Validates physical VRAM before transfer |
| Phase 2 (Runtime) | Uses CUDA streams, events, memcpy APIs |
| Phase 3 (Topology) | Consumes optimal path, P2P status, bandwidth |
| Phase 4 (Scheduler) | Executes prefetch plans, provides time estimates |
| Phase 6 (Memory Pressure) | Called for spillover to RAM/pagefile |
| Phase 7 (Placement) | Executes relocation transfers |
| Phase 8 (Engineering API) | Exposes transfer stats via public API |

---

## 11. Extension Points

Future enhancements:
- **Chunked streaming**: Large model streaming via chunked transfers
- **Compression**: On-the-fly compression for host-staged transfers
- **Multi-path**: Simultaneous P2P + host-staged for redundancy
- **GPUDirect RDMA**: NIC-to-GPU direct for distributed inference
- **CUDA Graph capture**: Record transfer sequences for replay

---

*End of Phase 5 Specification*