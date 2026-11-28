# Phase 2: CUDA Runtime — Technical Specification

**Version:** 1.0  
**Date:** 2026-11-25  
**Status:** Specification Only — No Implementation  
**Module:** `src/umc_cuda_runtime.py`  
**Dependencies:** `umc_nvml_bridge.py` (device properties), `umc_gpu_diagnostics.py` (physical VRAM)

---

## 1. Purpose

Provide a stable abstraction layer over the CUDA Runtime API for device discovery, context management, stream operations, and capability queries. This module isolates UMC from raw CUDA API calls and provides consistent error handling.

## 2. Scope

| In Scope | Out of Scope |
|----------|--------------|
| CUDA device enumeration & properties | NVML queries (delegated to nvml_bridge) |
| Context creation/destruction | Memory allocation (delegated to memory_manager) |
| Stream creation/synchronization | Transfer execution (delegated to transfer_manager) |
| Compute capability & feature detection | Scheduler logic |
| Error code translation & logging | AIMDO integration |

---

## 3. Architecture Constraints

### 3.1 Non-Negotiable Rules
- **Context-dependent queries**: `cudaSetDevice()` before ANY `cudaMemGetInfo()` or device query
- **No raw CUDA API exposure**: All calls wrapped with error checking
- **Graceful degradation**: Functions return `Result<T, CudaError>` not exceptions
- **Thread-safe**: Internal locks for context/device state
- **No source modification**: Never modify `ComfyUI/` core files

### 3.2 Integration Points
- Called by `umc_gpu_diagnostics.py` for capability enumeration
- Used by `umc_memory_manager.py` for pool creation
- Used by `umc_transfer_manager.py` for stream operations
- Used by `umc_topology.py` for P2P capability checks

---

## 4. Public API Specification

### 4.1 Core Types

```python
# src/umc_cuda_runtime.py

from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum
import ctypes

class CudaError(Enum):
    """Mapped CUDA runtime error codes."""
    SUCCESS = 0
    INVALID_VALUE = 1
    OUT_OF_MEMORY = 2
    NOT_INITIALIZED = 3
    DEALLOCATED = 4
    INVALID_DEVICE = 100
    INVALID_CONTEXT = 201
    CONTEXT_ALREADY_IN_USE = 202
    PEER_ACCESS_UNSUPPORTED = 212
    PEER_ACCESS_ALREADY_ENABLED = 213
    PEER_ACCESS_NOT_ENABLED = 214
    UNKNOWN = -1

class CudaComputeCapability(Enum):
    """Known compute capabilities for feature gating."""
    PASCAL_60 = (6, 0)      # GTX 10-series
    VOLTA_70 = (7, 0)       # V100, Titan V
    TURING_75 = (7, 5)      # RTX 20-series, GTX 16-series
    AMPERE_80 = (8, 0)      # A100, RTX 30-series
    AMPERE_86 = (8, 6)      # RTX 3060, A10G
    ADA_89 = (8, 9)         # RTX 40-series
    BLACKWELL_90 = (9, 0)   # RTX 50-series (expected)
    HOPPER_90 = (9, 0)      # H100
    BLACKWELL_100 = (10, 0) # RTX 50-series (confirmed)
    UNKNOWN = (0, 0)

class DeviceAttribute(Enum):
    """CUDA device attributes (subset of cudaDeviceAttr)."""
    MAX_THREADS_PER_BLOCK = 1
    MAX_BLOCK_DIM_X = 2
    MAX_BLOCK_DIM_Y = 3
    MAX_BLOCK_DIM_Z = 4
    MAX_GRID_DIM_X = 5
    MAX_GRID_DIM_Y = 6
    MAX_GRID_DIM_Z = 7
    MAX_SHARED_MEMORY_PER_BLOCK = 8
    TOTAL_CONSTANT_MEMORY = 9
    WARP_SIZE = 10
    MAX_PITCH = 11
    MAX_REGISTERS_PER_BLOCK = 12
    CLOCK_RATE = 13
    TEXTURE_ALIGNMENT = 14
    GPU_OVERLAP = 15
    MULTIPROCESSOR_COUNT = 16
    KERNEL_EXEC_TIMEOUT = 17
    INTEGRATED = 18
    CAN_MAP_HOST_MEMORY = 19
    COMPUTE_MODE = 20
    MAXIMUM_TEXTURE1D_WIDTH = 21
    MAXIMUM_TEXTURE2D_WIDTH = 22
    MAXIMUM_TEXTURE3D_WIDTH = 23
    MAXIMUM_TEXTURE2D_LAYERED_WIDTH = 24
    MAXIMUM_TEXTURE2D_LAYERED_HEIGHT = 25
    MAXIMUM_TEXTURE2D_LAYERED_LAYERS = 26
    SURFACE_ALIGNMENT = 27
    CONCURRENT_KERNELS = 28
    ECC_ENABLED = 29
    PCI_BUS_ID = 30
    PCI_DEVICE_ID = 31
    PCI_DOMAIN_ID = 32
    TCC_DRIVER = 33
    MEMORY_POOLS_SUPPORTED = 34
    PAGEABLE_MEMORY_ACCESS = 35
    PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES = 36
    DIRECT_MANAGED_MEM_ACCESS_FROM_HOST = 37
    MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 38
    MAX_REGISTERS_PER_MULTIPROCESSOR = 39
    MANAGED_MEMORY = 40
    MULTI_GPU_BOARD = 41
    MULTI_GPU_BOARD_GROUP_ID = 42
    HOST_NATIVE_ATOMIC_SUPPORTED = 43
    SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO = 44
    PAGEABLE_MEMORY_ACCESS_HOST_REGISTER_SUPPORTED = 45
    PAGEABLE_MEMORY_ACCESS_HOST_UNREGISTER_SUPPORTED = 46
    COOPERATIVE_LAUNCH = 47
    COOPERATIVE_MULTI_DEVICE_LAUNCH = 48
    MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 49
    CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM = 50
    CAN_USE_STREAM_MEM_OPS = 51
    CAN_USE_64_BIT_STREAM_MEM_OPS = 52
    CAN_USE_STREAM_WAIT_VALUE_NOR = 53
    COOPERATIVE_MULTI_DEVICE_UNAVAILABLE = 54
    MAX_BLOCKS_PER_MULTIPROCESSOR = 55
    GENERIC_COMPRESSION_SUPPORTED = 56
    MAX_PERSISTING_L2_CACHE_SIZE = 57
    MAX_ACCESS_POLICY_WINDOW_SIZE = 58
    RESERVED_SHARED_MEMORY_PER_BLOCK = 59
    SPARSE_CUDA_ARRAY_SUPPORTED = 60
    HOST_REGISTER_SUPPORTED = 61
    PAGEABLE_MEMORY_ACCESS_HOST_REGISTER_SUPPORTED = 62
    READ_ONLY_HOST_REGISTER_SUPPORTED = 63
    TIMELINE_SEMAPHORE_INTEROP_SUPPORTED = 64
    MEMORY_POOLS_SUPPORTED = 65
    GPU_DIRECT_RDMA_SUPPORTED = 66
    GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS = 67
    GPU_DIRECT_RDMA_WRITES_ORDERING = 68
    CLUSTER_LAUNCH = 69
    MEMORY_POOL_OVERSUBSCRIPTION_SUPPORTED = 70
    GPU_DIRECT_RDMA_REGISTERED_MEM_OPERATIONS = 71
    MAX_THREADS_PER_MULTIPROCESSOR = 72
    VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 73
    GPU_DIRECT_RDMA_RDMA_ATOMIC = 74
    MAX_BLOCKS_PER_MULTIPROCESSOR_WITH_PERSISTING_THREAD_BLOCKS = 75

@dataclass(slots=True)
class CudaDevice:
    """CUDA device information."""
    index: int
    name: str
    compute_capability: CudaComputeCapability
    total_vram_bytes: int
    free_vram_bytes: int
    multiprocessor_count: int
    clock_rate_khz: int
    memory_bus_width: int
    pci_bus_id: int
    pci_device_id: int
    pci_domain_id: int
    attributes: Dict[DeviceAttribute, int]
    driver_version: str
    runtime_version: str
    supports_managed_memory: bool
    supports_cooperative_launch: bool
    supports_memory_pools: bool
    supports_oversubscription: bool
    supports_virtual_memory: bool

@dataclass(slots=True)
class CudaContext:
    """CUDA context handle with metadata."""
    handle: int  # Opaque CUcontext
    device_idx: int
    flags: int
    is_primary: bool
    stream_count: int = 0

@dataclass(slots=True)
class CudaStream:
    """CUDA stream handle with metadata."""
    handle: int  # Opaque CUstream
    device_idx: int
    context: CudaContext
    is_default: bool = False
    priority: int = 0

@dataclass(slots=True)
class Result:
    """Result type for all CUDA operations."""
    success: bool
    value: Any = None
    error: Optional[CudaError] = None
    message: str = ""
    
    @classmethod
    def ok(cls, value: Any) -> 'Result':
        return cls(success=True, value=value)
    
    @classmethod
    def err(cls, error: CudaError, message: str = "") -> 'Result':
        return cls(success=False, error=error, message=message)
```

### 4.2 Initialization & Discovery

```python
def initialize() -> Result:
    """
    Initialize CUDA runtime. Must be called before any other function.
    Idempotent — safe to call multiple times.
    
    Returns:
        Result.ok(None) on success, Result.err() on failure
    """
    ...

def shutdown() -> Result:
    """
    Shutdown CUDA runtime. Releases all contexts and resources.
    
    Returns:
        Result.ok(None) on success
    """
    ...

def get_device_count() -> Result[int]:
    """
    Get number of CUDA-capable devices.
    
    Returns:
        Result.ok(count) or Result.err()
    """
    ...

def get_device(device_idx: int) -> Result[CudaDevice]:
    """
    Get complete device information.
    
    Args:
        device_idx: CUDA device index
        
    Returns:
        Result.ok(CudaDevice) or Result.err()
        
    Note:
        Calls cudaSetDevice(device_idx) internally before queries
    """
    ...

def get_device_name(device_idx: int) -> Result[str]:
    """
    Get human-readable device name.
    
    Args:
        device_idx: CUDA device index
        
    Returns:
        Result.ok(name) or Result.err()
    """
    ...

def get_compute_capability(device_idx: int) -> Result[CudaComputeCapability]:
    """
    Get compute capability (major, minor).
    
    Args:
        device_idx: CUDA device index
        
    Returns:
        Result.ok(CudaComputeCapability) or Result.err()
    """
    ...

def get_device_attribute(device_idx: int, attr: DeviceAttribute) -> Result[int]:
    """
    Query single device attribute.
    
    Args:
        device_idx: CUDA device index
        attr: DeviceAttribute to query
        
    Returns:
        Result.ok(value) or Result.err()
    """
    ...

def get_all_device_attributes(device_idx: int) -> Result[Dict[DeviceAttribute, int]]:
    """
    Query all device attributes at once.
    
    Args:
        device_idx: CUDA device index
        
    Returns:
        Result.ok({DeviceAttribute: value}) or Result.err()
    """
    ...
```

### 4.3 Context Management

```python
def create_context(device_idx: int, flags: int = 0) -> Result[CudaContext]:
    """
    Create CUDA context on specified device.
    
    Args:
        device_idx: Target device index
        flags: CUctx_flags (e.g., CU_CTX_SCHED_AUTO = 0, CU_CTX_SCHED_SPIN = 1)
        
    Returns:
        Result.ok(CudaContext) or Result.err()
        
    Note:
        Context becomes current for calling thread
    """
    ...

def destroy_context(context: CudaContext) -> Result:
    """
    Destroy CUDA context.
    
    Args:
        context: Context to destroy
        
    Returns:
        Result.ok(None) or Result.err()
    """
    ...

def get_current_context() -> Result[Optional[CudaContext]]:
    """
    Get current thread's CUDA context.
    
    Returns:
        Result.ok(CudaContext | None) or Result.err()
    """
    ...

def set_current_context(context: CudaContext) -> Result:
    """
    Set current thread's CUDA context.
    
    Args:
        context: Context to make current
        
    Returns:
        Result.ok(None) or Result.err()
    """
    ...

def get_context_device(context: CudaContext) -> Result[int]:
    """
    Get device index associated with context.
    
    Args:
        context: CUDA context
        
    Returns:
        Result.ok(device_idx) or Result.err()
    """
    ...
```

### 4.4 Stream Operations

```python
def create_stream(device_idx: int, priority: int = 0, flags: int = 0) -> Result[CudaStream]:
    """
    Create CUDA stream on device.
    
    Args:
        device_idx: Target device index
        priority: Stream priority (-1=low, 0=default, 1=high)
        flags: CUstream_flags (CU_STREAM_DEFAULT=0, CU_STREAM_NON_BLOCKING=1)
        
    Returns:
        Result.ok(CudaStream) or Result.err()
    """
    ...

def destroy_stream(stream: CudaStream) -> Result:
    """
    Destroy CUDA stream.
    
    Args:
        stream: Stream to destroy
        
    Returns:
        Result.ok(None) or Result.err()
    """
    ...

def synchronize_stream(stream: CudaStream) -> Result:
    """
    Synchronize stream (block until all operations complete).
    
    Args:
        stream: Stream to synchronize
        
    Returns:
        Result.ok(None) or Result.err()
    """
    ...

def query_stream(stream: CudaStream) -> Result[bool]:
    """
    Check if stream has completed all operations (non-blocking).
    
    Args:
        stream: Stream to query
        
    Returns:
        Result.ok(True if done, False if busy) or Result.err()
    """
    ...

def get_default_stream(device_idx: int) -> Result[CudaStream]:
    """
    Get default (legacy) stream for device.
    
    Args:
        device_idx: Device index
        
    Returns:
        Result.ok(CudaStream) or Result.err()
    """
    ...

def stream_wait_event(stream: CudaStream, event: 'CudaEvent') -> Result:
    """
    Make stream wait for event completion.
    
    Args:
        stream: Stream to wait
        event: Event to wait for
        
    Returns:
        Result.ok(None) or Result.err()
    """
    ...
```

### 4.5 Event Operations

```python
@dataclass(slots=True)
class CudaEvent:
    """CUDA event handle."""
    handle: int  # Opaque CUevent
    device_idx: int
    context: CudaContext

def create_event(device_idx: int, flags: int = 0) -> Result[CudaEvent]:
    """
    Create CUDA event.
    
    Args:
        device_idx: Target device index
        flags: CUevent_flags (CU_EVENT_DEFAULT=0, CU_EVENT_BLOCKING_SYNC=1, etc.)
        
    Returns:
        Result.ok(CudaEvent) or Result.err()
    """
    ...

def destroy_event(event: CudaEvent) -> Result:
    """Destroy CUDA event."""
    ...

def record_event(event: CudaEvent, stream: CudaStream) -> Result:
    """Record event in stream."""
    ...

def query_event(event: CudaEvent) -> Result[bool]:
    """Check if event has been recorded (non-blocking)."""
    ...

def synchronize_event(event: CudaEvent) -> Result:
    """Block until event completes."""
    ...

def elapsed_time(start: CudaEvent, end: CudaEvent) -> Result[float]:
    """
    Get elapsed time between two events in milliseconds.
    
    Returns:
        Result.ok(ms) or Result.err()
    """
    ...
```

### 4.6 Memory Queries (Context-Dependent)

```python
def get_memory_info(device_idx: int) -> Result[Tuple[int, int]]:
    """
    Get free and total memory for device (context-dependent!).
    
    Args:
        device_idx: Device index
        
    Returns:
        Result.ok((free_bytes, total_bytes)) or Result.err()
        
    CRITICAL:
        Internally calls cudaSetDevice(device_idx) before cudaMemGetInfo()
    """
    ...

def get_memory_info_raw(device_idx: int) -> Result[Tuple[int, int]]:
    """
    Get memory info WITHOUT setting device context.
    
    Args:
        device_idx: Device index (must already be current context)
        
    Returns:
        Result.ok((free_bytes, total_bytes)) or Result.err()
        
    WARNING:
        Caller MUST ensure cudaSetDevice(device_idx) was called first
    """
    ...
```

### 4.7 Driver & Runtime Versions

```python
def get_driver_version() -> Result[int]:
    """Get CUDA driver version (e.g., 12060 for 12.6)."""
    ...

def get_runtime_version() -> Result[int]:
    """Get CUDA runtime version (e.g., 12060 for 12.6)."""
    ...

def get_driver_version_string() -> Result[str]:
    """Get human-readable driver version."""
    ...

def get_runtime_version_string() -> Result[str]:
    """Get human-readable runtime version."""
    ...
```

### 4.8 Feature Detection

```python
def supports_memory_pools(device_idx: int) -> Result[bool]:
    """Check if device supports cudaMemPool API."""
    ...

def supports_oversubscription(device_idx: int) -> Result[bool]:
    """Check if device supports memory pool oversubscription."""
    ...

def supports_virtual_memory(device_idx: int) -> Result[bool]:
    """Check if device supports virtual memory management (cudaMemMap)."""
    ...

def supports_managed_memory(device_idx: int) -> Result[bool]:
    """Check if device supports cudaMallocManaged (unified memory)."""
    ...

def supports_cooperative_launch(device_idx: int) -> Result[bool]:
    """Check if device supports cooperative kernel launch."""
    ...

def supports_p2p(device_idx: int) -> Result[bool]:
    """Check if device supports peer-to-peer access."""
    ...

def supports_gpu_direct_rdma(device_idx: int) -> Result[bool]:
    """Check if device supports GPUDirect RDMA."""
    ...

def get_supported_compute_capabilities() -> List[CudaComputeCapability]:
    """Get list of all known compute capabilities for feature gating."""
    ...
```

---

## 5. Data Flow

```
initialize()
    │
    ├──► cudaRuntimeGetVersion()
    ├──► cudaDriverGetVersion()
    └──► cudaGetDeviceCount()
    
get_device(idx)
    │
    ├──► cudaSetDevice(idx) ◄─── CRITICAL: Context-dependent!
    ├──► cudaGetDeviceProperties()
    ├──► cudaDeviceGetAttribute() × N
    ├──► cudaMemGetInfo() (free, total)
    └──► Build CudaDevice dataclass
    
create_context(device_idx)
    │
    ├──► cudaSetDevice(device_idx)
    ├──► cudaCtxCreate(flags, device_idx)
    └──► Return CudaContext handle
    
create_stream(device_idx)
    │
    ├──► cudaSetDevice(device_idx)
    ├──► cudaStreamCreateWithPriority(priority, flags)
    └──► Return CudaStream handle
```

---

## 6. Error Handling Strategy

### 6.1 CUDA Error Mapping
```python
CUDA_ERROR_MAP = {
    0x00: CudaError.SUCCESS,
    0x01: CudaError.INVALID_VALUE,
    0x02: CudaError.OUT_OF_MEMORY,
    0x03: CudaError.NOT_INITIALIZED,
    0x04: CudaError.DEALLOCATED,
    0x64: CudaError.INVALID_DEVICE,       # 100
    0xC9: CudaError.INVALID_CONTEXT,      # 201
    0xCA: CudaError.CONTEXT_ALREADY_IN_USE, # 202
    0xD4: CudaError.PEER_ACCESS_UNSUPPORTED, # 212
    0xD5: CudaError.PEER_ACCESS_ALREADY_ENABLED, # 213
    0xD6: CudaError.PEER_ACCESS_NOT_ENABLED, # 214
}

def _check_cuda_error(err_code: int, operation: str) -> Result:
    """Map CUDA error code to Result."""
    if err_code == 0:
        return Result.ok(None)
    error = CUDA_ERROR_MAP.get(err_code, CudaError.UNKNOWN)
    return Result.err(error, f"{operation}: CUDA error {err_code} ({error.name})")
```

### 6.2 Logging Integration
```python
import logging
logger = logging.getLogger("umc.cuda_runtime")

def _log_cuda_call(operation: str, device_idx: int, result: Result):
    """Log CUDA operation with context."""
    if result.success:
        logger.debug(f"[CUDA] {operation} on GPU {device_idx}: OK")
    else:
        logger.warning(f"[CUDA] {operation} on GPU {device_idx}: FAILED - {result.message}")
```

---

## 7. Thread Safety

```python
import threading

# Global state protected by locks
_DEVICE_LOCKS: Dict[int, threading.Lock] = {}
_CONTEXT_LOCK = threading.Lock()
_INIT_LOCK = threading.Lock()
_initialized = False

def _get_device_lock(device_idx: int) -> threading.Lock:
    """Get or create lock for device."""
    with _CONTEXT_LOCK:
        if device_idx not in _DEVICE_LOCKS:
            _DEVICE_LOCKS[device_idx] = threading.Lock()
        return _DEVICE_LOCKS[device_idx]

def _with_device_context(device_idx: int, fn):
    """Execute function with device context set (thread-safe)."""
    lock = _get_device_lock(device_idx)
    with lock:
        # Save current device
        old_device = ctypes.c_int()
        cudaGetDevice(ctypes.byref(old_device))
        try:
            cudaSetDevice(device_idx)
            return fn()
        finally:
            cudaSetDevice(old_device.value)
```

---

## 8. Integration with Downstream Modules

```python
# umc_memory_manager.py usage
from umc_cuda_runtime import (
    create_context, destroy_context,
    create_stream, destroy_stream, synchronize_stream,
    get_memory_info, supports_memory_pools, supports_oversubscription,
    CudaContext, CudaStream, Result
)

class CudaMemoryManager:
    def __init__(self):
        self.contexts: Dict[int, CudaContext] = {}
        self.streams: Dict[int, List[CudaStream]] = {}
    
    def init_device(self, device_idx: int) -> Result:
        ctx_result = create_context(device_idx)
        if not ctx_result.success:
            return ctx_result
        self.contexts[device_idx] = ctx_result.value
        
        # Create default streams
        stream_result = create_stream(device_idx, priority=0)
        if stream_result.success:
            self.streams[device_idx] = [stream_result.value]
        return Result.ok(None)
    
    def get_free_memory(self, device_idx: int) -> Result[int]:
        return get_memory_info(device_idx).map(lambda x: x[0])
```

```python
# umc_transfer_manager.py usage
from umc_cuda_runtime import (
    create_stream, destroy_stream, synchronize_stream,
    create_event, record_event, query_event, elapsed_time,
    stream_wait_event,
    CudaStream, CudaEvent
)

class TransferManager:
    def __init__(self):
        self.transfer_streams: Dict[int, CudaStream] = {}  # per-device
    
    def create_transfer_stream(self, device_idx: int) -> Result[CudaStream]:
        return create_stream(device_idx, priority=1, flags=1)  # High priority, non-blocking
    
    def async_copy(self, src: int, dst: int, size: int, src_device: int, dst_device: int):
        # Use source device stream for P2P
        stream = self.transfer_streams[src_device]
        cudaMemcpyPeerAsync(dst, dst_device, src, src_device, size, stream.handle)
        return stream
```

---

## 9. Configuration Parameters

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `UMC_CUDA_LOG_LEVEL` | `INFO` | Logging level for CUDA operations |
| `UMC_CUDA_CTX_FLAGS` | `0` | Default context flags (JSON int) |
| `UMC_CUDA_STREAM_PRIORITY` | `0` | Default stream priority (-1, 0, 1) |
| `UMC_CUDA_ENABLE_P2P` | `1` | Auto-enable P2P on init (1=yes) |

---

## 10. Testing Requirements

| Test Case | Expected Behavior |
|-----------|-------------------|
| Initialize → shutdown | Clean init/shutdown cycle |
| get_device_count() | Returns correct GPU count |
| get_device(0) | Returns complete CudaDevice for GPU 0 |
| get_device(999) | Returns INVALID_DEVICE error |
| create_context → destroy_context | Context lifecycle works |
| create_stream → synchronize → destroy | Stream lifecycle works |
| get_memory_info(idx) | Returns (free, total) with context set |
| Concurrent calls on same device | Thread-safe, no corruption |
| Invalid device index | Returns INVALID_DEVICE, not crash |

---

## 11. Extension Points

Future enhancements (no core changes needed):
- **Graph capture**: Add `cudaGraph` support for operation recording
- **Cluster launch**: Add `cudaLaunchCluster` for Blackwell+
- **TMA (Tensor Memory Accelerator)**: Add `cudaTensorMap` for Hopper/Blackwell
- **Unified profiling**: Integration with `nvtx` for timeline profiling

---

## 12. Relationship to Phase 1

| Phase 1 (Diagnostics) | Phase 2 (Runtime) |
|----------------------|-------------------|
| `get_physical_vram_gb()` | Uses `get_memory_info()` internally |
| `get_device_name()` | Uses `get_device_name()` |
| `get_compute_capability()` | Uses `get_compute_capability()` |
| NVML fallback chain | Primary source, NVML for cross-validation |

**Key Principle**: Phase 2 provides the *mechanism* (CUDA API), Phase 1 provides the *policy* (diagnostics, budgets, pressure levels).

---

*End of Phase 2 Specification*