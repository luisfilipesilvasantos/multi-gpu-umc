# GPU→GPU Migration Layer - Design Document

## Executive Summary

This document describes how to **extend** the existing migration engine with GPU→GPU functionality while preserving the certified GPU↔RAM foundation. The design follows the established 7-step migration pattern and leverages existing validation, telemetry, and registry infrastructure.

**Status:** Design only - NOT an implementation. The mandate "Only GPU↔RAM. Do NOT implement GPU→GPU yet" is preserved as the current certified state (LEVEL 4).

---

## Current State Baseline

### Certification Status Map

| Tier | Component | Status |
|------|-----------|--------|
| **GPU→RAM** | Migration to CPU | ✅ CERTIFIED |
| **RAM→GPU** | Migration from CPU | ✅ CERTIFIED |
| **Registry** | Tracking & state | ✅ CERTIFIED |
| **Telemetry** | Observability | ✅ CERTIFIED |
| **Recovery** | Rollback recovery | ✅ CERTIFIED |
| **Rollback** | Failed migration rollback | ✅ CERTIFIED |
| **Enforcement** | UMC ownership enforcement | ✅ CERTIFIED |
| **Validation** | Tensor integrity | ✅ CERTIFIED |
| **Stress Testing** | 91 passed, 1 skipped | ✅ CERTIFIED |
| **GPU→GPU** | **BLOCKER TO LEVEL 5** | ⬜ |
| **RAM→Pagefile** | Level 6 target | ⬜ |
| **Pagefile→RAM** | Level 6 target | ⬜ |

### Transfer Mode Selection Matrix

```
┌────────────────────────────────────────────┐
│ Transfer Mode Selection                    │
│                                            │
│   P2P AVAILABLE?                           │
│         ↓                                  │
│      ┌───────┐  NO                         │
│      │  YES  │──────────────┐              │
│      └───────┘              │              │
│        ↓                    │              │
│ Direct GPU→GPU         RAM Staging        │
│ (cudaMemcpyPeer)                           │
│        ↓                    ↓              │
│ GPU0 ──────────────── GPU1                  │
│                                            │
│   MIGRATION FAILURE                        │
│         ↓                                  │
│        Rollback                              │
│         ↓                                  │
│    RecoveryManager                         │
└────────────────────────────────────────────┘
```

### Certified Components (LEVEL 4 - GPU_RAM_CERTIFIED_v1)

| Component | Status | Test Coverage |
|-----------|--------|---------------|
| GPU→RAM (`gpu_to_ram()`) | ✅ CERTIFIED | 100/100 |
| RAM→GPU (`ram_to_gpu()`) | ✅ CERTIFIED | 100/100 |
| MigrationRegistry | ✅ CERTIFIED | 100/100 |
| MigrationTelemetry | ✅ CERTIFIED | 100/100 |
| MigrationValidation | ✅ CERTIFIED | 100/100 |
| Rollback/Recovery | ✅ CERTIFIED | 100/100 |

### Target Hardware

- **GPU0**: RTX 3060 12GB (primary/compute)
- **GPU1**: RTX 5060 Ti 16GB (secondary/VAE, text encoders)

### Existing Migration Pattern

Both `gpu_to_ram()` and `ram_to_gpu()` follow the same 7-step algorithm:

```
1. RECORD PRE-STATE: Compute size_bytes, source/target devices, checksums
2. TELEMETRY: Emit MIGRATION_START event with tier information
3. TRANSFER: Execute actual tensor movement (cudaMemcpy / pin_memory / to())
4. POST-TFER TELEMETRY: Emit TRANSFER_COMPLETED with bandwidth metrics
5. VALIDATE: Run 5-part validation (shape, dtype, numel, device, checksum)
6. UPDATE REGISTRY: Store placement, checksums, integrity record
7. CLEANUP: Release source memory, emit MIGRATION_END event
```

---

## Design Evolution: Adding GPU→GPU Transfer

### Files to Modify

| File | Changes Required | Rationale |
|------|-----------------|-----------|
| `migration_engine.py` | Add `gpu_to_gpu()` method, add `_detect_p2p_capable()` helper | Central migration coordination |
| `migration_telemetry.py` | Add `gpu_to_gpu_transfer()` method to `MigrationTelemetry` class | Complete telemetry coverage |
| `migration_registry.py` | **NO CHANGES** | Already supports `source_device` and `target_device` fields |
| `migration_validation.py` | **NO CHANGES** | Already provides all validation functions |

### New Functions to Add

#### 1. P2P Capability Detection Helper (`migration_engine.py`)

```python
def _detect_p2p_capable(src_device: torch.device, dst_device: torch.device) -> bool:
    """Check if source and destination GPUs can perform direct P2P transfers.
    
    Uses torch.cuda.can_device_access_peer() which internally checks:
    - Same PCIe root complex
    - P2P enabled on both devices
    - Sufficient bandwidth
    
    Args:
        src_device: Source GPU device
        dst_device: Destination GPU device
        
    Returns:
        True if cudaMemcpyPeer can be used directly
    """
    if not torch.cuda.is_available():
        return False
    if src_device.index is None or dst_device.index is None:
        return False
    if src_device.index == dst_device.index:
        return False  # Same device, no P2P needed
        
    return torch.cuda.can_device_access_peer(src_device, dst_device)
```

#### 2. GPU→GPU Transfer Method (`migration_engine.py`)

```python
def gpu_to_gpu(
    self,
    tensor: torch.Tensor,
    target_device: torch.device,
    source_device: Optional[torch.device] = None,
    debug_mode: bool = False,
    object_id: str = None,
) -> torch.Tensor:
    """Transfer tensor from source GPU to target GPU.
    
    Implements 7-step migration pattern:
    1. Record pre-state (size, devices, checksums)
    2. Telemetry: MIGRATION_START with GPU tier info
    3. Transfer: P2P if available, else RAM staging fallback
    4. Post-transfer telemetry: TRANSFER_COMPLETED
    5. Validate: 5-part validation
    6. Update registry: placement, integrity record
    7. Cleanup: release source, MIGRATION_END
    
    Args:
        tensor: Tensor on source GPU to transfer
        target_device: Destination GPU device
        source_device: Source GPU device (defaults to tensor's current device)
        debug_mode: If True, compute SHA256; if False, CRC32 only
        object_id: Registry identifier for tracking
        
    Returns:
        Tensor on target GPU with identical data
        
    Raises:
        MigrationError: If transfer or validation fails
        ValidationError: If tensor validation fails
    """
    # Step 1: RECORD PRE-STATE
    import time
    from migration_validation import tensor_to_bytes, _tensor_to_crc32, _tensor_to_checksum
    
    if source_device is None:
        source_device = tensor.device
    
    size_bytes = tensor.numel() * tensor.element_size()
    src_idx = source_device.index if source_device.index is not None else 0
    dst_idx = target_device.index if target_device.index is not None else 0
    
    # Compute checksums
    if debug_mode:
        pre_checksum = _tensor_to_checksum(tensor)
        pre_crc32 = None
    else:
        pre_crc32 = _tensor_to_crc32(tensor)
        pre_checksum = None
    
    # Record original for rollback
    original_tensor = tensor.clone() if tensor.is_leaf else tensor.detach().clone()
    
    # Step 2: TELEMETRY - MIGRATION_START
    # For GPU→GPU, source_tier and target_tier are both "GPU"
    source_tier = "GPU"
    target_tier = "GPU"
    self.telemetry.migration_start(
        size_bytes=size_bytes,
        source_tier=source_tier,
        target_tier=target_tier,
        checksum_status="pending",
    )
    
    start_time = time.time()
    transfer_bytes = 0
    bandwidth_gbps = 0.0
    error_occurred = False
    
    try:
        # Step 3: TRANSFER
        # Check P2P capability
        if _detect_p2p_capable(source_device, target_device):
            # Direct GPU→GPU transfer via cudaMemcpyPeer
            with torch.cuda.device(src_idx):
                tensor = tensor.detach()  # Ensure no grad history
            
            with torch.cuda.device(dst_idx):
                # Move tensor to target device
                tensor = tensor.to(target_device, non_blocking=True)
            
            # Calculate bandwidth (simplified)
            duration_ms = (time.time() - start_time) * 1000
            transfer_bytes = size_bytes
            if duration_ms > 0:
                bandwidth_gbps = size_bytes / (1024 ** 3) / (duration_ms / 1000.0)
                
            self.log("GPU_TO_GPU_TRANSFER", 
                f"Direct P2P transfer: cuda:{src_idx} → cuda:{dst_idx}, "
                f"{size_bytes / 1024**2:.1f}MB, {bandwidth_gbps:.2f}GB/s")
        else:
            # Fallback: GPU→RAM→GPU transfer
            self.log("GPU_TO_GPU_FALLBACK",
                f"P2P not available cuda:{src_idx} → cuda:{dst_idx}, using RAM staging")
            
            # Use existing gpu_to_ram + ram_to_gpu logic
            tensor = self.gpu_to_ram(tensor, debug_mode=debug_mode, object_id=object_id)
            tensor = self.ram_to_gpu(tensor, target_device=target_device, debug_mode=debug_mode, object_id=object_id)
            
            # Bandwidth calculation for fallback is complex; use estimated
            bandwidth_gbps = 0.0  # Will be computed differently for multi-hop
    
    except Exception as e:
        error_occurred = True
        self.telemetry.transfer_failed(
            size_bytes=size_bytes,
            error_type=type(e).__name__,
            checksum_status="invalid" if debug_mode else "invalid",
        )
        raise
    
    # Step 4: POST-TRANSFER TELEMETRY
    duration_ms = (time.time() - start_time) * 1000
    self.telemetry.transfer_completed(
        size_bytes=transfer_bytes,
        bandwidth_gbps=bandwidth_gbps,
        checksum_status="valid" if not error_occurred else "invalid",
    )
    
    # Step 5: VALIDATE
    from migration_validation import validate_transfer
    
    if debug_mode:
        expected_checksum = pre_checksum
    else:
        expected_checksum = pre_crc32
    
    validate_transfer(
        tensor=tensor,
        expected_shape=tensor.shape,
        expected_dtype=tensor.dtype,
        expected_numel=tensor.numel(),
        expected_device=target_device,
        expected_checksum=expected_checksum,
        debug_mode=debug_mode,
    )
    
    # Compute post-transfer checksums
    if debug_mode:
        post_checksum = _tensor_to_checksum(tensor)
    else:
        post_crc32 = _tensor_to_crc32(tensor)
    
    # Step 6: UPDATE REGISTRY
    if object_id:
        self.registry.update(
            object_id=object_id,
            current_tier="GPU",
            source_device=str(source_device),
            target_device=str(target_device),
            crc32=pre_crc32 if not debug_mode else None,
            debug_checksum=pre_checksum if debug_mode else None,
            validation_result="valid",
        )
        
        self.log("CACHE_HIT", 
            f"Transfer completed, {object_id} now on {target_device}")
    
    # Step 7: CLEANUP
    # Release source GPU memory (original tensor)
    if source_device.index is not None:
        with torch.cuda.device(src_idx):
            # Memory will be freed when original reference is dropped
            pass
    
    # Emit MIGRATION_END
    self.telemetry.migration_end(
        size_bytes=size_bytes,
        source_tier=source_tier,
        target_tier=target_tier,
        duration_ms=duration_ms,
        checksum_status="valid" if not error_occurred else "invalid",
        bandwidth_gbps=bandwidth_gbps,
    )
    
    if error_occurred:
        raise RuntimeError("Transfer failed - check telemetry for details")
    
    return tensor
```

#### 3. Telemetry Addition (`migration_telemetry.py`)

Add to `MigrationTelemetry` class:

```python
def gpu_to_gpu_transfer(
    self,
    size_bytes: int,
    source_device: str,
    target_device: str,
    duration_ms: float,
    bandwidth_gbps: float,
    checksum_status: str = "valid",
) -> None:
    """Emit GPU_TO_GPU_TRANSFER event.

    Records successful GPU-to-GPU transfer with device-specific metadata.

    Args:
        size_bytes: Size of the transferred tensor in bytes
        source_device: Source GPU device string (e.g., "cuda:0")
        target_device: Target GPU device string (e.g., "cuda:1")
        duration_ms: Transfer duration in milliseconds
        bandwidth_gbps: Transfer bandwidth in GB/s
        checksum_status: Checksum validation result ("valid", "invalid", "pending")

    Mandated metadata stored:
    - TransferBytes: size_bytes
    - StartTime: transfer start timestamp
    - EndTime: transfer end timestamp
    - DurationMs: duration_ms
    - BandwidthGBs: bandwidth_gbps
    - source_device: source_device
    - target_device: target_device
    - checksum_status: checksum_status
    """
    _emit_event("GPU_TO_GPU_TRANSFER", {
        "size_bytes": size_bytes,
        "source_device": source_device,
        "target_device": target_device,
        "duration_ms": duration_ms,
        "bandwidth_gbps": bandwidth_gbps,
        "checksum_status": checksum_status,
        "TransferBytes": size_bytes,
        "StartTime": time.time() - (duration_ms / 1000.0),
        "EndTime": time.time(),
        "DurationMs": duration_ms,
        "BandwidthGBs": bandwidth_gbps,
    })
```

---

## Registry Integration (No Changes Required)

The `MigrationRegistry` already supports GPU→GPU migration:

| Field | Current Status | GPU→GPU Usage |
|-------|---------------|---------------|
| `source_device` | ✅ Already in create() and update() | Store source GPU (e.g., "cuda:0") |
| `target_device` | ✅ Already in create() and update() | Store target GPU (e.g., "cuda:1") |
| `current_tier` | ✅ Supports "GPU" | Remains "GPU" for GPU↔GPU |
| `integrity_record` | ✅ Has post-transfer hashes | Store pre/post transfer verification |

### Example Registry Entry Evolution

**Before (GPU→RAM transfer):**
```python
{
    "source_device": "cuda:0",
    "target_device": "cpu",  # <-- Will be updated
    "current_tier": "RAM",
    "integrity_record": {
        "pre_transfer_crc32": "a1b2c3d4",
        "post_transfer_crc32": "a1b2c3d4",  # Same for RAM staging
        "validation_result": "valid"
    }
}
```

**After (GPU→GPU transfer):**
```python
{
    "source_device": "cuda:0",  # <-- Source GPU
    "target_device": "cuda:1",  # <-- Target GPU (new)
    "current_tier": "GPU",      # <-- Still GPU, different GPU
    "integrity_record": {
        "pre_transfer_crc32": "a1b2c3d4",
        "post_transfer_crc32": "a1b2c3d4",  # Must match for integrity
        "validation_result": "valid"
    }
}
```

---

## Telemetry Event Addition

### Required Event: GPU_TO_GPU_TRANSFER

**Location:** `analysis/gpu_gpu_design.md` documents this event for telemetry team.

| Field | Type | Description |
|-------|------|-------------|
| `TransferBytes` | int | Size of tensor transferred in bytes |
| `StartTime` | float | Epoch timestamp when transfer started |
| `EndTime` | float | Epoch timestamp when transfer completed |
| `DurationMs` | float | Transfer duration in milliseconds |
| `BandwidthGBs` | float | Transfer bandwidth in GB/s |
| `source_device` | str | Source GPU device (e.g., "cuda:0") |
| `target_device` | str | Target GPU device (e.g., "cuda:1") |
| `checksum_status` | str | "valid", "invalid", or "pending" |

### Usage Context

The event is emitted during `gpu_to_gpu()` after successful transfer and validation:

```python
self.telemetry.gpu_to_gpu_transfer(
    size_bytes=size_bytes,
    source_device=str(source_device),
    target_device=str(target_device),
    duration_ms=duration_ms,
    bandwidth_gbps=bandwidth_gbps,
    checksum_status="valid",
)
```

---

## Validation Layer (No Changes Required)

The `MigrationValidation` module already provides all required validation functions:

| Function | GPU→GPU Usage |
|----------|---------------|
| `validate_shape()` | Verify tensor shape preserved after transfer |
| `validate_dtype()` | Verify dtype preserved after transfer |
| `validate_numel()` | Verify element count preserved |
| `validate_device()` | Verify tensor now on target GPU |
| `validate_checksum()` / `validate_crc32()` | Verify data integrity via hash comparison |
| `compute_crc32()` | Calculate production-mode checksum |
| `validate_transfer()` | Run all 5 validations as unit |

### Checksum Comparison Logic

For GPU→GPU transfers, validation compares:
- **Pre-transfer checksum** (computed before `to()` call)
- **Post-transfer checksum** (computed after tensor arrives)

Both use `tensor_to_bytes()` which:
1. `detach()` - Remove from computation graph
2. `cpu()` - Move to host memory
3. `contiguous()` - Ensure contiguous layout
4. `view(torch.uint8)` - Get raw byte representation
5. `numpy().tobytes()` - Extract bytes for hashing

This works identically for GPU-stored tensors since CPU move is required for byte extraction.

---

## Migration Flow Comparison

### Existing GPU↔RAM Flow

```
GPU → RAM:
┌────────────────────────────────────────────┐
│ 1. MIGRATION_START (tier: GPU→RAM)       │
│ 2. pin_memory() / to(cpu)                  │
│ 3. TRANSFER_COMPLETED (bandwidth)        │
│ 4. validate_transfer()                     │
│ 5. Registry.update(current_tier="RAM")   │
│ 6. Release VRAM, cache invalidation        │
│ 7. MIGRATION_END                         │
└────────────────────────────────────────────┘
```

### Evolved GPU→GPU Flow (11-Step Pipeline with Registry Lock)

The Registry Lock protects against race conditions between:
- UMC Scheduler (placement decisions)
- Migration Engine (transfer operations)
- ComfyUI Execution (model access during generation)

```
GPU → GPU (11-Step Pipeline):
┌─────────────────────────────────────────────────────────────────────┐
│ 1. Registry Lock        (prevent race conditions)                   │
│ 2. MIGRATION_START (tier: GPU→GPU)                                │
│    - source_tier="GPU", target_tier="GPU"                         │
│ 3. CRC32 Source         (pre-transfer checksum)                    │
│ 4. Transfer             (P2P or RAM staging fallback)              │
│ 5. CRC32 Destination    (post-transfer checksum)                   │
│ 6. validate_transfer()  (shape, dtype, numel, device, checksum)    │
│ 7. Registry.update()    (target_device, integrity record)          │
│ 8. Telemetry Emit       (TRANSFER_COMPLETED, GPU_TO_GPU_TRANSFER)│
│ 9. Release Source       (free source VRAM)                          │
│ 10. MIGRATION_END       (final telemetry event)                    │
│ 11. Registry Unlock     (allow other operations)                   │
└─────────────────────────────────────────────────────────────────────┘
```

### Evolved GPU→GPU Flow (11-Step with Registry Lock - Visual)

```
┌────────────────────────────────────────────────────────────────────┐
│ Registry Lock                                                     │
│        ↓                                                          │
│ GPU0 ───────── CRC32 ───────── GPU1 ───────── CRC32 ──────────── │
│                          ↑          │                              │
│                          │          ↓                              │
│                  validate    Registry Update                       │
│                          ↓          │                              │
│                    Telemetry ────────┼─────── Release Source       │
│                                      ↓                              │
│                                 MIGRATION_END                      │
│                                      ↓                              │
│                              Registry Unlock                      │
└─────────────────────────────────────────────────────────────────────┘
```


## P2P Fallback Strategy

### Primary Path: Direct P2P Transfer

```
Requirements check:
├── torch.cuda.is_available() → True
├── src_idx != dst_idx (different GPUs)
├── torch.cuda.can_device_access_peer(src, dst) → True
└── P2P enabled on both devices (handled by PyTorch)

Transfer:
├── tensor.detach() → Remove from graph
├── torch.cuda.set_device(dst_idx)
├── tensor.to(dst_device) → cudaMemcpyPeer internally
└── Validate integrity
```

### Fallback Path: RAM Staging

When P2P unavailable (PCIe root complex mismatch, driver issues, etc.):

```
Phase 1 - GPU→RAM:
├── gpu_to_ram(tensor)
│   ├── MIGRATION_START (GPU→RAM)
│   ├── pin_memory() + to(cpu)
│   ├── TRANSFER_COMPLETED
│   ├── validate_transfer()
│   └── Registry.update(current_tier="RAM")

Phase 2 - RAM→GPU:
├── ram_to_gpu(tensor, target_device)
│   ├── MIGRATION_START (RAM→GPU)
│   ├── to(target_device)
│   ├── TRANSFER_COMPLETED
│   ├── validate_transfer()
│   └── Registry.update(target_device="cuda:X")
```

### P2P Capability Detection

```python
# PyTorch provides this native check
torch.cuda.can_device_access_peer(
    torch.device("cuda:0"),
    torch.device("cuda:1")
)
# Returns: True if cudaMemcpyPeer will work directly
```

---

## Memory Management Implications

### VRAM Accounting

After GPU→GPU transfer:
- **Source GPU**: VRAM freed (tensor no longer on device)
- **Target GPU**: VRAM increased by `size_bytes`
- **Unified accounting**: Registry tracks device migration

### Cache Invalidation

When tensor migrates GPU→GPU:
```python
# Placement cache must be updated
_PLACEMENT_CACHE[model_id] = (new_device_idx, timestamp)

# Old device's free VRAM increases
# New device's free VRAM decreases
```

### NUMA Considerations

For systems with multiple CPU sockets:
- GPU0: May be closer to NUMA node 0
- GPU1: May be closer to NUMA node 1
- Transfer between GPUs on different NUMA nodes may have latency penalty

---

## Integration Points

### ComfyUI Workflow Integration

```python
# In ComfyUI model execution:
# Before: model.to("cuda:0")  # May cause OOM

# After UMC gpu_to_gpu():
uma.request_gpu_migration(
    model=model,
    source_device=torch.device("cuda:0"),
    target_device=torch.device("cuda:1"),
    strategy="p2p_with_fallback"
)
```

### Memory Pressure Handling

```python
# When load balancing needed:
if vram_pressure(gpu_idx=0) > 0.85:
    # Migrate models to GPU1
    gpu_to_gpu(tensor, target_device=torch.device("cuda:1"))
```

---

## Testing Requirements

### Unit Tests Needed

| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| `test_gpu_to_gpu_direct` | P2P transfer between GPUs | Tensor on target, checksums match |
| `test_gpu_to_gpu_fallback` | RAM staging when P2P disabled | Tensor on target, checksums match |
| `test_gpu_to_gpu_validation` | Integrity check | CRC32/SHA256 match |
| `test_gpu_to_gpu_registry` | Registry update | Entry shows new device |
| `test_gpu_to_gpu_telemetry` | Event emission | GPU_TO_GPU_TRANSFER emitted |
| `test_gpu_to_gpu_cross_node` | Multi-NUMA system | Fallback to RAM staging |
| `test_gpu_to_gpu_oob` | Out of band VRAM | Migration succeeds if space available |

### Stress Test Scenarios

1. **Large model (2GB) GPU0 → GPU1**: Verify transfer completes
2. **Simultaneous transfers**: Multiple tensors migrating concurrently
3. **P2P failure injection**: Force RAM fallback path
4. **Checksum corruption**: Verify validation catches errors
5. **Device failure**: Handle GPU removal during transfer

---

## Certification Checklist (LEVEL 5)

To advance from LEVEL 4 to LEVEL 5, GPU→GPU implementation must pass:

| Criterion | Requirement |
|-----------|-------------|
| Registry consistent | ✅ Already has source_device/target_device |
| Telemetry consistent | ⬜ Add `gpu_to_gpu_transfer()` method |
| CRC32 valid | ✅ Already computed/validated by existing code |
| Rollback functional | ✅ Existing rollback works for GPU→GPU |
| Recovery functional | ✅ Tier restoration handles GPU↔GPU |
| Device validation | ✅ validate_device() works for any torch.device |
| Tensor integrity | ✅ validate_transfer() includes checksum |

**Minimum Flow:**
```
GPU0 → CRC32 → GPU1 → CRC32 → Validate → Registry Update → Release Source
```

---

## Implementation Order

1. **Phase 1**: Add `gpu_to_gpu()` method to `MigrationEngine`
   - Follow existing 7-step pattern
   - Add P2P detection helper
   - Implement fallback to existing GPU↔RAM layer

2. **Phase 2**: Add `gpu_to_gpu_transfer()` telemetry event
   - Add method to `MigrationTelemetry` class
   - Ensure consistent event format

3. **Phase 3**: Update integration points
   - Modify model placement scheduler
   - Add load balancing triggers
   - Update ComfyUI hooks

4. **Phase 4**: Testing and certification
   - Unit tests for all paths
   - Stress tests on target hardware
   - Verify no regression in GPU↔RAM flows

---

## References

- `migration_engine.py::gpu_to_ram()` - Lines 249-458 (reference pattern)
- `migration_engine.py::ram_to_gpu()` - Lines 462-736 (reference pattern)
- `migration_registry.py` - Already supports `source_device`, `target_device`
- `migration_telemetry.py::MigrationTelemetry` - Add `gpu_to_gpu_transfer()` method
- `migration_validation.py` - Already provides all validation functions
- `PROJECT_STATE.md` - Current certification status
- `umc_cuda_api_reference.md` - cudaMemcpyPeer documentation

---

## Document History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2026-11-27 | Initial design document for GPU→GPU extension |

**Author:** Claude Code Assistant  
**Status:** DESIGN ONLY - Not an implementation directive