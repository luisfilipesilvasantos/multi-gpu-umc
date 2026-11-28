# High-Impact Features for UMC v4 Multi-GPU

**Prioritized implementation roadmap** based on root cause analysis and diagnostic findings.

---

## Executive Summary

The root cause of RTX 3060 idle while RTX 5060 Ti hits 99%:
1. **Incorrect conditional check** - `if _MULTI_GPU and _GPU_PRIORITY:` never evaluates True for valid multi-GPU config because `_GPU_PRIORITY` is a non-empty list (truthy in Python)
2. **Missing P2P enablement** - No `cudaDeviceEnablePeerAccess()` between devices
3. **No budget validation** - Cannot detect if placement exceeds physical VRAM

---

## Tier 1: Critical Fixes (Must Implement First)

### F1: Conditional Check Correction
**Location:** `src/umc_placement.py`
**Lines:** 1194-1218 (multiple functions)

**Current (buggy):**
```python
if _MULTI_GPU and _GPU_PRIORITY:  # List is always truthy!
    picked = _pick_gpu_for_model()
```

**Fix:**
```python
if _MULTI_GPU and len(_GPU_PRIORITY) > 1:  # Correct check
    picked = _pick_gpu_for_model()
```

**Impact:** Enables multi-GPU device selection to work
**Effort:** 30 minutes - single line fixes in 5 locations
**Risk:** Minimal - correctness fix only

---

### F2: Physical VRAM Budget Validation
**Location:** New - `umc_gpu_diagnostics.py` or integrated into existing

**Specification:**
```python
def validate_physical_vram_budget(device_idx: int, virtual_budget_gb: float) -> Dict[str, Any]:
    """Compare UMC virtual budget against actual hardware VRAM.
    
    Returns:
        {
            'is_valid': bool,
            'physical_total_gb': float,
            'virtual_budget_gb': float,
            'excess_gb': float,  # virtual - physical (negative = safe)
            'recommendations': List[str]
        }
    """
```

**Integration:** Call at startup after `get_gpu_count()` and device enumeration

**Impact:** Prevents allocation failures from budget misconfiguration
**Effort:** 2 hours
**Priority:** Must before production deployment

---

### F3: P2P Transfer Enablement
**Location:** `umc_multigpu_tools.py` or `umc_transfer_manager.py`

**Specification:**
```python
def enable_p2p_if_available(device_a: int, device_b: int) -> bool:
    """Enable peer-to-peer access between two GPUs.
    
    Requirements:
    - GPUs must be on same PCIe root complex or NVLink
    - NVIDIA driver must support P2P
    
    Returns: True if P2P enabled or was already available
    """
```

**Integration:** Call during multi-GPU initialization, after topology detection

**Impact:** Eliminates CPU roundtrip for GPU-to-GPU transfers
**Effort:** 2 hours
**Priority:** High - performance critical

---

## Tier 2: Core Multi-GPU Support

### F4: Strategy B Implementation (Component Distribution)
**Location:** Integration into existing `_patched_*` functions

**Strategy B Mapping:**

| Component | Device | Rationale |
|-----------|--------|-----------|
| UNet (primary) | cuda:0 (5060 Ti, 16GB) | Largest memory requirement, hottest access |
| VAE | cuda:1 (3060, 12GB) | Smaller, less frequent access |
| Text Encoders | cuda:1 (3060, 12GB) | Moderate size, can share with VAE |
| Intermediate (clip) | cuda:1 (3060, 12GB) | Temporary, fits in 12GB |

**Implementation Points:**

1. `_patched_get_torch_device()` - UNet always uses `_GPU_PRIORITY[0]`
2. `_patched_vae_device()` - Uses `_GPU_PRIORITY[1]` if available
3. `_patched_text_encoder_device()` - Uses `_GPU_PRIORITY[1]`
4. `_patched_intermediate_device()` - Uses `_GPU_PRIORITY[1]`

**Impact:** Properly distributes workload across GPUs
**Effort:** 1 hour (configuration, not code change)
**Priority:** High

---

### F5: Memory Pressure Detection
**Location:** `umc_gpu_diagnostics.py`

**Specification:**
```python
def get_memory_pressure_level(device_idx: int) -> str:
    """Return memory pressure status.
    
    Returns: 'normal', 'warning' (70-85%), 'critical' (85-95%), 'exhausted' (>95%)
    """

def should_evict_models(device_idx: int, threshold: float = 0.95) -> bool:
    """Check if eviction pipeline should trigger."""
```

**Integration:** Call in allocation path before large allocations

**Impact:** Proactive eviction prevents OOM
**Effort:** 1 hour
**Priority:** Medium-High

---

### F6: Diagnostic Mode Evidence Collection
**Location:** `umc_placement.py` with `UMC_DEBUG_GPU_PLACEMENT` flag

**Specification:**
```python
def log_placement_diagnostics(component: str, device_idx: int, 
                              virtual_budget_gb: float, physical_vrl_gb: float):
    """Log detailed placement decision with physical/virtual comparison."""
```

**Integration Points:**
- `_patched_get_torch_device()`: Log UNet placement
- `_patched_vae_device()`: Log VAE placement  
- `_patched_text_encoder_device()`: Log encoder placement

**Output Format:**
```
[UMC_DEBUG] UNet placement: cuda:0, virtual_budget=16.0GB, physical=15.8GB, discrepancy=-0.2GB
[UMC_DEBUG] VAE placement: cuda:1, virtual_budget=12.0GB, physical=11.9GB, discrepancy=-0.1GB
```

**Impact:** Provides runtime evidence for diagnosis and tuning
**Effort:** 2 hours
**Priority:** High (verification of fixes)

---

## Tier 3: Performance Optimization

### F7: Transfer Time Estimation
**Location:** `umc_transfer_manager.py`

**Specification:**
```python
def estimate_transfer_time_mb(device_a: int, device_b: int, size_mb: int) -> float:
    """Estimate transfer time in milliseconds.
    
    Uses: 
    - P2P bandwidth if enabled (40-100 GB/s NVLink)
    - PCIe bandwidth otherwise (16-32 GB/s)
    """
```

**Integration:** Used by scheduler for migration decisions

**Impact:** Enables informed scheduling decisions
**Effort:** 2 hours
**Priority:** Medium

---

### F8: Async Prefetch Pipeline
**Location:** `umc_transfer_manager.py`

**Specification:**
```python
class AsyncPrefetcher:
    def prefetch_unet_weights(self, target_device: int):
        """Prefetch UNet weights before inference starts."""
        
    def prefetch_vae_weights(self, target_device: int):
        """Prefetch VAE weights (lower priority)."""
```

**Integration:** Called during ComfyUI workflow setup

**Impact:** Reduces latency spikes from page faults
**Effort:** 3 hours
**Priority:** Medium

---

## Diagnostic Verification Plan

### Before Fix (Baseline Evidence)

1. Set `UMC_DEBUG_GPU_PLACEMENT=1`
2. Run diffusion inference
3. Expected output showing:
   - "single-GPU fallback" message
   - All models on cuda:0
   - No P2P transfers

### After Fix (Verification Evidence)

1. Set `UMC_DEBUG_GPU_PLACEMENT=1`
2. Run diffusion inference
3. Expected output showing:
   - All devices participating
   - Component distribution per Strategy B
   - P2P transfers between devices
   - Memory pressure logging

---

## Risk Assessment

| Feature | Risk Level | Mitigation |
|---------|------------|------------|
| F1: Conditional Fix | Low | Single-line change, correctness fix |
| F2: Budget Validation | Low | Read-only validation |
| F3: P2P Enablement | Medium | Check for errors, fallback to CPU |
| F4: Strategy B | Low | Configuration-based |
| F5: Pressure Detection | Low | Read-only monitoring |
| F6: Debug Logging | None | Controlled by env var |
| F7: Time Estimation | Low | Fallback to conservative estimate |
| F8: Async Prefetch | Medium | Error handling in transfer |

---

## Implementation Order

```
1. F1 - Conditional Fix (30 min)
2. F2 - Budget Validation (2h)  
3. F3 - P2P Enablement (2h)
4. F4 - Strategy B Config (1h)
5. F6 - Debug Logging (2h)
6. Test with UMC_DEBUG_GPU_PLACEMENT=1
7. F5 - Pressure Detection (1h)
8. F7 - Transfer Estimation (2h)
9. F8 - Async Prefetch (3h)
```

**Total Estimated Effort:** ~13 hours

---

## Success Criteria

After implementing Tier 1+2:

1. **Device Distribution:** Both GPUs actively utilized
2. **Memory Utilization:** 80%+ on both devices during inference
3. **No OOM Errors:** Allocations stay within physical VRAM
4. **Debug Output:** Clear evidence of multi-GPU placement decisions
5. **Transfer Efficiency:** GPU-to-GPU transfers avoid CPU

---

## Testing Commands

```bash
# Enable diagnostic mode
set UMC_DEBUG_GPU_PLACEMENT=1

# Launch with multi-GPU config
python.exe -s ComfyUI\main.py --windows-standalone-build ^
  --umc-vram 16 --umc-ram 48 --umc-pagefile 40 ^
  --umc-v4-multi-gpu 1 ^
  --umc-v4-gpu-priority 0,1 ^
  --umc-v4-vram-per-gpu 16:12

# Expected: Log shows component distribution
# Expected: GPU utilization on both devices
# Expected: No "single-GPU fallback" messages
```

---

## Related Files

- `src/umc_placement.py` - Core placement logic
- `umc_bridge_v3.py` - Native DLL interface
- `docs/knowledge/pdf_concept_mapping.md` - Reference mappings
- `docs/knowledge/umc_module_specifications.md` - Module specs