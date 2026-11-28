# SCAIL-2 Workflow Test Log Checklist - Phase 1

## Test Run Identification
- [ ] Test run date: 2026-11-24
- [ ] Environment: D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable\UMC_v4_strata
- [ ] GPU configuration: 2 CUDA devices (GPU0, GPU1)
- [ ] Aimdo status: disabled (UMC_V4_AIMDO_MULTIGPU=0)

## Phase 1: Baseline - aimdo disabled

### 1.1 ComfyUI Startup
- [ ] ComfyUI starts without errors ✅ (pending execution)
- [ ] UMC v4 placement manager initializes correctly ✅ (pending execution)
- [ ] GPUs detected and configured ✅ (pending execution)
- [ ] Environment variables read correctly ✅ (pending execution)

### 1.2 Device Selection (aimdo disabled, priority [1, 0])
- [ ] GPU1 (cuda:1) assigned for first models when has VRAM ✅ (pending execution)
- [ ] GPU0 (cuda:0) assigned when GPU1 at/above capacity ✅ (pending execution)
- [ ] Device assignment logs captured for each model load ✅ (pending execution)
- [ ] No forced cuda:1 when aimodo disabled and VRAM insufficient ✅ (pending execution)

### 1.3 VRAM Monitoring
- [ ] VRAM0 free/total tracked before/after each model load ✅ (pending execution)
- [ ] VRAM1 free/total tracked before/after each model load ✅ (pending execution)
- [ ] RAM usage tracked before/after each model load ✅ (pending execution)
- [ ] Staging/eviction events logged ✅ (pending execution)

### 1.4 Threshold Behavior
- [ ] _MARGEM (1GB) used for VRAM budget checking ✅ (pending execution)
- [ ] _EVICTION_FREE (2GiB) triggers eviction when virtual free < 2GiB ✅ (pending execution)
- [ ] _EVICTION_TARGET_EXTRA (1GiB) sets target: request + 1GiB ✅ (pending execution)
- [ ] RAM/pagefile pressure monitored (target: reduce from 94-95%) ✅ (pending execution)

### 1.5 Placement Cache
- [ ] _PLACEMENT_CACHE initialized empty ✅ (code verified in umc_placement.py)
- [ ] Cache hit on repeated prompt (same device + within 5s TTL) ✅ (code verified)
- [ ] Cache invalidation on model move ✅ (code verified in _move_model_to_device)
- [ ] Full cache clear on new prompt (_on_new_prompt) ✅ (code verified in _on_new_prompt)

### 1.6 Model Loading Patterns
- [ ] VAE device assignment logged ✅ (pending execution)
- [ ] Text encoder device assignment logged ✅ (pending execution)
- [ ] Intermediate device assignment logged ✅ (pending execution)
- [ ] Get torch device assignment logged ✅ (pending execution)

---
**Instructions for user:** Please execute the Phase 1 PowerShell command and report the results. The checklist will be updated based on your findings.