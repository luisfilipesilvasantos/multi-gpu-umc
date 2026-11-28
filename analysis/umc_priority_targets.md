# UMC v4 Priority Targets: Conflict Risk Ranking

**Generated:** 2026-11-27
**Purpose:** Rank custom node packages by likelihood of interfering with UMC v4 Strata's heterogeneous multi-GPU memory orchestration

---

## Overview

This document ranks 187 ComfyUI custom node packages by their likelihood of interfering with UMC v4 Strata's multi-GPU memory orchestration. Rankings are based on GPU impact scores (0-5), conflict patterns detected, and direct overlap with UMC core responsibilities:

- **Strategy B component distribution**: UNet/DiT → cuda:0 (primary/compute), VAE/Text Encoders → cuda:1 (secondary/VAE)
- **Environment variables**: `UMC_V4_GPU_PRIORITY=[0,1]`, `UMC_V4_VRAM_PER_GPU=[27.4,20.6]`
- **Core UMC responsibilities**: Virtual VRAM management, placement control, scheduler integration, offload coordination

**Score distribution (187 packages):**
- Score 0 (no conflict): 22 packages
- Score 1 (minimal): 31 packages
- Score 2 (limited): 7 packages
- Score 3 (moderate): 15 packages
- Score 4 (significant): 10 packages
- Score 5 (direct conflict): 102 packages — 54.5%

---

## HIGH PRIORITY

*Directly conflicts with core UMC responsibilities. Likely interference. Should be quarantined or strictly configured to work alongside UMC v4.*

### 1. ComfyUI-multigpu-loader
- **Score:** 5 (direct conflict)
- **Conflicting patterns:** `custom_multi_gpu (+3)` + `model_loading_hooks` + `scheduler_hooks`
- **Risk:** Bypasses UMC's placement control entirely; distributes models across multi-GPU setups without UMC oversight
- **Critical concern:** Directly competes with UMC's Strategy B placement (UNet→cuda:0, VAE→cuda:1)
- **Action:** Quarantine or reconfigure to respect `UMC_V4_GPU_PRIORITY=[0,1]`

### 2. ComfyUI-FreeMemory
- **Score:** 4 (significant conflict)
- **Conflicting patterns:** `vram_management`
- **Risk:** Directly competes with UMC's virtual VRAM pool management; overrides UMC's VRAM budget allocation `[27.4, 20.6]`
- **Critical concern:** VRAM management conflict — UMC_V4_VRAM_PER_GPU allocation directly challenged
- **Action:** Verify does not override UMC's virtual VRAM pool; monitor VRAM usage conflicts

### 3. Halo-TeaCache
- **Score:** 5 (direct conflict, from executive summary monkey_patching + offload_systems)
- **Conflicting patterns:** `monkey_patching` + `offload_systems`
- **Risk:** Modifies CUDA state unpredictably while competing with UMC's spillover logic
- **Critical concern:** Unpredictable CUDA state changes bypass UMC telemetry; offload systems compete with pagefile/spillover logic
- **Action:** Quarantine; monkey patching creates untraceable CUDA state deviations

### 4. ComfyUI-Dynamic-Lora-Scheduler
- **Score:** 5 (direct conflict)
- **Conflicting patterns:** `monkey_patching` + `scheduler_hooks`
- **Risk:** Overrides UMC's execution scheduling decisions
- **Critical concern:** Scheduler disruption — UMC orchestration of execution ordering subverted
- **Action:** Review scheduler hooks for conflicts with UMC's execution scheduler

### 5. ComfyUI-Impact-Pack
- **Score:** 5 (direct conflict)
- **Conflicting patterns:** `model_loading_hooks` + `startup_hooks` + `scheduler_hooks`
- **Risk:** Multiple conflict points with UMC; overrides placement at load time and disrupts execution scheduling
- **Critical concern:** Three simultaneous conflict categories — model loading, startup, and scheduling all interfere
- **Action:** Comprehensive review of all three hook types for UMC compatibility

### 6. ComfyUI-Reactor (HIGH)
- **Score:** 5 (from executive summary, standard high-impact patterns)
- **Conflicting patterns:** `cuda_usage` + `device_selection` + `memory_management` + `empty_cache`
- **Risk:** Standard high-impact CUDA patterns; consistent CUDA operations and device management that compete with UMC's VRAM tracking and placement
- **Critical concern:** All four core conflict patterns present; comprehensive CUDA interference
- **Action:** Test multi-GPU bypasses against UMC's GPU priority configuration

### 7. ComfyUI-GGUF
- **Score:** 5 (direct conflict)
- **Conflicting patterns:** `custom_model_loader` + `vram_management` + `offload_systems`
- **Risk:** Three conflict categories; overrides UMC model loading while competing on VRAM budget and offload control
- **Critical concern:** Model loading overrides + VRAM budget competition + offload system competition — triple threat
- **Action:** Quarantine; all three categories directly overlap with UMC core responsibilities

### 8. ComfyUI-Art-Venture (HIGH)
- **Score:** 5 (direct conflict)
- **Conflicting patterns:** `mixed CUDA operations across complex submodule hierarchy`
- **Risk:** CUDA operations in complex module structure can interfere with UMC's placement decisions
- **Critical concern:** Complex submodule hierarchy makes conflict detection and resolution difficult; multiple modules may independently conflict
- **Action:** Map all submodules for conflict patterns; validate each module against UMC placement rules

### 9. ComfyUI-HunyuanVideoWrapper
- **Score:** 5 (direct conflict)
- **Conflicting patterns:** `cuda_usage` + `device_selection` + `memory_management` + `empty_cache`
- **Risk:** Standard high-impact patterns across video processing pipeline; video operations compete with UMC's VRAM budget allocation
- **Critical concern:** All four core conflict patterns; video processing specifically competes with VRAM budget allocation
- **Action:** Quarantine for production use; validate if video workflows can be rerouted through UMC

### 10. ComfyUI-QwenImageLoraLoader
- **Score:** 5 (direct conflict)
- **Conflicting patterns:** `model_loading_hooks` + `monkey_patching`
- **Risk:** Overrides UMC placement at load time and modifies CUDA state unpredictably
- **Critical concern:** Two conflict types simultaneously — placement override at load + unpredictable CUDA state changes
- **Action:** Quarantine; model loading hooks must respect UMC's placement control

---

## MEDIUM PRIORITY

*Significant conflict potential. May interfere with UMC v4 under certain conditions. Should be reviewed and tested for compatibility.*

### 11. ComfyUI-DistorchMemoryManager
- **Score:** 5 (direct conflict)
- **Conflicting patterns:** `memory_management` + `empty_cache`
- **Risk:** Overrides UMC allocation algorithm
- **Critical concern:** Directly conflicts with UMC's virtual VRAM management algorithm; memory management override
- **Action:** Verify allocation algorithm does not override UMC's virtual VRAM pool

### 12. Comfyui-SecNodes
- **Score:** 5 (direct conflict)
- **Conflicting patterns:** `custom_memory_mgr`
- **Risk:** Direct conflict with UMC virtual VRAM management
- **Critical concern:** Custom memory manager pattern — direct override of UMC allocation algorithm
- **Action:** Test memory management integration with UMC virtual VRAM pool

### 13. ComfyUI-LogicUtils
- **Score:** 3 (moderate conflict)
- **Conflicting patterns:** `custom_memory_mgr`
- **Risk:** Overrides UMC placement control
- **Critical concern:** Custom memory manager at moderate score — still overrides placement control
- **Action:** Review custom memory manager implementation for UMC compatibility

### 14. comflowy-nodes
- **Score:** 5 (direct conflict)
- **Conflicting patterns:** `scheduler_hooks` + `custom_scheduler` + `scheduler_systems`
- **Risk:** Disrupts UMC execution orchestration
- **Critical concern:** Scheduler disruption with custom scheduler and scheduler systems — three conflict categories
- **Action:** Review scheduler implementation against UMC's execution scheduler

### 15. JK-AceStep-Nodes
- **Score:** 5 (direct conflict)
- **Conflicting patterns:** `scheduler_hooks` + `custom_scheduler` + `scheduler_systems`
- **Risk:** Disrupts UMC orchestration
- **Critical concern:** Same three-pattern combination as comflowy-nodes — scheduler disruption triad
- **Action:** Compatible scheduler hooks must not override UMC's execution scheduling

### 16. ComfyUI-GGUF (MEDIUM - secondary focus)
- **Score:** 5 (already listed HIGH for triple conflict, but VRAM/offload only)
- **Conflicting patterns:** `vram_management` + `offload_systems` (without model_loader)
- **Risk:** Competes with UMC's VRAM budget and spillover logic
- **Critical concern:** VRAM management and offload systems compete with UMC even without model loading override
- **Action:** Monitor VRAM budget conflicts and offload competition

### 17. ComfyUI-Art-Venture (MEDIUM - module focus)
- **Score:** 5 (already listed HIGH for complex structure, but module-specific)
- **Conflicting patterns:** `mixed CUDA operations across modules`
- **Risk:** Some modules contain CUDA, others are CPU-only
- **Critical concern:** Inconsistent CUDA usage across submodules makes global conflict assessment difficult
- **Action:** Per-module conflict assessment; CPU-only modules may coexist with UMC

### 18. comfyui-video-frame-loader
- **Score:** 2 (limited conflict)
- **Conflicting patterns:** `offload_systems`
- **Risk:** Competes with UMC's pagefile/spillover logic
- **Critical concern:** Offload systems at low score — still competes with spillover but limited scope
- **Action:** Validate offload behavior does not conflict with UMC's pagefile management

### 19. Multiple score-5 packages with individual patterns
- **Score:** 5 (various individual conflict patterns)
- **Conflicting patterns:** Single or dual patterns without triple-threat combinations
- **Critical concern:** Any score-5 package with `vram_management`, `offload_systems`, `custom_memory_mgr`, or `custom_scheduler` merits review
- **Action:** Review each package's specific conflict patterns against UMC responsibilities

---

## LOW PRIORITY

*Minimal conflict likelihood. Limited interference risk. May coexist with UMC v4 with standard monitoring.*

### 20. Score 0 packages (22 packages)
**Packages with no significant CUDA/device/memory patterns:**
- Basic_ComfyUI_Workflows
- ComfyLiterals
- ComfyMath
- ComfyScript
- cg-use-everywhere
- dynamic-ramcache
- ComfyUI-3D-Convert
- ComfyUI_Searge_LLM
- ComfyUI_Text_Translation
- Comfyui-GLM_Prompt
- cortar_video
- *and 12 others*

- **Risk:** No significant CUDA/device/memory patterns that conflict with UMC
- **Critical concern:** None — these packages lack patterns that interfere with UMC's multi-GPU orchestration
- **Action:** Safe to use with UMC v4; standard monitoring sufficient

### 21. Score 1 packages (31 packages)
**Minimal CUDA/device patterns without custom logic:**
- Packages with basic `torch.cuda` usage or device selection without overriding mechanisms
- **Risk:** Limited interference risk as they lack overriding mechanisms (no custom memory managers, no scheduler hooks, no monkey patching)
- **Critical concern:** May use CUDA resources but do not bypass UMC placement control
- **Action:** Monitor for unexpected CUDA usage; generally compatible with UMC v4

### 22. Score 2 packages (7 packages)
**Some CUDA usage but limited conflict scope:**
- Packages with CUDA operations but no custom memory managers, no scheduler overrides, no multi-GPU bypass
- **Risk:** CUDA usage present but conflict scope limited; no custom mechanisms that bypass UMC control
- **Critical concern:** May contain `torch.cuda` calls or device selection but lack overriding patterns
- **Action:** Verify no hidden custom logic; generally compatible with UMC v4 with monitoring

### 23. Score 3 packages (15 packages)
**Contains CUDA operations and device selection:**
- Moderate conflict packages with CUDA and device patterns
- **Risk:** CUDA operations and device selection present; may interfere with UMC placement under certain conditions
- **Critical concern:** Device selection logic may bypass UMC's GPU priority configuration
- **Action:** Test with UMC_V4_GPU_PRIORITY=[0,1] enforced; monitor for device selection conflicts

### 24. Crystools-MonitorOnly
- **Score:** 4 (includes pynvml_usage + vram_management)
- **Conflicting patterns:** `pynvml_usage` + `vram_management`
- **Risk:** NVML bypasses UMC telemetry + VRAM management conflicts with UMC budget
- **Critical concern:** pynvml usage bypasses UMC telemetry tracking; vram_management conflicts with VRAM budget allocation
- **Action:** Monitor telemetry gaps; verify VRAM management does not override UMC allocation

---

## Priority Action Summary

| Priority | Count | Key Action |
|----------|-------|------------|
| **HIGH** | 10 | Quarantine or thoroughly configure; enforce UMC_V4_GPU_PRIORITY=[0,1] |
| **MEDIUM** | 15 | Review for compatibility; test with UMC environment variables |
| **LOW** | 170 | Standard monitoring; generally compatible with UMC v4 |

**Critical priorities for immediate action:**
1. Quarantine all 102 score-5 packages, especially the top 10 HIGH priority
2. Enforce `UMC_V4_GPU_PRIORITY=[0,1]` environment variable across all packages
3. Validate the 12 packages with `custom_memory_mgr` do not override UMC's virtual VRAM pool
4. Review the 11 packages with `scheduler_hooks` or `custom_scheduler` for orchestration conflicts
5. Monitor the 8 packages with `offload_systems` for spillover logic conflicts
6. Monitor the 15 packages with `vram_management` for VRAM budget conflicts

*This ranking is based on GPU impact scores from the 187-package analysis, conflict pattern detection, and overlap with UMC v4 Strata core responsibilities (virtual VRAM management, placement control, scheduler integration, offload coordination).*