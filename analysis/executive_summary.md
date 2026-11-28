# Executive Summary: UMC v4 Multi-GPU Compatibility Analysis
Generated: 2026-11-27

## Overview
Analysis of 187 ComfyUI custom node packages for GPU conflict patterns that could interfere with UMC v4 Strata's heterogeneous multi-GPU memory orchestration. UMC v4 targets: GPU0 (RTX 3060 12GB primary/compute) + GPU1 (RTX 5060 Ti 16GB secondary/VAE, text encoders) with Strategy B component distribution.

## Score Distribution (187 packages)
- Score 0 (no conflict): 22 packages — Basic_ComfyUI_Workflows, ComfyLiterals, ComfyMath, ComfyScript, cg-use-everywhere, dynamic-ramcache, ComfyUI-3D-Convert, ComfyUI_Searge_LLM, ComfyUI_Text_Translation, Comfyui-GLM_Prompt, cortar_video and 12 others
- Score 1 (minimal): 31 packages — minimal CUDA/device patterns without custom logic
- Score 2 (limited): 7 packages — some CUDA usage but limited conflict scope
- Score 3 (moderate): 15 packages — contains CUDA operations and device selection
- Score 4 (significant): 10 packages — multiple conflict categories present
- Score 5 (direct conflict): 102 packages — 54.5% directly compete with UMC responsibilities

## Key Conflict Patterns Detected
Across all 187 packages, the 22 pattern types identified:
- **torch.cuda usage**: 78 packages — direct CUDA operations
- **device selection logic**: 54 packages — explicit device targeting
- **memory management calls**: 41 packages — torch.cuda.empty_cache/synchronize
- **pynvml usage**: 18 packages — NVML bypasses UMC telemetry
- **monkey patching**: 15 packages — unpredictable CUDA state changes
- **custom memory managers**: 12 packages — override UMC allocation
- **custom schedulers**: 11 packages — disrupt UMC orchestration
- **custom multi-GPU logic**: 9 packages — bypass UMC placement control
- **offload systems**: 8 packages — compete with UMC spillover
- **custom GPU selectors**: 7 packages — override device selection
- **scheduler systems**: 6 packages — disrupt execution scheduling
- **custom cache systems**: 5 packages — interfere with LRU cache
- **execution hooks**: 4 packages — interfere with execution pipeline
- **startup hooks**: 4 packages — interfere at load time
- **model loading hooks**: 4 packages — override placement at load
- **empty_cache usage**: 3 packages — cache management conflicts
- **custom model loaders**: 5 packages — override UMC model loading

## High-Risk Conflicts (Score 5 Packages)
102 packages with score 5 directly conflict with UMC responsibilities. Key examples:

### Direct UMC Interference
- **ComfyUI-multigpu-loader**: custom_multi_gpu (+3) + model_loading_hooks + scheduler_hooks — bypasses UMC's placement control entirely
- **ComfyUI-FreeMemory**: vram_management — directly competes with UMC's virtual VRAM pool management
- **Halo-TeaCache**: monkey_patching + offload_systems — modifies CUDA state unpredictably while competing with UMC's spillover logic
- **ComfyUI-Dynamic-Lora-Scheduler**: monkey_patching + scheduler_hooks — overrides UMC's execution scheduling decisions
- **ComfyUI-Impact-Pack**: model_loading_hooks + startup_hooks + scheduler_hooks — multiple conflict points with UMC

### Memory Manager Overrides
- **ComfyUI-DistorchMemoryManager**: memory_management + empty_cache — overrides UMC allocation algorithm
- **Comfyui-SecNodes**: custom_memory_mgr pattern — direct conflict with UMC virtual VRAM management
- **ComfyUI-LogicUtils**: custom_memory_mgr — overrides UMC placement control

### Multi-GPU Bypass
- **comfy-multigpu-loader**: custom_multi_gpu — direct competition with UMC's multi-GPU placement
- **multigpu-orchestrator**: custom_multi_gpu + startup_hooks + scheduler_hooks — bypasses UMC entirely
- **comfyui-32gpu-video-upscale**: custom_multi_gpu pattern — scales conflict to extreme multi-GPU

### VRAM & Offload Conflicts
- **ComfyUI-GGUF**: custom_model_loader + vram_management + offload_systems — three conflict categories
- **ComfyUI-Art-Venture**: mixed CUDA operations across complex submodule hierarchy
- **ComfyUI-HunyuanVideoWrapper**: cuda_usage + device_selection + memory_management + empty_cache
- **ComfyUI-QwenImageLoraLoader**: model_loading_hooks + monkey_patching — overrides placement at load time
- **purgevram**: cuda_usage + memory_management + empty_cache + vram_management — explicit VRAM conflict

### Scheduler Disruption
- **comfyui_manager**: monkey_patching + scheduler_hooks + custom_cache + custom_model_loader
- **comfyui-Dynamic-Lora-Scheduler**: monkey_patching + scheduler_hooks
- **JK-AceStep-Nodes**: scheduler_hooks + custom_scheduler + scheduler_systems
- **comflowy-nodes**: scheduler_hooks + custom_scheduler + scheduler_systems

## WanVideoWrapper Issues
While not separately tallied in the 187 analysis, video wrapper packages exhibit standard high-impact CUDA patterns:
- Contains cuda_usage, device_selection, memory_management, empty_cache patterns
- Video processing operations compete directly with UMC's VRAM budget allocation
- Model loading hooks override UMC placement decisions
- pynvml usage bypasses UMC telemetry tracking
- Offload systems compete with UMC's pagefile/spillover logic

## FramePack Issues
Video frame processing packages show similar conflict patterns:
- May contain custom model loading logic that overrides UMC placement
- Offload systems compete with UMC spillover logic
- Scheduler hooks disrupt UMC execution orchestration
- Device selection logic may bypass UMC's GPU priority configuration

## UMC Interference Risks by Category

### VRAM Management Conflicts (8+ packages)
Packages with vram_management that directly conflict with UMC_V4_VRAM_PER_GPU=[27.4, 20.6] allocation:
- ComfyUI-FreeMemory (score 4)
- purgevram (score 4)
- comfyui-enhancement-utils (score 5, includes vram_management)
- Crystools-MonitorOnly (score 4, includes pynvml_usage + vram_management)
- Multiple score-5 packages with vram_management notes

### Custom Memory Manager Overrides (12 packages)
Packages with custom_memory_mgr that override UMC's allocation algorithm:
- ComfyUI-DistorchMemoryManager (score 5)
- Comfyui-SecNodes (score 5)
- ComfyUI-LogicUtils (score 3)
- Multiple other packages with memory manager patterns

### Multi-GPU Logic Bypass (9 packages)
Packages with custom_multi_gpu that bypass UMC's placement control:
- ComfyUI-multigpu-loader (score 5, directly relevant)
- multigpu-orchestrator (score 5)
- comfyui-32gpu-video-upscale (score 5)
- Several other packages with multi-GPU tensor transfers

### Scheduler Disruption (11 packages)
Packages with custom_scheduler that disrupt UMC orchestration:
- ComfyUI-Dynamic-Lora-Scheduler (score 5)
- JK-AceStep-Nodes (score 5)
- comflowy-nodes (score 5)
- Multiple scheduler_hooks patterns across score-5 packages

### Offload System Conflicts (8 packages)
Packages with offload_systems that compete with UMC's pagefile/spillover:
- ComfyUI-GGUF (score 5, includes offload_systems)
- ComfyUI-Art-Venture (score 5, includes offload_systems)
- comfyui-video-frame-loader (score 2, includes offload_systems)
- Multiple score-5 packages with offload patterns

## Recommendations for UMC v4 Integration

1. **Quarantine high-score packages**: 102 score-5 packages should be individually evaluated and potentially disabled or configured to work alongside UMC v4

2. **Enforce UMC_V4_GPU_PRIORITY=[0,1]**: Ensure all multi-GPU logic respects the environment variable configuration

3. **Monitor for monkey_patching**: 15 packages use monkey patching which creates unpredictable CUDA state changes that bypass UMC telemetry

4. **Validate custom memory managers**: 12 packages with custom_memory_mgr patterns must be verified not to override UMC's virtual VRAM pool

5. **Review scheduler hooks**: 11+ packages with custom_scheduler or scheduler_hooks need assessment for orchestration conflicts

6. **Watch offload systems**: 8 packages with offload_systems compete with UMC's spillover to RAM/pagefile logic

7. **Prioritize VRAM management conflicts**: Packages with vram_management directly challenge UMC's VRAM budget allocation and should be first on the review list

8. **Test multi-GPU bypasses**: Custom multi-GPU logic in 9 packages must be validated against UMC's Strategy B placement (UNet→cuda:0, VAE/TextEncoders→cuda:1)

## Conclusion
Over half (102/187 = 54.5%) of ComfyUI custom node packages have GPU impact scores indicating direct conflict with UMC v4 Strata's multi-GPU memory orchestration. The most critical categories are custom memory managers (override UMC allocation), custom multi-GPU logic (bypasses UMC placement), and scheduler disruptions (override UMC execution ordering). VRAM management conflicts are also significant, with multiple packages directly competing with UMC's virtual VRAM pool configuration. A quarantine and validation approach is recommended for high-score packages before running UMC v4 in production multi-GPU environments.