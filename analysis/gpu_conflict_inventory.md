# GPU Conflict Inventory for UMC Strata
Generated: 2026-11-27 13:40:22
Total packages analyzed: 187

## Summary

### GPU Impact Score Distribution
- Score 0: 22 packages
- Score 1: 31 packages
- Score 2: 7 packages
- Score 3: 15 packages
- Score 4: 10 packages
- Score 5: 102 packages

## Detailed Inventory

### 1. ACE-Step-ComfyUI
- **Folder:** `ACE-Step-ComfyUI`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 0. Basic_ComfyUI_Workflows
- **Folder:** `Basic_ComfyUI_Workflows`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 0. ComfyLiterals
- **Folder:** `ComfyLiterals`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 0. ComfyMath
- **Folder:** `ComfyMath`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. ComfyScript
- **Folder:** `ComfyScript`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has scheduler_hooks; Has custom_model_loader; Has custom_scheduler; Has vram_management

### 0. ComfyUI-3D-Convert
- **Folder:** `ComfyUI-3D-Convert`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. ComfyUI-Art-Venture
- **Folder:** `ComfyUI-Art-Venture`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has model_loading_hooks; Has monkey_patching; Has scheduler_hooks

### 1. ComfyUI-AudioReactor
- **Folder:** `ComfyUI-AudioReactor`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 1. ComfyUI-AudioTools
- **Folder:** `ComfyUI-AudioTools`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 2. ComfyUI-AutoCropFaces
- **Folder:** `ComfyUI-AutoCropFaces`
- **GPU Impact Score:** 2/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage

### 5. ComfyUI-BRIA_AI-RMBG
- **Folder:** `ComfyUI-BRIA_AI-RMBG`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has custom_model_loader

### 0. ComfyUI-Crystools_extend
- **Folder:** `ComfyUI-Crystools_extend`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 3. ComfyUI-DeepExtract
- **Folder:** `ComfyUI-DeepExtract`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has memory_management; Has empty_cache

### 5. ComfyUI-DistorchMemoryManager
- **Folder:** `ComfyUI-DistorchMemoryManager`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 3. ComfyUI-DyPE-Nunchaku
- **Folder:** `ComfyUI-DyPE-Nunchaku`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has scheduler_hooks

### 5. ComfyUI-Dynamic-Lora-Scheduler
- **Folder:** `ComfyUI-Dynamic-Lora-Scheduler`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has monkey_patching; Has scheduler_hooks

### 5. ComfyUI-Easy-Use
- **Folder:** `ComfyUI-Easy-Use`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. ComfyUI-EasyFilePaths
- **Folder:** `ComfyUI-EasyFilePaths`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 2. ComfyUI-FFmpeg
- **Folder:** `ComfyUI-FFmpeg`
- **GPU Impact Score:** 2/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage

### 0. ComfyUI-FLUX2-JSON
- **Folder:** `ComfyUI-FLUX2-JSON`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. ComfyUI-FramePackWrapper
- **Folder:** `ComfyUI-FramePackWrapper`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. ComfyUI-FramePackWrapper_Plus
- **Folder:** `ComfyUI-FramePackWrapper_Plus`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 4. ComfyUI-FreeMemory
- **Folder:** `ComfyUI-FreeMemory`
- **GPU Impact Score:** 4/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has memory_management; Has empty_cache; Has vram_management

### 5. ComfyUI-GGUF
- **Folder:** `ComfyUI-GGUF`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has custom_model_loader; Has vram_management; Has offload_systems

### 5. ComfyUI-GGUF-VLM
- **Folder:** `ComfyUI-GGUF-VLM`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has memory_management; Has empty_cache; Has custom_memory_mgr

### 5. ComfyUI-GPU-Preprocessor-Wrapper
- **Folder:** `ComfyUI-GPU-Preprocessor-Wrapper`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has custom_multi_gpu

### 1. ComfyUI-HunyuanVideoMultiLora
- **Folder:** `ComfyUI-HunyuanVideoMultiLora`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. ComfyUI-HunyuanVideoWrapper
- **Folder:** `ComfyUI-HunyuanVideoWrapper`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. ComfyUI-Image-Saver
- **Folder:** `ComfyUI-Image-Saver`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has scheduler_hooks; Has custom_scheduler; Has scheduler_systems

### 5. ComfyUI-Impact-Pack
- **Folder:** `ComfyUI-Impact-Pack`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has model_loading_hooks; Has startup_hooks; Has scheduler_hooks

### 1. ComfyUI-Impact-Subpack
- **Folder:** `ComfyUI-Impact-Subpack`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. ComfyUI-Inspire-Pack
- **Folder:** `ComfyUI-Inspire-Pack`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has scheduler_hooks; Has custom_cache

### 0. ComfyUI-Jjk-Nodes
- **Folder:** `ComfyUI-Jjk-Nodes`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. ComfyUI-KJNodes
- **Folder:** `ComfyUI-KJNodes`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has model_loading_hooks; Has monkey_patching

### 5. ComfyUI-LatentSyncWrapper
- **Folder:** `ComfyUI-LatentSyncWrapper`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 2. ComfyUI-LivePortraitKJ
- **Folder:** `ComfyUI-LivePortraitKJ`
- **GPU Impact Score:** 2/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection

### 0. ComfyUI-LogicMath
- **Folder:** `ComfyUI-LogicMath`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 3. ComfyUI-LogicUtils
- **Folder:** `ComfyUI-LogicUtils`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has custom_memory_mgr

### 1. ComfyUI-MediaMixer
- **Folder:** `ComfyUI-MediaMixer`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. ComfyUI-MelBandRoFormer
- **Folder:** `ComfyUI-MelBandRoFormer`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has custom_model_loader; Has offload_systems

### 4. ComfyUI-MiniMax-H3-Extend
- **Folder:** `ComfyUI-MiniMax-H3-Extend`
- **GPU Impact Score:** 4/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has monkey_patching; Has scheduler_hooks

### 2. ComfyUI-MiniMax-H3-Ultra-Fast
- **Folder:** `ComfyUI-MiniMax-H3-Ultra-Fast`
- **GPU Impact Score:** 2/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has offload_systems

### 1. ComfyUI-Multiband
- **Folder:** `ComfyUI-Multiband`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. ComfyUI-NunchakuFluxLoraStacker
- **Folder:** `ComfyUI-NunchakuFluxLoraStacker`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 4. ComfyUI-PainterI2VforKJ
- **Folder:** `ComfyUI-PainterI2VforKJ`
- **GPU Impact Score:** 4/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has offload_systems

### 5. ComfyUI-PainterLTXV2
- **Folder:** `ComfyUI-PainterLTXV2`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has scheduler_hooks; Has custom_scheduler; Has scheduler_systems

### 5. ComfyUI-ParallelAnything
- **Folder:** `ComfyUI-ParallelAnything`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. ComfyUI-PiD
- **Folder:** `ComfyUI-PiD`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. ComfyUI-QwenImageLoraLoader
- **Folder:** `ComfyUI-QwenImageLoraLoader`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has model_loading_hooks; Has monkey_patching

### 5. ComfyUI-QwenTTS
- **Folder:** `ComfyUI-QwenTTS`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has model_loading_hooks; Has execution_hooks

### 5. ComfyUI-RT-LTX2-RareTools
- **Folder:** `ComfyUI-RT-LTX2-RareTools`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has memory_management; Has empty_cache; Has monkey_patching

### 1. ComfyUI-RTX-Remix
- **Folder:** `ComfyUI-RTX-Remix`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. ComfyUI-ReActor
- **Folder:** `ComfyUI-ReActor`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 3. ComfyUI-S3-IO
- **Folder:** `ComfyUI-S3-IO`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has vram_management

### 5. ComfyUI-S4Tool-Image
- **Folder:** `ComfyUI-S4Tool-Image`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has scheduler_hooks; Has custom_model_loader

### 5. ComfyUI-SAM2
- **Folder:** `ComfyUI-SAM2`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. ComfyUI-SAM2-Realtime
- **Folder:** `ComfyUI-SAM2-Realtime`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has scheduler_hooks; Has offload_systems

### 1. ComfyUI-SaveAudioMP3
- **Folder:** `ComfyUI-SaveAudioMP3`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. ComfyUI-SeedVR2_VideoUpscaler
- **Folder:** `ComfyUI-SeedVR2_VideoUpscaler`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 3. ComfyUI-Segformer_Ultra_Fast
- **Folder:** `ComfyUI-Segformer_Ultra_Fast`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection

### 1. ComfyUI-SoundFlow
- **Folder:** `ComfyUI-SoundFlow`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. ComfyUI-Stable-Video-Diffusion
- **Folder:** `ComfyUI-Stable-Video-Diffusion`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has scheduler_hooks; Has execution_hooks

### 5. ComfyUI-StableXWrapper
- **Folder:** `ComfyUI-StableXWrapper`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has scheduler_hooks; Has custom_scheduler; Has offload_systems

### 5. ComfyUI-TBG-SAM3
- **Folder:** `ComfyUI-TBG-SAM3`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 0. ComfyUI-Text-Translation
- **Folder:** `ComfyUI-Text-Translation`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. ComfyUI-TiledDiffusion
- **Folder:** `ComfyUI-TiledDiffusion`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has model_loading_hooks; Has monkey_patching

### 0. ComfyUI-Translator
- **Folder:** `ComfyUI-Translator`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. ComfyUI-Upscale-CUDAspeed
- **Folder:** `ComfyUI-Upscale-CUDAspeed`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 3. ComfyUI-Video-Frame-Extractor
- **Folder:** `ComfyUI-Video-Frame-Extractor`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has custom_memory_mgr

### 3. ComfyUI-Wan22-GGUF-Storyboard
- **Folder:** `ComfyUI-Wan22-GGUF-Storyboard`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has vram_management

### 5. ComfyUI-WanAnimatePreprocess
- **Folder:** `ComfyUI-WanAnimatePreprocess`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has custom_model_loader; Has offload_systems

### 4. ComfyUI-WanStartEndFramesNative
- **Folder:** `ComfyUI-WanStartEndFramesNative`
- **GPU Impact Score:** 4/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has offload_systems

### 5. ComfyUI-WanVideoWrapper
- **Folder:** `ComfyUI-WanVideoWrapper`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has pynvml_usage; Has model_loading_hooks

### 3. ComfyUI-YOLO
- **Folder:** `ComfyUI-YOLO`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has custom_model_loader

### 4. ComfyUI-llama-cpp
- **Folder:** `ComfyUI-llama-cpp`
- **GPU Impact Score:** 4/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has custom_model_loader

### 5. ComfyUI-llama-cpp_vlm
- **Folder:** `ComfyUI-llama-cpp_vlm`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has custom_model_loader; Has vram_management; Has offload_systems

### 3. ComfyUI-load-lora-from-url
- **Folder:** `ComfyUI-load-lora-from-url`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has custom_model_loader

### 4. ComfyUI-mem-safe-wrapper
- **Folder:** `ComfyUI-mem-safe-wrapper`
- **GPU Impact Score:** 4/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has offload_systems

### 0. ComfyUI-mxToolkit
- **Folder:** `ComfyUI-mxToolkit`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. ComfyUI-nunchaku
- **Folder:** `ComfyUI-nunchaku`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 1. ComfyUI_ADV_CLIP_emb
- **Folder:** `ComfyUI_ADV_CLIP_emb`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 1. ComfyUI_AdvancedRefluxControl
- **Folder:** `ComfyUI_AdvancedRefluxControl`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. ComfyUI_Comfyroll_CustomNodes
- **Folder:** `ComfyUI_Comfyroll_CustomNodes`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has monkey_patching; Has scheduler_hooks; Has custom_model_loader

### 1. ComfyUI_Custom_Switch
- **Folder:** `ComfyUI_Custom_Switch`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. ComfyUI_IPAdapter_plus
- **Folder:** `ComfyUI_IPAdapter_plus`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 1. ComfyUI_Ib_CustomNodes
- **Folder:** `ComfyUI_Ib_CustomNodes`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. ComfyUI_JPS-Nodes
- **Folder:** `ComfyUI_JPS-Nodes`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has scheduler_hooks; Has custom_scheduler; Has scheduler_systems

### 5. ComfyUI_LatentSync
- **Folder:** `ComfyUI_LatentSync`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has scheduler_hooks; Has execution_hooks

### 1. ComfyUI_MusicTools
- **Folder:** `ComfyUI_MusicTools`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. ComfyUI_Noise
- **Folder:** `ComfyUI_Noise`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has model_loading_hooks; Has scheduler_hooks; Has custom_scheduler

### 5. ComfyUI_RH_FramePack
- **Folder:** `ComfyUI_RH_FramePack`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. ComfyUI_RH_RVC
- **Folder:** `ComfyUI_RH_RVC`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 0. ComfyUI_Searge_LLM
- **Folder:** `ComfyUI_Searge_LLM`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. ComfyUI_Sonic
- **Folder:** `ComfyUI_Sonic`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. ComfyUI_SparkTTS
- **Folder:** `ComfyUI_SparkTTS`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 0. ComfyUI_Text_Translation
- **Folder:** `ComfyUI_Text_Translation`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. ComfyUI_WanVideoWrapper
- **Folder:** `ComfyUI_WanVideoWrapper`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has pynvml_usage; Has model_loading_hooks

### 0. Comfyui-GLM_Prompt
- **Folder:** `Comfyui-GLM_Prompt`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. Comfyui-SecNodes
- **Folder:** `Comfyui-SecNodes`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 3. Comfyui_Object_Detect_QWen_VL
- **Folder:** `Comfyui_Object_Detect_QWen_VL`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection

### 5. Comfyui_turbodiffusion
- **Folder:** `Comfyui_turbodiffusion`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 4. Crystools-MonitorOnly
- **Folder:** `Crystools-MonitorOnly`
- **GPU Impact Score:** 4/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has pynvml_usage; Has vram_management

### 5. Ditto
- **Folder:** `Ditto`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 4. Halo-TeaCache
- **Folder:** `Halo-TeaCache`
- **GPU Impact Score:** 4/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has monkey_patching; Has offload_systems

### 5. JK-AceStep-Nodes
- **Folder:** `JK-AceStep-Nodes`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has scheduler_hooks; Has custom_scheduler; Has scheduler_systems

### 5. JoyVASA
- **Folder:** `JoyVASA`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has monkey_patching; Has startup_hooks

### 5. LTX-Video
- **Folder:** `LTX-Video`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. SeargeSDXL
- **Folder:** `SeargeSDXL`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 3. WhatDreamsCost-ComfyUI
- **Folder:** `WhatDreamsCost-ComfyUI`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has scheduler_hooks

### 5. ace-step
- **Folder:** `ace-step`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 1. batch_comfyui
- **Folder:** `batch_comfyui`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has vram_management

### 1. caching_to_not_waste
- **Folder:** `caching_to_not_waste`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 1. canvas_tab
- **Folder:** `canvas_tab`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 0. cg-use-everywhere
- **Folder:** `cg-use-everywhere`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 2. civitai_comfy_nodes
- **Folder:** `civitai_comfy_nodes`
- **GPU Impact Score:** 2/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has custom_model_loader

### 5. comflowy-nodes
- **Folder:** `comflowy-nodes`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has scheduler_hooks; Has custom_scheduler; Has scheduler_systems

### 1. comfy-audio-duration
- **Folder:** `comfy-audio-duration`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. comfy-gimm-vfi
- **Folder:** `comfy-gimm-vfi`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has scheduler_hooks; Has custom_scheduler

### 5. comfy-image-saver
- **Folder:** `comfy-image-saver`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has scheduler_hooks; Has custom_scheduler; Has scheduler_systems

### 1. comfy-latent-nodes
- **Folder:** `comfy-latent-nodes`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. comfy-mtb
- **Folder:** `comfy-mtb`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. comfy-multigpu-loader
- **Folder:** `comfy-multigpu-loader`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has model_loading_hooks; Has scheduler_hooks

### 5. comfy_mtb
- **Folder:** `comfy_mtb`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. comfyui-32gpu-video-upscale
- **Folder:** `comfyui-32gpu-video-upscale`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 1. comfyui-audio-processing
- **Folder:** `comfyui-audio-processing`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. comfyui-batchclear-dockr
- **Folder:** `comfyui-batchclear-dockr`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has memory_management; Has empty_cache; Has vram_management

### 3. comfyui-charactersheet-quadview
- **Folder:** `comfyui-charactersheet-quadview`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has custom_model_loader

### 0. comfyui-crystools-save
- **Folder:** `comfyui-crystools-save`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 1. comfyui-custom-scripts
- **Folder:** `comfyui-custom-scripts`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. comfyui-depthcrafter-nodes
- **Folder:** `comfyui-depthcrafter-nodes`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 1. comfyui-easy-sam3-tools
- **Folder:** `comfyui-easy-sam3-tools`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. comfyui-enhancement-utils
- **Folder:** `comfyui-enhancement-utils`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has pynvml_usage; Has custom_multi_gpu; Has vram_management

### 5. comfyui-frame-interpolation
- **Folder:** `comfyui-frame-interpolation`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has scheduler_hooks; Has custom_scheduler

### 1. comfyui-get-last-frame
- **Folder:** `comfyui-get-last-frame`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. comfyui-gguf-loader
- **Folder:** `comfyui-gguf-loader`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has model_loading_hooks; Has scheduler_hooks; Has custom_model_loader

### 0. comfyui-int-and-float
- **Folder:** `comfyui-int-and-float`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. comfyui-ipadapter
- **Folder:** `comfyui-ipadapter`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. comfyui-kaola-ace-step
- **Folder:** `comfyui-kaola-ace-step`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. comfyui-kraken-tools
- **Folder:** `comfyui-kraken-tools`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has memory_management; Has empty_cache; Has scheduler_hooks

### 0. comfyui-logic
- **Folder:** `comfyui-logic`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 1. comfyui-logic-nodes
- **Folder:** `comfyui-logic-nodes`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. comfyui-ltx2-efficient
- **Folder:** `comfyui-ltx2-efficient`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. comfyui-manager
- **Folder:** `comfyui-manager`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has monkey_patching; Has scheduler_hooks; Has custom_cache; Has custom_model_loader

### 1. comfyui-ollama-describer
- **Folder:** `comfyui-ollama-describer`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has vram_management

### 0. comfyui-overlay-media
- **Folder:** `comfyui-overlay-media`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. comfyui-rmbg
- **Folder:** `comfyui-rmbg`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. comfyui-segment-anything-2
- **Folder:** `comfyui-segment-anything-2`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has scheduler_hooks; Has offload_systems

### 5. comfyui-simple-batch
- **Folder:** `comfyui-simple-batch`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has memory_management; Has empty_cache; Has model_loading_hooks

### 5. comfyui-supir
- **Folder:** `comfyui-supir`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 3. comfyui-various
- **Folder:** `comfyui-various`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has offload_systems

### 2. comfyui-video-frame-loader
- **Folder:** `comfyui-video-frame-loader`
- **GPU Impact Score:** 2/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has vram_management

### 3. comfyui-videohelpersuite
- **Folder:** `comfyui-videohelpersuite`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has vram_management

### 5. comfyui_controlnet_aux
- **Folder:** `comfyui_controlnet_aux`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. comfyui_essentials
- **Folder:** `comfyui_essentials`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. comfyui_layerstyle
- **Folder:** `comfyui_layerstyle`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 0. comfyui_model_installer
- **Folder:** `comfyui_model_installer`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. comfyui_patches_ll
- **Folder:** `comfyui_patches_ll`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has scheduler_hooks; Has offload_systems

### 5. comfyui_pulid_flux_ll
- **Folder:** `comfyui_pulid_flux_ll`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has model_loading_hooks; Has scheduler_hooks

### 5. comfyui_sam3
- **Folder:** `comfyui_sam3`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. comfyui_segment_anything
- **Folder:** `comfyui_segment_anything`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has custom_model_loader

### 5. comfyui_segment_anything_plus
- **Folder:** `comfyui_segment_anything_plus`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has custom_model_loader

### 5. comfyui_tinyterranodes
- **Folder:** `comfyui_tinyterranodes`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has scheduler_hooks; Has custom_model_loader; Has custom_scheduler; Has scheduler_systems

### 2. comfyui_ttp_toolset
- **Folder:** `comfyui_ttp_toolset`
- **GPU Impact Score:** 2/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has scheduler_hooks

### 5. comfyui_ultimatesdupscale
- **Folder:** `comfyui_ultimatesdupscale`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has monkey_patching; Has scheduler_hooks; Has custom_model_loader

### 5. comfyui_yvann-nodes
- **Folder:** `comfyui_yvann-nodes`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has scheduler_hooks; Has custom_scheduler

### 0. cortar_video
- **Folder:** `cortar_video`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 4. demeter
- **Folder:** `demeter`
- **GPU Impact Score:** 4/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has model_loading_hooks; Has scheduler_hooks; Has execution_hooks

### 0. dynamic-ramcache
- **Folder:** `dynamic-ramcache`
- **GPU Impact Score:** 0/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 

### 5. facerestore_cf
- **Folder:** `facerestore_cf`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. fs_sdist
- **Folder:** `fs_sdist`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 1. image_resize_comfyui
- **Folder:** `image_resize_comfyui`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. kaytool
- **Folder:** `kaytool`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. multigpu-orchestrator
- **Folder:** `multigpu-orchestrator`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has startup_hooks; Has scheduler_hooks; Has custom_multi_gpu

### 1. omniavatar
- **Folder:** `omniavatar`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 4. purgevram
- **Folder:** `purgevram`
- **GPU Impact Score:** 4/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has memory_management; Has empty_cache; Has vram_management

### 5. raylight
- **Folder:** `raylight`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 1. seedance_2_Comfy_UI_Node-sjinn_Api-
- **Folder:** `seedance_2_Comfy_UI_Node-sjinn_Api-`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. segmentanything3
- **Folder:** `segmentanything3`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has custom_model_loader

### 1. tk_comfyui_img2mask
- **Folder:** `tk_comfyui_img2mask`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. u5_VramFREE
- **Folder:** `u5_VramFREE`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has memory_management; Has empty_cache; Has model_loading_hooks

### 3. universal-model-loader
- **Folder:** `universal-model-loader`
- **GPU Impact Score:** 3/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has custom_model_loader

### 1. vertex-ai-comfyui-nodes
- **Folder:** `vertex-ai-comfyui-nodes`
- **GPU Impact Score:** 1/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports

### 5. wan-video-extender
- **Folder:** `wan-video-extender`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. was-node-suite-comfyui
- **Folder:** `was-node-suite-comfyui`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has model_loading_hooks; Has scheduler_hooks

### 5. wlsh_nodes
- **Folder:** `wlsh_nodes`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has device_selection; Has scheduler_hooks; Has custom_model_loader; Has custom_scheduler

### 5. x-flux-comfyui
- **Folder:** `x-flux-comfyui`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache

### 5. zsq_prompt
- **Folder:** `zsq_prompt`
- **GPU Impact Score:** 5/5
- **torch_imports:** 
- **torch.cuda usage:** 
- **device selection logic:** 
- **memory management calls:** 
- **empty_cache usage:** 
- **scheduler hooks:** 
- **custom schedulers:** 
- **scheduler systems:** 
- **Notes:** Has torch_imports; Has cuda_usage; Has device_selection; Has memory_management; Has empty_cache
