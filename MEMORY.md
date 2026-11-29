umc-v4-architecture: Modular UMC v4 multi-GPU architecture with DLPack guard and execution hook fixes
- Log directory priority fix (UMC_V4_LOG_DIR env var first, then frozen mode, then normal mode)
- sys.__stdout__.write() to bypass LogInterceptor and avoid recursion with comfyui_manager
- _ORIGINAL_EXECUTE captured at module load time before other hooks can modify execution.execute
- _umc_patched idempotent flag prevents re-patching and conflicts with other hooks (e.g., comfyui-enhancement-utils)
- _hooked_execute uses inspect.signature binding by parameter name instead of hardcoded positional indices — survives ComfyUI version changes (0.34 → 0.46.0 added asset_manager)
- Recursive walk_inputs replaced with iterative stack-based version to prevent RecursionError on circular node graphs
- _patch_dlpack_device_guard() monkeypatches torch.Tensor.__dlpack__ to prevent BufferError when exporting tensors across GPU boundaries
- Symmetric uninstall(): restores both execution.execute and original torch.Tensor.__dlpack__