# UMC v4 GPU Mapping Report

Generated: 2026-11-27

## Overview

This document maps all GPU-related code in UMC v4, showing file locations, functions, GPU responsibilities, and dependencies.

---

## GPU Discovery & Inventory

### gpu_discovery.py

| File | Function | Line Number | GPU Responsibility | Dependencies | Called By | Calls |
|------|----------|-------------|-------------------|--------------|-----------|-------|
| gpu_discovery.py | `GPUDiscovery.__init__()` | 60-65 | NVML initialization | pynvml | - | `pynvml.nvmlInit()` |
| gpu_discovery.py | `_init_nvml()` | 67-75 | NVML setup | pynvml | `__init__` | `pynvml.nvmlInit()` |
| gpu_discovery.py | `discover_all()` | 77-92 | Device enumeration | torch.cuda | - | `torch.cuda.device_count()` |
| gpu_discovery.py | `_discover_device()` | 94-123 | Single GPU discovery | torch.cuda, pynvml | `discover_all()` | `torch.cuda.get_device_name()`, `torch.cuda.get_device_properties()`, `torch.cuda.mem_get_info()`, `pynvml.nvmlDeviceGetHandleByIndex()`, `pynvml.nvmlDeviceGetMemoryInfo()`, `pynvml.nvmlDeviceGetPciInfo()`, `pynvml.nvmlDeviceGetClockInfo()` |
| gpu_discovery.py | `_enrich_with_nvml()` | 125-153 | NVML enrichment | pynvml | `_discover_device()` | `pynvml.nvmlDeviceGetUUID()`, `pynvml.nvmlDeviceGetMemoryInfo()`, `pynvml.nvmlDeviceGetPciInfo()`, `pynvml.nvmlDeviceGetClockInfo()` |
| gpu_discovery.py | `get_gpu_inventory()` | 194-197 | Convenience function | - | - | `GPUDiscovery.discover_all()` |
| gpu_discovery.py | `print_gpu_inventory()` | 200-213 | Debug printing | - | - | - |

### Dataclass: GPUInventory

| Field | Type | Description |
|-------|------|-------------|
| `index` | int | CUDA device index |
| `name` | str | Device name |
| `uuid` | str | Device UUID |
| `total_vram_bytes` | int | Total VRAM in bytes |
| `free_vram_bytes` | int | Free VRAM in bytes |
| `reserved_vram_bytes` | int | Reserved VRAM |
| `compute_major` | int | Compute capability major |
| `compute_minor` | int | Compute capability minor |
| `pcie_gen` | int | PCIe generation |
| `pcie_bandwidth_gbps` | float | PCIe bandwidth |
| `memory_clock_mhz` | int | Memory clock |

---

## Memory Management & VRAM Operations

### umc_bridge_v3.py

| File | Function | Line Number | GPU Responsibility | Dependencies | Called By | Calls |
|------|----------|-------------|-------------------|--------------|-----------|-------|
| umc_bridge_v3.py | `UMCBridgeV3.__init__()` | 17-30 | Bridge initialization | pynvml | - | `pynvml.nvmlInit()` |
| umc_bridge_v3.py | `physical_free()` | 119-143 | Physical VRAM query | pynvml | Multiple | `pynvml.nvmlDeviceGetHandleByIndex()`, `pynvml.nvmlDeviceGetMemoryInfo()` |
| umc_bridge_v3.py | `physical_total()` | 146-161 | Physical VRAM total | pynvml | - | `pynvml.nvmlDeviceGetHandleByIndex()`, `pynvml.nvmlDeviceGetMemoryInfo()` |
| umc_bridge_v3.py | `virtual_view()` | 164-195 | Virtual VRAM pool | ctypes, CUDA | Multiple | Native DLL calls |
| umc_bridge_v3.py | `install()` | 270-310 | Allocator installation | torch.cuda.memory | _do_install() | `torch.cuda.memory.CUDAPluggableAllocator()`, `torch.cuda.memory.change_current_allocator()` |
| umc_bridge_v3.py | `_fake_mem_get_info()` | 345-365 | Virtualized mem info | - | - | - |
| umc_bridge_v3.py | `_setup_fake_memory_functions()` | 378-395 | Memory function override | torch.cuda | install() | Sets `torch.cuda.mem_get_info`, `torch.cuda.memory_allocated`, `torch.cuda.max_memory_allocated`, `torch.cuda.memory_reserved`, `torch.cuda.max_memory_reserved` |

### umc_placement.py

| File | Function | Line Number | GPU Responsibility | Dependencies | Called By | Calls |
|------|----------|-------------|-------------------|--------------|-----------|-------|
| umc_placement.py | `_free_vram()` | 1200-1251 | Free VRAM query per device | umc_bridge_v3, pynvml, torch.cuda | `_pick_gpu_for_model()`, `_init_multi_gpu()`, `main()`, `_check_placement_cache()` | `virtual_view()`, `pynvml.nvmlInit()`, `pynvml.nvmlDeviceGetCount()`, `pynvml.nvmlDeviceGetHandleByIndex()`, `pynvml.nvmlDeviceGetMemoryInfo()`, `torch.cuda.mem_get_info()`, `torch.cuda.device()` |
| uma_placement.py | `_get_physical_vram()` | 1057-1094 | Physical VRAM via pynvml | pynvml, torch.cuda | `_init_multi_gpu()`, `_on_new_prompt()`, `main()` | `pynvml.nvmlInit()`, `pynvml.nvmlDeviceGetCount()`, `pynvml.nvmlDeviceGetHandleByIndex()`, `pynvml.nvmlDeviceGetMemoryInfo()`, `torch.cuda.mem_get_info()` |
| umc_placement.py | `_evict_if_needed()` | 941-1024 | Eviction under pressure | umc_bridge_v3, mm, umc_heat | `_wrap_free()` | `virtual_view()`, `physical_free()`, `soft_empty_cache()` |
| umc_placement.py | `_move_model_to_device()` | 492-565 | Model device transfer | torch, patcher | `_try_move_cold_to_next_gpu()`, `_wrap_load()` | `torch.cuda.device()`, `patcher.model.to()`, `patcher.register_load_device()` |

---

## Device Selection Functions (Patched)

### umc_placement.py - Patched Functions

| File | Function | Line Number | GPU Responsibility | Dependencies | Called By | Calls |
|------|----------|-------------|-------------------|--------------|-----------|-------|
| umc_placement.py | `_pick_gpu_for_model()` | 76-220 | GPU selection per model type | _free_vram(), _init_multi_gpu(), torch | `_patched_get_torch_device()`, `_patched_vae_device()`, `_patched_text_encoder_device()`, `_patched_intermediate_device()`, `_try_move_cold_to_next_gpu()` | `_free_vram()`, `_get_physical_vram()`, `torch.cuda.device()` |
| umc_placement.py | `_patch_device_selection()` | 223-444 | Install device patches | mm | - | Creates patches for ComfyUI device functions |
| umc_placement.py | `_unpatch_device_selection()` | 446-490 | Remove device patches | mm | `uninstall()` | Restores original functions |
| umc_placement.py | `_patched_get_torch_device()` | 293-329 | Select primary compute GPU | `get_torch_device()` | - | `_pick_gpu_for_model()`, `_ORIG_GET_TORCH_DEVICE()` |
| umc_placement.py | `_patched_vae_device()` | 331-355 | Select VAE GPU | `vae_device()` | - | `_pick_gpu_for_model()`, `_ORIG_VAE_DEVICE()` |
| umc_placement.py | `_patched_text_encoder_device()` | 367-385 | Select text encoder GPU | `text_encoder_device()` | - | `_pick_gpu_for_model()`, `_ORIG_TEXT_ENCODER_DEVICE()` |
| umc_placement.py | `_patched_vae_offload_device()` | 357-365 | VAE offload target | `vae_offload_device()` | - | `_ORIG_VAE_OFFLOAD_DEVICE()` |
| umc_placement.py | `_patched_text_encoder_offload_device()` | 387-393 | Text encoder offload target | `text_encoder_offload_device()` | - | `_ORIG_TEXT_ENCODER_OFFLOAD_DEVICE()` |
| umc_placement.py | `_patched_text_encoder_initial_device()` | 395-403 | Text encoder initial device | `text_encoder_initial_device()` | - | `_ORIG_TEXT_ENCODER_INITIAL_DEVICE()` |
| umc_placement.py | `_patched_intermediate_device()` | 405-424 | Intermediate computation GPU | `intermediate_device()` | - | `_pick_gpu_for_model()`, `_ORIG_INTERMEDIATE_DEVICE()` |

---

## Model Loading & Execution Hooks

### umc_placement.py

| File | Function | Line Number | GPU Responsibility | Dependencies | Called By | Calls |
|------|----------|-------------|-------------------|--------------|-----------|-------|
| umc_placement.py | `_wrap_load()` | 906-938 | Load tracking | mm | `_do_install()` | `mm.load_models_gpu()` original |
| umc_placement.py | `_wrap_free()` | 1027-1048 | Free tracking + eviction | mm | `_do_install()` | `mm.free_memory()` original, `_evict_if_needed()` |
| umc_placement.py | `_hooked_execute()` | 745-783 | Execute hook | execution | `_do_install()` | `_orig_execute()`, `_prefetch_now()`, `_on_new_prompt()` |
| umc_placement.py | `_prefetch_now()` | 786-831 | Prefetch models | mm, execution | `_hooked_execute()` | `mm.load_models_gpu()`, `umc_heat.note_use()` |
| umc_placement.py | `_collect_patchers()` | 834-873 | Collect ModelPatchers | - | `_prefetch_now()` | - |
| umc_placement.py | `_on_new_prompt()` | 876-903 | New prompt handling | umc_bridge_v3, umc_heat, umc_integrity | `_hooked_execute()` | `umc_bridge_v3.physical_free()`, `umc_heat.epoch()`, `umc_integrity.verify_epoch()` |

---

## GPU Priority Configuration

### start_umc_v4.py

| File | Function | Line Number | GPU Responsibility | Dependencies | Called By | Calls |
|------|----------|-------------|-------------------|--------------|-----------|-------|
| start_umc_v4.py | `main()` | Various | Parse CLI args, set env vars | torch.cuda | - | `torch.cuda.device_count()`, `torch.cuda.get_device_name()`, `torch.cuda.get_device_properties()` |
| start_umc_v4.py | Arg: `--aimdo-force` | 60-61 | Override AIMDO | - | CLI | Sets `UMC_V4_FORCE_DEVICE_PLACEMENT=1` |

### Environment Variables Set

| Variable | Purpose | Format |
|----------|---------|--------|
| `UMC_V4_MULTI_GPU` | Enable multi-GPU mode | "0" or "1" |
| `UMC_V4_GPU_PRIORITY` | GPU priority list | JSON array `[primary_idx, secondary_idx]` |
| `UMC_V4_VRAM_PER_GPU` | Per-GPU VRAM budgets | JSON array in GB |
| `UMC_V4_FORCE_DEVICE_PLACEMENT` | Override AIMDO | "0" or "1" |
| `UMC_V4_RAM_GB` | RAM spillover budget | Float in GB |
| `UMC_V4_PAGEFILE_GB` | Pagefile spillover budget | Float in GB |
| `UMC_V4_PREFETCH` | Enable prefetch | "0" or "1" |
| `UMC_V4_DEBUG_GPU_PLACEMENT` | Debug VRAM logging | "0" or "1" |
| `UMC_V4_HEAT_POLICY` | Heat-based eviction | "0" or "1" |

---

## Heat Profiling

### umc_heat.py

| File | Function | Line Number | GPU Responsibility | Dependencies | Called By | Calls |
|------|----------|-------------|-------------------|--------------|-----------|-------|
| umc_heat.py | `heat_of()` | 25-57 | Calculate model heat score | - | Multiple | - |
| umc_heat.py | `note_use()` | 60-70 | Record model usage | - | `_wrap_load()` |
| umc_heat.py | Global: `MARGEM` | 17 | Heat margin constant | - | `heat_of()` |

---

## Integrity Verification

### umc_integrity.py

| File | Function | Line Number | GPU Responsibility | Dependencies | Called By | Calls |
|------|----------|-------------|-------------------|--------------|-----------|-------|
| umc_integrity.py | `verify_epoch()` | 90-118 | Epoch verification | - | `_on_new_prompt()` | - |
| umc_integrity.py | `verify_model_integrity()` | 121-183 | Model checkpoint verification | torch.cuda | `verify_epoch()` | `torch.cuda.synchronize()` |
| umc_integrity.py | `model_is_loaded_correctly()` | 186-219 | Load verification | mm, pynvml | `verify_model_integrity()` | `mm.get_torch_device()`, `pynvml` |
| umc_integrity.py | `soft_empty_cache()` | 222-237 | Cache clearing | - | - | `torch.cuda.empty_cache()` |

---

## Diagnostic Tools

### umc_diag.py

| File | Function | Line Number | GPU Responsibility | Dependencies | Called By | Calls |
|------|----------|-------------|-------------------|--------------|-----------|-------|
| umc_diag.py | `diagnose_multi_gpu()` | 1-75 | Multi-GPU diagnosis | - | - | - |
| umc_diag.py | `check_vram_fragmentation()` | 78-120 | VRAM fragmentation check | pynvml | `diagnose_multi_gpu()` | `pynvml.nvmlDeviceGetHandleByIndex()`, `pynvml.nvmlDeviceGetMemoryInfo()` |
| umc_diag.py | `report_gpu_status()` | 123-155 | GPU status report | torch.cuda | - | `torch.cuda.device_count()`, `torch.cuda.get_device_properties()`, `torch.cuda.mem_get_info()` |

---

## Strategy B - Component Distribution

The following mapping shows which GPU each component type should prefer per UMC v4 Strategy B:

| Model Type | GPU Preference | Reason | Function |
|------------|---------------|--------|----------|
| UNet | cuda:0 (PRIMARY) | Compute-intensive | `_patched_get_torch_device()` |
| DiT | cuda:0 (PRIMARY) | Compute-intensive | `_patched_get_torch_device()` |
| VAE | cuda:1 (SECONDARY) | Large VRAM, less compute | `_patched_vae_device()` |
| Text Encoder (CLIP) | cuda:1 | Large VRAM needed | `_patched_text_encoder_device()` |
| Text Encoder (T5) | cuda:1 | Large VRAM needed | `_patched_text_encoder_device()` |
| ControlNet | cuda:0 or cuda:1 | Depends on VRAM | `_pick_gpu_for_model()` |
| LoRA adapters | Same as base model | Must be on same device | `_move_model_to_device()` |

---

## Key CUDA/torch.cuda Operations Summary

```
torch.cuda.device_count()
torch.cuda.get_device_name(idx)
torch.cuda.get_device_properties(idx)
torch.cuda.mem_get_info(idx)
torch.cuda.synchronize()
torch.cuda.empty_cache()
torch.cuda.memory_allocated()
torch.cuda.max_memory_allocated()
torch.cuda.memory_reserved()
torch.cuda.max_memory_reserved()
torch.cuda.device(idx) - context manager
torch.cuda.memory.CUDAPluggableAllocator()
torch.cuda.memory.change_current_allocator()
```

---

## NVML Integration Points

```
pynvml.nvmlInit()
pynvml.nvmlDeviceGetHandleByIndex(idx)
pynvml.nvmlDeviceGetMemoryInfo(handle)
pynvml.nvmlDeviceGetUUID(handle)
pynvml.nvmlDeviceGetPciInfo(handle)
pynvml.nvmlDeviceGetClockInfo(handle, NVML_CLOCK_COMPUTE)
```

---

## Memory Functions Usage

| Function | File | Purpose |
|----------|------|---------|
| `torch.cuda.mem_get_info()` | gpu_discovery.py, umc_placement.py | Get free/total VRAM |
| `torch.cuda.device_count()` | Multiple | Enumerate GPUs |
| `torch.cuda.get_device_name()` | Multiple | Get GPU name |
| `torch.cuda.get_device_properties()` | Multiple | Get VRAM, compute cap |
| `torch.cuda.synchronize()` | umc_integrity.py | Wait for async ops |
| `torch.cuda.empty_cache()` | umc_integrity.py | Clear cache after eviction |
| `memory.CUDAPluggableAllocator()` | umc_bridge_v3.py | Install virtual allocator |
| `patcher.model.to(device)` | umc_placement.py | Move model to device |

---

## Missing Components (Not Yet Implemented)

| Component | Required For | Status |
|-----------|--------------|--------|
| transfer_manager.py | GPU↔GPU transfers | Not created |
| migration_engine.py | Intelligent migration | Not created |
| scheduler.py | Explicit scheduling logic | Not created |
| telemetry.py | Metrics collection | Not created |
| gpu_monitor.py | Real-time monitoring | Not created |
| Memory offloading (RAM<->GPU) | Virtual VRAM spillover | Partial (model.load(), model.to()) |