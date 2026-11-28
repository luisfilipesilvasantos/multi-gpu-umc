#!/usr/bin/env python
"""Test de diagnóstico multi-GPU - verificação de device selection.

Este script testa se as funções de device selection estão a funcionar
corretamente com a multi-GPU habilitada.

Uso: .\python_embeded\python.exe test_multigpu_diagnosis.py
"""

import os
import sys
import json
import torch

# Add src directory to path for module imports
src_dir = os.path.dirname(os.path.abspath(__file__))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# Also add ComfyUI directory for comfy module
comfy_dir = os.path.join(src_dir, '..', 'ComfyUI')
if os.path.exists(comfy_dir) and comfy_dir not in sys.path:
    sys.path.insert(0, comfy_dir)

print("=" * 60)
print("DIAGNÓSTICO MULTI-GPU UMC v4")
print("=" * 60)

# 1. Verificar GPUs disponíveis
print("\n[1] DETECÇÃO DE GPUS")
print("-" * 40)
device_count = torch.cuda.device_count()
print(f"Device count: {device_count}")

for i in range(device_count):
    name = torch.cuda.get_device_name(i)
    props = torch.cuda.get_device_properties(i)
    total_gb = props.total_memory / (1024**3)
    free, total = torch.cuda.mem_get_info(i) if device_count > 0 else (0, 0)
    free_gb = free / (1024**3)
    used_pct = (total - free) / total * 100 if total > 0 else 0
    print(f"  cuda:{i} = {name}")
    print(f"         Total: {total_gb:.2f} GB, Free: {free_gb:.2f} GB, Used: {used_pct:.1f}%")

# 2. Verificar variáveis de ambiente UMC
print("\n[2] VARIÁVEIS DE AMBIENTE UMC")
print("-" * 40)
gpu_priority_str = os.environ.get("UMC_V4_GPU_PRIORITY", "NOT SET")
vram_str = os.environ.get("UMC_V4_VRAM_PER_GPU", "NOT SET")
multi_gpu_str = os.environ.get("UMC_V4_MULTI_GPU", "NOT SET")
force_place_str = os.environ.get("UMC_V4_FORCE_DEVICE_PLACEMENT", "NOT SET")

print(f"UMC_V4_GPU_PRIORITY: {gpu_priority_str}")
print(f"UMC_V4_VRAM_PER_GPU: {vram_str}")
print(f"UMC_V4_MULTI_GPU: {multi_gpu_str}")
print(f"UMC_V4_FORCE_DEVICE_PLACEMENT: {force_place_str}")

try:
    gpu_priority = json.loads(gpu_priority_str) if gpu_priority_str != "NOT SET" else None
except:
    gpu_priority = None

try:
    vram_per_gpu = json.loads(vram_str) if vram_str != "NOT SET" else None
except:
    vram_per_gpu = None

print(f"\nParse GPU_PRIORITY: {gpu_priority}")
print(f"Parse VRAM_PER_GPU: {vram_per_gpu}")

# 3. Testar inicialização do placement manager
print("\n[3] INICIALIZAÇÃO DO PLACEMENT MANAGER")
print("-" * 40)
try:
    import umc_placement

    print(f"_MULTI_GPU: {umc_placement._MULTI_GPU}")
    print(f"_GPU_PRIORITY (after _init_multi_gpu): {umc_placement._GPU_PRIORITY}")
    print(f"_VRAM_PER_GPU (after _init_multi_gpu): {umc_placement._VRAM_PER_GPU}")
    print(f"_RAM_GB: {umc_placement._RAM_GB}")
    print(f"_PAGEFILE_GB: {umc_placement._PAGEFILE_GB}")
    print(f"_FORCE_DEVICE_PLACEMENT: {umc_placement._FORCE_DEVICE_PLACEMENT}")
except Exception as e:
    print(f"ERRO ao importar umc_placement: {e}")
    import traceback
    traceback.print_exc()

# 4. Testar _pick_gpu_for_model
print("\n[4] TESTE _pick_gpu_for_model()")
print("-" * 40)
try:
    from umc_placement import _pick_gpu_for_model, _init_multi_gpu, _MULTI_GPU, _GPU_PRIORITY, _VRAM_PER_GPU

    # Forçar inicialização
    _init_multi_gpu()

    # Testar seleção de GPU
    result = _pick_gpu_for_model()
    print(f"Resultado: {result}")

    if result is not None:
        idx = result.index if hasattr(result, 'index') else result
        print(f"GPU seleccionada: cuda:{idx}")

        # Verificar se respeita a prioridade
        if _GPU_PRIORITY and len(_GPU_PRIORITY) > 0:
            primary = _GPU_PRIORITY[0]
            secondary = _GPU_PRIORITY[1] if len(_GPU_PRIORITY) > 1 else None
            print(f"Primary GPU esperada: cuda:{primary}")
            print(f"Secondary GPU esperada: cuda:{secondary}")

except Exception as e:
    print(f"ERRO a testar _pick_gpu_for_model: {e}")
    import traceback
    traceback.print_exc()

# 5. Testar patches de device selection
print("\n[5] ESTADO DOS PATCHS DE DEVICE SELECTION")
print("-" * 40)
try:
    import umc_placement

    patch_active = umc_placement._DEVICE_PATCH_ACTIVE
    print(f"_DEVICE_PATCH_ACTIVE: {patch_active}")

    # Verificar se os patches estão aplicados
    try:
        import comfy.model_management as mm

        print(f"get_torch_device patched: {mm.get_torch_device != umc_placement._ORIG_GET_TORCH_DEVICE}")
        print(f"vae_device patched: {mm.vae_device != umc_placement._ORIG_VAE_DEVICE}")
        print(f"text_encoder_device patched: {mm.text_encoder_device != umc_placement._ORIG_TEXT_ENCODER_DEVICE}")

    except ImportError:
        print("ComfyUI não carregado - patches não aplicados ainda")

except Exception as e:
    print(f"ERRO a verificar patches: {e}")

# 6. Simular chamada aos devices
print("\n[6] SIMULAÇÃO DE DEVICE SELECTION")
print("-" * 40)
try:
    import comfy.model_management as mm

    # Chamar as funções patched para ver onde colocam os modelos
    torch_dev = mm.get_torch_device()
    vae_dev = mm.vae_device()
    text_enc_dev = mm.text_encoder_device()
    interm_dev = mm.intermediate_device()

    print(f"get_torch_device(): {torch_dev}")
    print(f"vae_device(): {vae_dev}")
    print(f"text_encoder_device(): {text_enc_dev}")
    print(f"intermediate_device(): {interm_dev}")

    # Verificar distribuição esperada (Strategy B)
    expected_torch = "cuda:0"  # UNet/DiT na GPU primária
    expected_vae = "cuda:1" if device_count > 1 else "cuda:0"  # VAE na GPU secundária
    expected_text = "cuda:1" if device_count > 1 else "cuda:0"  # Text encoders na GPU secundária

    print(f"\nExpected per Strategy B:")
    print(f"  torch/UNet: {expected_torch}")
    print(f"  VAE: {expected_vae}")
    print(f"  Text Encoders: {expected_text}")

except ImportError:
    print("ComfyUI não está disponível - não é possível testar device selection")
except Exception as e:
    print(f"ERRO a simular device selection: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("FIM DO DIAGNÓSTICO")
print("=" * 60)