#!/usr/bin/env python
"""Teste simples de multi-GPU com UMC v4.

Este script verifica se o UMC v4 está a distribuir modelos entre as duas GPUs.

Uso: .\python_embeded\python.exe UMC_v4_strata\test_multigpu_simple.py --aimdo-force
"""

import os
import sys
import torch

# Add paths
comfy_root = os.path.join(os.path.dirname(__file__) if '__file__' in dir() else '.', 'ComfyUI')
umc_src = os.path.join(os.path.dirname(__file__) if '__file__' in dir() else '.', 'UMC_v4_strata', 'src')
for p in [comfy_root, umc_src]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

print("=" * 60)
print("TESTE SIMPLES MULTI-GPU UMC v4")
print("=" * 60)

# 1. Verificar GPUs
print("\n[1] GPU DETECTION")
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
print("\n[2] UMC CONFIG STATUS")
print("-" * 40)
print(f"UMC_V4_MULTI_GPU: {os.environ.get('UMC_V4_MULTI_GPU', 'NOT SET')}")
print(f"UMC_V4_GPU_PRIORITY: {os.environ.get('UMC_V4_GPU_PRIORITY', 'NOT SET')}")
print(f"UMC_V4_FORCE_DEVICE_PLACEMENT: {os.environ.get('UMC_V4_FORCE_DEVICE_PLACEMENT', 'NOT SET (default: False)')}")

# 3. Testar imports
print("\n[3] MODULE IMPORT TEST")
print("-" * 40)
try:
    import umc_placement
    print(f"_MULTI_GPU: {umc_placement._MULTI_GPU}")
    print(f"_GPU_PRIORITY: {umc_placement._GPU_PRIORITY}")
    print(f"_FORCE_DEVICE_PLACEMENT: {umc_placement._FORCE_DEVICE_PLACEMENT}")
    print("✅ umc_placement loaded successfully")
except ImportError as e:
    print(f"❌ Cannot import umc_placement: {e}")
    print("   (This is expected if UMC is not running)")

try:
    import comfy.model_management as mm
    print(f"✅ comfy.model_management imported")
except ImportError:
    print(f"❌ Cannot import comfy.model_management")

# 4. Test device selection functions
print("\n[4] DEVICE SELECTION TEST")
print("-" * 40)
try:
    import comfy.model_management as mm

    torch_dev = mm.get_torch_device()
    vae_dev = mm.vae_device()
    text_enc_dev = mm.text_encoder_device()
    interm_dev = mm.intermediate_device() if hasattr(mm, 'intermediate_device') else 'N/A'

    print(f"get_torch_device(): {torch_dev}")
    print(f"vae_device(): {vae_dev}")
    print(f"text_encoder_device(): {text_enc_dev}")
    print(f"intermediate_device(): {interm_dev}")

    # Check if Strategy B is active (different devices for compute vs VAE/text)
    devices_used = set()
    for d in [torch_dev, vae_dev, text_enc_dev]:
        if d and str(d).startswith('cuda'):
            devices_used.add(str(d))

    if len(devices_used) > 1:
        print(f"\n✅ STRATEGY B ACTIVE: Models distributed across multiple GPUs")
        print(f"   GPUs in use: {devices_used}")
    else:
        print(f"\n⚠️ Only single GPU in use: {devices_used if devices_used else 'None'}")

except Exception as e:
    print(f"❌ Error testing device selection: {e}")

print("\n" + "=" * 60)
print("FIM DO TESTE")
print("=" * 60)
print("\nPara verificar uso real durante geração:")
print("  1. Abra nvidia-smi em outra janela")
print("  2. Carregue um workflow com fluxo de carga pesado")
print("  3. Observe se ambas as GPUs têm utilização > 0%")