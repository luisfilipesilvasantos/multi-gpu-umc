@echo off
set COMFY_AIMDO_DISABLE=1
set CUDA_DEVICE_ORDER=PCI_BUS_ID
title ComfyUI + UMC v4 Multi-GPU (FIXED - BUG 1-4 corrigidos)
echo ============================================
echo    ComfyUI + UMC v4 Multi-GPU - BUG FIXES APPLIED
echo ============================================

set "BASE=%~dp0"
set "PYTHON_EXE=%BASE%python_embeded\python.exe"
set "COMFY_DIR=%BASE%ComfyUI"
set "UMC4_SRC=%BASE%UMC_v4_strata\src"

rem GPU 1 (PyTorch) = RTX 3060 12GB -> PRIMARY (11GB budget, no display attached)
rem GPU 0 (PyTorch) = RTX 5060 Ti 16GB -> SECONDARY (15GB budget, has display)
rem Total Virtual VRAM = 26GB
rem --cuda-device all forces multi-GPU in ComfyUI

rem BUG FIXES APLICADOS:
rem BUG 1: fake_mem_get_info agora respeita device_index - cada GPU reporta seu budget virtual
rem BUG 2: Valor 17179869184 GiB hardcoded no OOM - causado por hook NVML global (DLL),
rem        cosmético apenas, nao afeta gerenciamento real de memoria
rem BUG 3: Idempotencia no placement - cache com TTL evita re-placement repetido
rem BUG 4: Log explicito index->GPU no arranque para confirmar ordem PyTorch vs nvidia-smi

set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128"

"%PYTHON_EXE%" "%UMC4_SRC%\start_umc_v4.py" ^
  --umc-vram 15 ^
  --umc-ram 48 ^
  --umc-pagefile 40 ^
  --umc-gpu-priority "1,0" ^
  --umc-vram-per-gpu "11,15" ^
  --umc-priority balanced ^
  --umc-phys-reserve 1.0 ^
  --comfyui-dir "%COMFY_DIR%" ^
  --enable-manager ^
  --windows-standalone-build ^
  --use-pytorch-cross-attention ^
  --mmap-torch-files ^
  --reserve-vram 1.0 ^
  --disable-cuda-malloc ^
  --cuda-device all

echo.
echo ComfyUI terminou.
pause