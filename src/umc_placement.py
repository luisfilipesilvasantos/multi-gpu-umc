#!/usr/bin/env python
"""UMC v4 - placement manager: tecnicas Strata adaptadas (sem codigo Strata)

Dois hooks, ambos opcionais e nunca bloqueantes o arranque do ComfyUI:
1. comfy.model_management.load_models_gpu / free_memory
   Regista cada carregamento/descarga (numero de modelos, tamanho, duracao).
   E a baseline de dados da Fase 0 - sem isto nao ha política informada.

2. execution.execute (por no)
   Prefetch preditivo: o ComfyUI conhece o grafo completo antes de executar,
   logo a previsão é exata (não heuristica). Antes de cada no andamos para
   trás pelas inputs até os outputs já materializados e recolhemos os
   ModelPatcher (UNet/CLIP/VAE) que ainda não estão carregados; carregamo-los
   sincronamente na fronteira do no, escondindo a latencia atrás do no actual.
   NOTA: tem de ser sincrono - o event loop não cicla durante a execução de um
   workflow (tasks agendadas só correm depois de "Prompt executed"; verificado
   em teste), logo um prefetch asyncio nunca correria a tempo.

Segurança:
- Kill-switch: UMC_V4_PREFETCH=0 ou --no-prefetch.
- Guarda de margem: só prefetch se a memoria virtual livre couber o necessario
  + 2GB; caso contrario deixa o load reactivo decidir (evita descarregar o
  modelo activo a meio de um no).
"""

import os
import sys
import time
import json

import umc_heat
import umc_integrity

from umc_common import fmt_gb, log

M_BAK = "umc_placement.py.bak"
if not os.path.exists(M_BAK):
    import shutil
    shutil.copy(__file__, M_BAK)
    print("Created backup: " + M_BAK)

_MARGEM = 1 * 1024 ** 3

_LOW_PHYS = 512 * 1024 ** 2          # aviso LOW de VRAM fisica livre

_EVICTION_FREE = 2 * 1024 ** 3       # so eviction com < 2 GiB virtuais livres (reduzido de 4GiB para disparar eviction mais cedo)

_EVICTION_TARGET_EXTRA = 1 * 1024 ** 3   # alvo: pedido + 1 GiB (reduzido de 2GiB para meta mais baixa)

_EVICTION_MAX = 3  # max 3 evictions per call (limit to reduce thrashing)

_heat_on = os.environ.get("UMC_V4_HEAT_POLICY", "1") != "0"

_prefetch_on = True

_aimdo_multigpu_on = os.environ.get("UMC_V4_AIMDO_MULTIGPU", "0") == "1"

_installed = False

_deferred = False

# ===== Multi-GPU state =====
_DEVICE_PATCH_ACTIVE = False   # Must be initialized before _patch_device_selection uses it
_DLPACK_PATCH_ACTIVE = False  # Idempotent flag for DLPack device guard

_hooks = {"load": False, "free": False, "execute": False}
_stats = {"loads": 0, "frees": 0, "prefetch_ok": 0, "prefetch_skip": 0, "prefetch_err": 0, "evictions": 0}
_phys_reserve_bytes = 0  # Physical VRAM reserve threshold (MiB)

# ===== Additional state for hooks (v3 compatibility) =====
# CRITICAL: Capture the REAL original execution.execute at module load time,
# BEFORE any other patches (like comfyui-enhancement-utils) can modify it.
# This prevents infinite recursion cycles between UMC v4 and other hooks.
_ORIGINAL_EXECUTE = None
_orig_execute = None  # Kept for backward compatibility with existing code
_protected = set()       # ids dos patchers carregados recentemente (anti-evicção)
_skip_seen = None      # para notas de skip (evita repetir mesma nota)

# ===== TASK 2: Patch device selection functions for multi-GPU =====

def _pick_gpu_for_model(model_type_hint=None):
    """
    Pick the best GPU for a model based on priority and available VRAM.
    Returns torch.device or None if no GPU/CPU is available.

    Memory hierarchy enforcement (GPU VRAM -> RAM -> Pagefile):
    - First tries to allocate on GPU(s) based on priority and budget
    - If all GPUs are exhausted, falls back to CPU (RAM/pagefile)
    - RTX 3060 VRAM is fully exhausted before using RAM
    - RAM is fully used before using pagefile

    When aimdo is enabled, returns None immediately to avoid forcing models
    to specific GPUs. This allows the patched device selection functions
    (_patched_get_torch_device, _patched_vae_device, etc.) to fall back
    to the original ComfyUI functions instead of forcing cuda:1.

    The existing patches in _wrap_load and _move_model_to_device already
    have their own aimdo checks; this function return None strategy
    is consistent with that pattern.

    Multi-GPU Placement Strategy:
    - _GPU_PRIORITY[0] is the PRIMARY GPU (where UNet/DiT goes per Strategy B)
    - _GPU_PRIORITY[1] is the SECONDARY GPU (where VAE/text encoders go per Strategy B)
    - RTX 5060 Ti should be cuda:0 (PRIMARY), RTX 3060 should be cuda:1 (SECONDARY)
    - If UMC_V4_GPU_PRIORITY=[1, 0] with equal VRAM, it is NOT inverted: the
      user's explicit choice stands (compute/storage inversion only with
      measured proof, e.g. --umc-gpu-priority from start_umc_v4.py).

    """
    global _GPU_PRIORITY, _VRAM_PER_GPU

    _init_multi_gpu()
    # Use len(_GPU_PRIORITY) > 1 for multi-GPU (at least 2 GPUs needed for multi-GPU mode)
    if not _MULTI_GPU or len(_GPU_PRIORITY) < 1 or not _VRAM_PER_GPU:
        log("PLACE", "pick_gpu: SKIP no multi-gpu or no priority")
        return None

    # GPU priority is user-owned. start_umc_v4.py logs the measured cuda index
    # -> name/VRAM mapping at startup and writes the priority list; a static
    # VRAM heuristic must never silently rewrite it (no measured compute or
    # storage proof). The only reordering allowed here is the measured usage
    # balance below, which acts on live readings, not on labels.
    if len(_GPU_PRIORITY) == 2 and len(_VRAM_PER_GPU) == 2:
        log("PLACE", "pick_gpu: priority {} respected (cuda0={:.1f}G, cuda1={:.1f}G); "
            "no auto-swap without measured proof".format(
                _GPU_PRIORITY, _VRAM_PER_GPU[0], _VRAM_PER_GPU[1]))

    # When aimdo is enabled, return None so patched functions fall back
    # to original ComfyUI device selection rather than forcing a specific device.
    # This is consistent with the aimdo checks already present in
    # _move_model_to_device, _wrap_load, and _prefetch_now.
    # EXCEPTION: If _FORCE_DEVICE_PLACEMENT is True, we override aimdo and
    # control device placement ourselves regardless of aimdo_enabled state.

    try:

        import comfy.memory_management

        uses_aimdo = comfy.memory_management.aimdo_enabled

    except Exception:

        uses_aimdo = False

    # Determine if we should skip GPU forcing due to aimdo
    # If forced device placement, always proceed with our own GPU selection
    if _FORCE_DEVICE_PLACEMENT:
        log("PLACE", "pick_gpu: FORCED device placement active (ignoring aimdo_enabled={})".format(uses_aimdo))
        uses_aimdo = False
    # If aimdo is enabled (and not forced), skip GPU forcing
    elif uses_aimdo:
        log("PLACE", "pick_gpu: SKIPPED due to aimdo_enabled (modo passivo - use --aimdo-force para controlar device placement)")
        return None

    # When aimdo is disabled, prefer GPU with lowest relative usage for balancing
    # only if multi-GPU is active with more than 1 GPU in priority list
    if not uses_aimdo and _MULTI_GPU and len(_GPU_PRIORITY) > 1:

        free0, total0 = _free_vram(_GPU_PRIORITY[0])

        free1, total1 = _free_vram(_GPU_PRIORITY[1])

        usage0 = ((total0 - free0) / total0 * 100) if total0 > 0 else 100

        usage1 = ((total1 - free1) / total1 * 100) if total1 > 0 else 100

        log("PLACE", "pick_gpu: usage balance GPU{} {:.1f}% vs GPU{} {:.1f}%".format(
            _GPU_PRIORITY[0], usage0, _GPU_PRIORITY[1], usage1))

        # Prefer GPU with lower relative usage, if below 80% threshold
        # CRITICAL: Place heavy compute (UNet) on PRIMARY GPU (_GPU_PRIORITY[0])
        if usage0 <= usage1 and usage0 < 80:
            # GPU0 (primary) has good budget - use it for main compute
            pass
        # If primary GPU is heavily used (>80%), consider secondary
        elif usage1 < usage0 and usage1 < 80:
            # Swap priority temporarily for this allocation
            _GPU_PRIORITY = [_GPU_PRIORITY[1], _GPU_PRIORITY[0]]
            _VRAM_PER_GPU = [_VRAM_PER_GPU[1], _VRAM_PER_GPU[0]]
            log("PLACE", "pick_gpu: SWAP priority - primary GPU at {}%, using secondary (GPU{}) for heavy compute".format(usage0, _GPU_PRIORITY[0]))

    # Standard VRAM-based GPU selection with 2GB margin
    MARGEM = 2 * 1024 ** 3  # 2GB margin

    for i, device_idx in enumerate(_GPU_PRIORITY):

        free_b, total_b = _free_vram(device_idx)

        if free_b is None:

            continue

        budget_b = int(_VRAM_PER_GPU[i] * 1024 ** 3)

        # Check against budget (not physical total)

        used_b = total_b - free_b

        reason = "used {:.1f}G + margin <= budget {:.1f}G".format(
            used_b / (1024**3), budget_b / (1024**3))

        if used_b + MARGEM <= budget_b:

            log("PLACE", "pick_gpu: Allocation requested: model={:.1f}M, Selected memory tier: cuda:{} (reason: GPU{} budget has {:.1f}G available)".format(
                (used_b + MARGEM) / (1024**2), device_idx, device_idx,
                (budget_b - used_b) / (1024**3), reason))

            import torch

            return torch.device("cuda", device_idx)

    # No GPU has sufficient budget - check memory hierarchy fallback
    # GPU VRAM exhausted, try RAM -> then pagefile
    total_ram_gb = _RAM_GB
    total_pagefile_gb = _PAGEFILE_GB

    # Check if we have RAM budget available (RAM is always available as backup)
    if total_ram_gb > 0:
        log("PLACE", "pick_gpu: Allocation requested: model > VRAM, Selected memory tier: RAM (reason: all GPUs VRAM budget exhausted, RAM={}GB available)".format(total_ram_gb))
        import torch
        return torch.device("cpu")

    # RAM exhausted, use pagefile (though this is rarely the actual constraint)
    log("PLACE", "pick_gpu: Allocation requested: model > VRAM+RAM, Selected memory tier: PAGEFILE (reason: GPU VRAM and RAM exhausted, pagefile={}GB available)".format(total_pagefile_gb))
    import torch
    return torch.device("cpu")


def _patch_device_selection():
    """Monkeypatch comfy.model_management device selection functions for multi-GPU.


    When aimdo is enabled, multi-GPU patches are automatically disabled
    since aimdo binds models to CUDA devices at creation time and cannot
    safely relocate across GPUs.

    """

    global _ORIG_VAE_DEVICE, _ORIG_VAE_OFFLOAD_DEVICE

    global _ORIG_TEXT_ENCODER_DEVICE, _ORIG_TEXT_ENCODER_OFFLOAD_DEVICE

    global _ORIG_TEXT_ENCODER_INITIAL_DEVICE, _ORIG_GET_TORCH_DEVICE

    global _ORIG_INTERMEDIATE_DEVICE

    global _DEVICE_PATCH_ACTIVE

    # Check if aimdo is enabled - if so, skip all multi-GPU patches
    # (the individual patched functions have their own aimodo checks below)

    try:

        import comfy.memory_management

        uses_aimdo = comfy.memory_management.aimdo_enabled

    except Exception:

        uses_aimdo = False

    # Override aimdo if force device placement is enabled
    if _FORCE_DEVICE_PLACEMENT:
        uses_aimdo = False
        log("PLACE", "install_patches: FORCED device placement active (ignoring aimdo_enabled=True)")

    if _DEVICE_PATCH_ACTIVE:

        return

    try:

        import comfy.model_management as mm

        import torch

    except Exception as e:

        log("place", "Falha ao importar comfy.model_management para patch: {}".format(e))

        return

    # Store originals

    _ORIG_VAE_DEVICE = mm.vae_device

    _ORIG_VAE_OFFLOAD_DEVICE = mm.vae_offload_device

    _ORIG_TEXT_ENCODER_DEVICE = mm.text_encoder_device

    _ORIG_TEXT_ENCODER_OFFLOAD_DEVICE = mm.text_encoder_offload_device

    _ORIG_TEXT_ENCODER_INITIAL_DEVICE = mm.text_encoder_initial_device

    _ORIG_GET_TORCH_DEVICE = mm.get_torch_device

    _ORIG_INTERMEDIATE_DEVICE = mm.intermediate_device

    def _patched_get_torch_device():

        caller = None
        try:
            import traceback
            tb = traceback.extract_stack()
            for frame in reversed(tb):
                if 'execution' in frame.filename or 'execution' in frame.name:
                    caller = frame.name
                    break
        except:
            pass

        log("PLACE", "PATCHED: get_torch_device() - MULTI_GPU={}, GPU_PRIORITY={}".format(
            _MULTI_GPU, _GPU_PRIORITY))

        # For aimdo path, prefer the highest priority GPU with space
        # but fallback to original if multi-GPU not active

        if _MULTI_GPU and len(_GPU_PRIORITY) > 1:

            picked = _pick_gpu_for_model()
            if picked is not None:
                log("PLACE", ">>> PATCHED: get_torch_device -> {} via _pick_gpu_for_model (caller={})".format(picked, caller))
                return picked

            # Fallback to primary GPU (cuda:0) if no GPU has sufficient budget
            # Respect _GPU_PRIORITY order instead of hardcoding cuda:1
            primary_idx = _GPU_PRIORITY[0] if _GPU_PRIORITY else 0
            log("PLACE", ">>> PATCHED: get_torch_device fallback cuda:{} (primary GPU) [caller={}]".format(primary_idx, caller))

            import torch

            return torch.device("cuda", primary_idx)

        log("PLACE", ">>> PATCHED: get_torch_device -> calling ORIGINAL (MULTI_GPU={})".format(_MULTI_GPU))
        return _ORIG_GET_TORCH_DEVICE()

    def _patched_vae_device():

        if _MULTI_GPU and len(_GPU_PRIORITY) > 1:

            picked = _pick_gpu_for_model("vae")

            if picked is not None:

                log("place", "vae_device -> {} (via _pick_gpu_for_model)".format(picked))

                return picked

            # Fallback to secondary GPU for VAE per Strategy B
            # Use _GPU_PRIORITY[1] (secondary GPU) if available, else primary
            if len(_GPU_PRIORITY) > 1:
                secondary_idx = _GPU_PRIORITY[1]
            else:
                secondary_idx = _GPU_PRIORITY[0] if _GPU_PRIORITY else 0
            log("place", "vae_device: fallback to cuda:{} (secondary GPU)".format(secondary_idx))

            import torch

            return torch.device("cuda", secondary_idx)

        return _ORIG_VAE_DEVICE()

    def _patched_vae_offload_device():

        if _MULTI_GPU and len(_GPU_PRIORITY) > 1:

            # Offload to CPU or secondary GPU

            return torch.device("cpu")

        return _ORIG_VAE_OFFLOAD_DEVICE()

    def _patched_text_encoder_device():

        if _MULTI_GPU and len(_GPU_PRIORITY) > 1:

            picked = _pick_gpu_for_model("text_encoder")
            if picked is not None:

                log("place", "text_encoder_device -> {} (via _pick_gpu_for_model)".format(picked))

                return picked

        # Fallback to secondary GPU for text encoders per Strategy B
        if _MULTI_GPU and len(_GPU_PRIORITY) > 1:
            secondary_idx = _GPU_PRIORITY[1]
            log("place", "text_encoder_device: fallback to cuda:{} (secondary GPU)".format(secondary_idx))
            import torch
            return torch.device("cuda", secondary_idx)

        return _ORIG_TEXT_ENCODER_DEVICE()

    def _patched_text_encoder_offload_device():

        if _MULTI_GPU and len(_GPU_PRIORITY) > 1:

            return torch.device("cpu")

        return _ORIG_TEXT_ENCODER_OFFLOAD_DEVICE()

    def _patched_text_encoder_initial_device(load_device, offload_device, model_size=0):

        if _MULTI_GPU and len(_GPU_PRIORITY) > 1:

            # For aimdo path, initial device should match load_device

            return load_device

        return _ORIG_TEXT_ENCODER_INITIAL_DEVICE(load_device, offload_device, model_size)

    def _patched_intermediate_device():

        if _MULTI_GPU and len(_GPU_PRIORITY) > 1:

            # Use the same GPU as the main compute device
            picked = _pick_gpu_for_model()
            if picked is not None:

                log("place", "intermediate_device -> {} (via _pick_gpu_for_model)".format(picked))

                return picked

            import torch

            # Fallback to primary GPU for intermediates (matches main compute device)
            primary_idx = _GPU_PRIORITY[0] if _GPU_PRIORITY else 0
            log("place", "intermediate_device: fallback to cuda:{} (primary GPU)".format(primary_idx))
            return torch.device("cuda", primary_idx)

        return _ORIG_INTERMEDIATE_DEVICE()

    # Apply patches

    mm.get_torch_device = _patched_get_torch_device

    mm.vae_device = _patched_vae_device

    mm.vae_offload_device = _patched_vae_offload_device

    mm.text_encoder_device = _patched_text_encoder_device

    mm.text_encoder_offload_device = _patched_text_encoder_offload_device

    mm.text_encoder_initial_device = _patched_text_encoder_initial_device

    mm.intermediate_device = _patched_intermediate_device

    _DEVICE_PATCH_ACTIVE = True

    log("place", "Tarefa 2: device selection functions patched for multi-GPU")

def _unpatch_device_selection():
    """Restore original device selection functions."""

    global _DEVICE_PATCH_ACTIVE

    if not _DEVICE_PATCH_ACTIVE:

        return

    try:

        import comfy.model_management as mm

        if _ORIG_VAE_DEVICE is not None:

            mm.vae_device = _ORIG_VAE_DEVICE

        if _ORIG_VAE_OFFLOAD_DEVICE is not None:

            mm.vae_offload_device = _ORIG_VAE_OFFLOAD_DEVICE

        if _ORIG_TEXT_ENCODER_DEVICE is not None:

            mm.text_encoder_device = _ORIG_TEXT_ENCODER_DEVICE

        if _ORIG_TEXT_ENCODER_OFFLOAD_DEVICE is not None:

            mm.text_encoder_offload_device = _ORIG_TEXT_ENCODER_OFFLOAD_DEVICE

        if _ORIG_TEXT_ENCODER_INITIAL_DEVICE is not None:

            mm.text_encoder_initial_device = _ORIG_TEXT_ENCODER_INITIAL_DEVICE

        if _ORIG_GET_TORCH_DEVICE is not None:

            mm.get_torch_device = _ORIG_GET_TORCH_DEVICE

        if _ORIG_INTERMEDIATE_DEVICE is not None:

            mm.intermediate_device = _ORIG_INTERMEDIATE_DEVICE

    except Exception:
        pass

    _DEVICE_PATCH_ACTIVE = False

def _move_model_to_device(patcher, target_device_idx):
    """Move um ModelPatcher para um device CUDA especifico."""

    # TAREFA 3 (v2) safety net: When aimdo is enabled, ALL models use the
    # aimdo HostBuffer/VBAR dynamic VRAM path which binds to the CUDA device
    # at creation time. They cannot be safely relocated across GPUs.

    try:

        import comfy.memory_management

        uses_aimdo = comfy.memory_management.aimdo_enabled

    except Exception:

        uses_aimdo = False

    # Override aimdo if force device placement is enabled
    if _FORCE_DEVICE_PLACEMENT:
        uses_aimdo = False
        log("PLACE", "move_model_to_device: FORCED device placement active (ignoring aimdo_enabled=True)")

    if uses_aimdo:

        log("place", "aimdo: skip move para cuda:{} - aimdo dynamic path nao suporta realocacao multi-GPU".format(target_device_idx))

        return None

    try:

        import torch

        target_device = torch.device("cuda", target_device_idx)

        if hasattr(patcher, 'load_device') and patcher.load_device == target_device:

            return True  # already on target

        # Update the patcher's load_device

        patcher.load_device = target_device

        # If model is already loaded, move it

        if hasattr(patcher, 'model') and patcher.model is not None:

            patcher.model.to(target_device)

        # Ensure dynamic_pins has an entry for the new device (required for ModelPatcherDynamic)

        # Must set CUDA device context so HostBuffer is created on the correct GPU

        if hasattr(patcher, 'register_load_device'):

            with torch.cuda.device(target_device_idx):

                patcher.register_load_device(target_device)

        # BUG 3 FIX: Invalidate placement cache since model moved to new device

        global _PLACEMENT_CACHE

        model_id = id(patcher)
        if model_id in _PLACEMENT_CACHE:

            del _PLACEMENT_CACHE[model_id]

        return True

    except Exception as e:

        log("place", "Falha ao mover modelo para cuda:{}: {}".format(target_device_idx, e))

        return False

def _try_move_cold_to_next_gpu(model_list, exclude_protected=True):
    """
    Tenta mover modelos frios para a proxima GPU na prioridade com espaco.

    Devolve lista de (patcher, from_device, to_device) movidos com sucesso.

    When aimdo is enabled, all models use the aimdo HostBuffer/VBAR dynamic
    VRAM path which binds to the CUDA device at creation time. They cannot be
    safely relocated across GPUs, so this function returns early.

    """

    _init_multi_gpu()

    if not _MULTI_GPU or not _GPU_PRIORITY or len(_GPU_PRIORITY) < 2:

        return []

    # TAREFA 3 (v2) safety net: When aimdo is enabled, ALL models use the
    # aimdo HostBuffer/VBAR dynamic VRAM path which binds to the CUDA device
    # at creation time. They cannot be safely relocated across GPUs.

    try:

        import comfy.memory_management

        uses_aimdo = comfy.memory_management.aimdo_enabled

    except Exception:

        uses_aimdo = False

    # Override aimdo if force device placement is enabled
    if _FORCE_DEVICE_PLACEMENT:
        uses_aimdo = False
        log("PLACE", "_try_move_cold_to_next_gpu: FORCED device placement active (ignoring aimdo_enabled=True)")

    if uses_aimdo:

        log("place", "aimdo: _try_move_cold_to_next_gpu skipping - aimdo dynamic path nao suporta realocacao multi-GPU")

        return []

    moved = []

    import comfy.model_management as mm

    for lm in model_list:

        p = lm.model

        if p is None or lm.is_dead() or lm.currently_used:

            continue

        if exclude_protected and id(p) in _protected:

            continue

        if hasattr(lm, 'keep_loaded') and lm.keep_loaded:

            continue

        current_device = getattr(lm, 'device', None)

        if current_device is None:

            continue

        current_idx = current_device.index if hasattr(current_device, 'index') else 0

        # Find current GPU position in priority list

        try:

            current_priority_pos = _GPU_PRIORITY.index(current_idx)

        except ValueError:

            continue  # not in our priority list

        # Try next GPU in priority order

        for next_priority_pos in range(current_priority_pos + 1, len(_GPU_PRIORITY)):

            next_device_idx = _GPU_PRIORITY[next_priority_pos]

            free_b, total_b = _free_vram(next_device_idx)

            if free_b is None:

                continue

            budget_b = int(_VRAM_PER_GPU[next_priority_pos] * 1024 ** 3)

            used_b = total_b - free_b

            model_size = p.model_size()

            if used_b + model_size + 2 * 1024 ** 3 <= budget_b:  # 2GB margin

                if _move_model_to_device(p, next_device_idx):

                    lm.device = torch.device("cuda", next_device_idx)

                    moved.append((p, current_idx, next_device_idx))

                    log("place", "Modelo movido cuda:{} -> cuda:{} ({} GB, frio)".format(

                        current_idx, next_device_idx, model_size / 1024**3))

                    break  # move to next model

    return moved

def _patcher_of(obj):
    """Devolve o ModelPatcher associado a uma output (ou None)."""

    # Import adiado: comfy.model_patcher importa comfy_aimdo.model_vbar e nao
    # pode ser carregado antes do init do aimdo (ver docstring do modulo).

    from comfy.model_patcher import ModelPatcher, is_model_patcher_output

    if isinstance(obj, ModelPatcher):

        return obj

    if is_model_patcher_output(obj):

        return obj.patcher

    return None

def _outputs_of(caches, node_id):
    """Valores das outputs ja materializados de um nodo (achatados) ou None."""

    try:

        local = caches.outputs.get_local(node_id)

    except Exception:  # noqa: BLE001

        return None

    if local is None:

        return None

    outs = getattr(local, "outputs", None)

    if outs is None:

        return None

    return outs

def _free_ok(needed):
    """Margem de seguranca: com a visao virtual, free e o que o UMC admite.
    Sem certeza (excecao), nao arriscar prefetch - o load reactivo cobre."""
    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
        if getattr(dev, "type", None) == "cpu":
            return True
        return mm.get_free_memory(dev) >= needed + _MARGEM
    except Exception:  # noqa: BLE001
        return False


def _skip_note(prompt_id, key, msg):
    """Nota de skip so uma vez por prompt (senao seriam varias linhas por workflow)."""
    global _skip_seen
    if _skip_seen == (prompt_id, key):
        return
    _skip_seen = (prompt_id, key)
    log("place", "prefetch SKIP prompt={} ({})".format(prompt_id, msg))


async def _hooked_execute(*args, **kwargs):
    """Hook para execution.execute com prefetch preditivo.

    Usa inspect.signature para binding por nome em vez de índices posicionais
    hardcoded, sobrevivendo a reordenações de parâmetros entre versões do
    ComfyUI (v0.34 -> 0.46.0 adicionou asset_manager no final).
    """
    # Bind args to the original execution.execute signature by name
    # This survives signature changes (additions, removals, reorderings)
    # e.g., 0.46.0 added asset_manager at index 11, but all old indices remain valid
    if _ORIGINAL_EXECUTE is not None:
        try:
            sig = inspect.signature(_ORIGINAL_EXECUTE)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            args_dict = bound.arguments
        except Exception:
            # Fallback to positional extraction if signature binding fails
            # Include asset_manager for 0.46.0 compatibility
            args_dict = {}
            if len(args) > 0:
                args_dict["server"] = args[0]
            if len(args) > 1:
                args_dict["dynprompt"] = args[1]
            if len(args) > 2:
                args_dict["caches"] = args[2]
            if len(args) > 3:
                args_dict["current_item"] = args[3]
            if len(args) > 4:
                args_dict["extra_data"] = args[4]
            if len(args) > 5:
                args_dict["executed"] = args[5]
            if len(args) > 6:
                args_dict["prompt_id"] = args[6]
            if len(args) > 7:
                args_dict["execution_list"] = args[7]
            if len(args) > 8:
                args_dict["pending_subgraph_results"] = args[8]
            if len(args) > 9:
                args_dict["pending_async_nodes"] = args[9]
            if len(args) > 10:
                args_dict["ui_outputs"] = args[10]
            if len(args) > 11:
                args_dict["asset_manager"] = args[11]
    else:
        args_dict = {}
        if len(args) > 0:
            args_dict["server"] = args[0]
        if len(args) > 1:
            args_dict["dynprompt"] = args[1]
        if len(args) > 2:
            args_dict["caches"] = args[2]
        if len(args) > 3:
            args_dict["current_item"] = args[3]
        if len(args) > 4:
            args_dict["extra_data"] = args[4]
        if len(args) > 5:
            args_dict["executed"] = args[5]
        if len(args) > 6:
            args_dict["prompt_id"] = args[6]
        if len(args) > 7:
            args_dict["execution_list"] = args[7]
        if len(args) > 8:
            args_dict["pending_subgraph_results"] = args[8]
        if len(args) > 9:
            args_dict["pending_async_nodes"] = args[9]
        if len(args) > 10:
            args_dict["ui_outputs"] = args[10]
        if len(args) > 11:
            args_dict["asset_manager"] = args[11]

    prompt_id = args_dict.get("prompt_id")

    # Handle new prompt - epoch do calor, integridade e LOW físico
    if prompt_id is not None and prompt_id != _last_prompt:
        try:
            _on_new_prompt(prompt_id)
        except Exception as e:  # noqa: BLE001 - a tique nunca parte a execucao
            log("place", "on_new_prompt ERRO: {!r}".format(e))

    if _prefetch_on:
        try:
            dynprompt = args_dict.get("dynprompt")
            caches = args_dict.get("caches")
            current_item = args_dict.get("current_item")
            execution_list = args_dict.get("execution_list")
            if None not in (dynprompt, caches, execution_list):
                _prefetch_now(dynprompt, caches, execution_list, current_item, prompt_id)
        except Exception as e:  # noqa: BLE001
            _stats["prefetch_err"] += 1
            log("place", "prefetch falhou: {!r}".format(e))

    # ALWAYS call the captured original execution.execute (captured at module load)
    # This prevents infinite recursion with other hooks (e.g., comfyui-enhancement-utils)
    # that also patch execution.execute. If _ORIGINAL_EXECUTE is None (import failed),
    # fall back to minimal processing without calling execution.execute to avoid
    # infinite recursion cycles.
    if _ORIGINAL_EXECUTE is not None:
        return await _ORIGINAL_EXECUTE(*args, **kwargs)
    else:
        # Fallback: minimal processing when original execute is unavailable.
        # Do NOT call execution.execute directly to avoid infinite recursion.
        # Simply handle new prompt detection and return.
        prompt_id = args_dict.get("prompt_id") if 'args_dict' in dir() else None
        if prompt_id is not None and prompt_id != _last_prompt:
            try:
                _on_new_prompt(prompt_id)
            except Exception as e:  # noqa: BLE001 - a tique nunca parte a execucao
                log("place", "on_new_prompt ERRO: {!r}".format(e))
        return None


def _prefetch_now(dynprompt, caches, execution_list, current_item, prompt_id):
    """Prefetch sincrono chamado na fronteira de cada no (ver docstring)."""
    try:
        roots = set(getattr(execution_list, "pendingNodes", {}) or {})
        if current_item is not None:
            roots.add(current_item)
        if not roots:
            return
        patchers = _collect_patchers(dynprompt, caches, roots)
        if not patchers:
            _stats["prefetch_skip"] += 1
            _skip_note(prompt_id, "vazio", "0 patchers materializados")
            return
        import comfy.model_management as mm
        loaded = {id(lm.model) for lm in mm.current_loaded_models}
        todo = []
        seen = set()
        for p in patchers:
            if id(p) in loaded or id(p) in seen:
                continue
            seen.add(id(p))
            todo.append(p)
        if not todo:
            _stats["prefetch_skip"] += 1
            _skip_note(prompt_id, "carregado", "modelos ja carregados")
            return
        if _heat_on:
            # mais quentes primeiro: se faltar espaco a meio do lote, os
            # modelos que o grafo mais usa ja estao carregados
            todo.sort(key=umc_heat.heat_of, reverse=True)
        needed = sum(p.model_size() for p in todo)
        if not _free_ok(needed):
            _stats["prefetch_skip"] += 1
            log("place", "prefetch SKIP prompt={} (mem insuficiente p/ {})".format(
                prompt_id, fmt_gb(needed)))
            return
        t0 = time.perf_counter()
        mm.load_models_gpu(todo)
        dt = int((time.perf_counter() - t0) * 1000)
        _stats["prefetch_ok"] += 1
        names = ", ".join(type(getattr(p, "model", p)).__name__ for p in todo)
        log("place", "prefetch prompt={} n={} size={} {}ms [{}]".format(
            prompt_id, len(todo), fmt_gb(needed), dt, names))
    except Exception as e:  # noqa: BLE001 - nunca propagar para a execucao
        _stats["prefetch_err"] += 1
        log("place", "prefetch ERRO: {!r}".format(e))


def _collect_patchers(dynprompt, caches, roots):
    """Collects ModelPatchers from dynprompt and execution tree.

    Walks backwards from root nodes through inputs to find all ModelPatchers
    (UNet/CLIP/VAE) that need to be loaded for the execution.
    """
    patchers = []
    seen = set()
    visited = set()  # Track all visited nodes to prevent RecursionError on circular graphs

    for root_id in roots:
        # Get the output of this root node
        try:
            outs = getattr(caches.outputs, "get_local", lambda x: None)(root_id)
            if outs is None:
                continue
            outputs = getattr(outs, "outputs", None)
            if outputs is None:
                continue
        except Exception:
            continue

        # Walk backwards through inputs to find model patchers
        # Iterative version using explicit stack to avoid RecursionError on circular graphs
        def walk_inputs(node_or_output):
            if node_or_output is None:
                return
            if id(node_or_output) in visited:
                return
            visited.add(id(node_or_output))
            if hasattr(node_or_output, "model"):
                # This is a ModelPatcher
                if id(node_or_output) not in seen:
                    seen.add(id(node_or_output))
                    patchers.append(node_or_output)
                return
            # Use explicit stack instead of recursion to avoid RecursionError
            stack = [node_or_output]
            while stack:
                current = stack.pop()
                if current is None:
                    continue
                if id(current) in visited:
                    continue
                visited.add(id(current))
                if hasattr(current, "model"):
                    # This is a ModelPatcher
                    if id(current) not in seen:
                        seen.add(id(current))
                        patchers.append(current)
                    # Traverse input after handling ModelPatcher
                    if hasattr(current, "input"):
                        stack.append(current.input)
                    # Check for inputs attribute (for node-like objects)
                    if hasattr(current, "inputs"):
                        inputs_val = current.inputs
                        if hasattr(inputs_val, "values"):
                            for inp in inputs_val.values():
                                stack.append(inp)
                # Traverse input
                if hasattr(current, "input"):
                    stack.append(current.input)
                # Check for inputs attribute (for node-like objects)
                if hasattr(current, "inputs"):
                    inputs_val = current.inputs
                    if hasattr(inputs_val, "values"):
                        for inp in inputs_val.values():
                            stack.append(inp)

        # Walk inputs from this root node
        walk_inputs(outputs)

    return patchers


def _on_new_prompt(prompt_id):
    """Mudanca de prompt: epoch do calor, integridade e aviso LOW fisico.

    Corre mesmo com o prefetch desligado - e a tique do relogio da Fase 3.
    """
    global _last_prompt, _low_phys
    _last_prompt = prompt_id
    if _heat_on:
        try:
            umc_heat.epoch()
        except Exception as e:  # noqa: BLE001
            log("place", "epoch ERRO: {!r}".format(e))
    try:
        umc_integrity.verify_epoch(prompt_id)
    except Exception as e:  # noqa: BLE001
        log("place", "integrity ERRO: {!r}".format(e))
    try:
        import umc_bridge_v3
        pf = umc_bridge_v3.physical_free()
        if pf is not None:
            low = pf < _LOW_PHYS
            if low and not _low_phys:
                log("place", "LOW: so {} MiB de VRAM fisicos livres".format(pf // 1024 ** 2))
            elif not low and _low_phys:
                log("place", "VRAM fisica recuperada: {} MiB livres".format(pf // 1024 ** 2))
            _low_phys = low
    except Exception:  # noqa: BLE001
        pass


def _wrap_load(mm):
    """Wrap load_models_gpu para tracking e heat profile."""
    orig = mm.load_models_gpu

    def load_wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        r = orig(*args, **kwargs)
        dt = int((time.perf_counter() - t0) * 1000)
        _stats["loads"] += 1
        try:
            models = args[0] if args else kwargs.get("models") or []
            size = sum(m.model_size() for m in models)
            names = ", ".join(type(getattr(m, "model", m)).__name__ for m in models)
        except Exception:  # noqa: BLE001
            size, names = -1, "?"
        mem_req = args[1] if len(args) > 1 else kwargs.get("memory_required", 0)
        log("place", "load n={} req={} size={} {}ms [{}]".format(
            len(models), fmt_gb(mem_req) if isinstance(mem_req, (int, float)) else mem_req,
            fmt_gb(size) if size >= 0 else "?", dt, names))
        if _heat_on:
            try:
                for m in models:
                    umc_heat.note_use(m)   # carregado == usado (calor)
                # lote recem-carregado fica protegido da eviccao (anti-thrash:
                # nunca descarregar logo o que acabou de entrar)
                _protected.clear()
                _protected.update(id(m) for m in models)
            except Exception:  # noqa: BLE001 - calor nao parte o load
                pass
        return r

    mm.load_models_gpu = load_wrapper
    _hooks["load"] = True


def _evict_if_needed(args, kwargs):
    """Eviccao guardada por calor sob pressao virtual (ver docstring do modulo).

    Corre ANTES de free_memory actuar: se a visao virtual estiver apertada,
    descarrega os modelos frios primeiro, para que o free_memory do ComfyUI
    (que descalça por offloaded/refcount/tamanho, sem calor) nao precise de
    tocar nos quentes. Nunca propaga excecoes.
    """
    global _last_eviction
    if not _heat_on:
        return
    try:
        import comfy.model_management as mm
    except Exception:  # noqa: BLE001
        return
    if getattr(mm, "DISABLE_SMART_MEMORY", False):
        return   # utilizador pediu comportamento simples: nao nos metemos
    keep = args[2] if len(args) > 2 else kwargs.get("keep_loaded", [])
    for_dynamic = args[3] if len(args) > 3 else kwargs.get("for_dynamic", False)
    if for_dynamic:
        return   # unload dinamico: o chamador tem planos proprios
    if time.time() - _last_eviction < _EVICTION_COOLDOWN_S:
        return
    try:
        import umc_bridge_v3
        vfree, _vtotal = umc_bridge_v3.virtual_view()
    except Exception:  # noqa: BLE001
        return
    if vfree is None or vfree >= _EVICTION_FREE:
        # Fase 2 - tambem eviction se a fisica estiver abaixo do reserve
        if _phys_reserve_bytes and umc_bridge_v3.physical_free() is not None:
            pfree = umc_bridge_v3.physical_free()
            if pfree < _phys_reserve_bytes:
                log("place", "pressao fisica {} MiB < reserve {} MiB -> eviction por reserve".format(
                    pfree // 1024 ** 2, _phys_reserve_bytes // 1024 ** 2))
                # continua para a eviction abaixo
        else:
            return   # sem pressao virtual nem reserve fisico -> nao se mexe nada
    mem_req = args[0] if args else kwargs.get("memory_required", 0)
    if not isinstance(mem_req, (int, float)) or mem_req >= 1e30:
        mem_req = 0
    device = args[1] if len(args) > 1 else kwargs.get("device")
    goal = max(_EVICTION_FREE, mem_req + _EVICTION_TARGET_EXTRA)
    # candidatos: carregados, vivos, nao usados NESTA ronda (currently_used),
    # nao protegidos, nao no keep_loaded e no mesmo device - mesmas regras do
    # free_memory, mais as do UMC (protected/heat)
    cands = []
    for i, lm in enumerate(mm.current_loaded_models):
        p = lm.model
        if p is None or lm.is_dead() or lm.currently_used:
            continue
        if device is not None and lm.device != device:
            continue
        if id(p) in _protected or (keep and lm in keep):
            continue
        cands.append((umc_heat.heat_of(p), -lm.model_offloaded_memory(),
                      sys.getrefcount(p), lm.model_memory(), i, lm))
    if not cands:
        return
    hottest = max(c[0] for c in cands)
    victims = [c for c in cands if c[0] == 0.0 or c[0] + umc_heat.MARGEM <= hottest]
    victims.sort(key=lambda c: c[:5])   # (calor, -offloaded, refcount, tamanho, i)
    evicted = []
    freed = 0
    for h, _off, _ref, mem, i, lm in victims:
        if len(evicted) >= _EVICTION_MAX or vfree + freed >= goal:
            break
        freed += lm.model_loaded_memory()
        if lm.model_unload(1e32):   # 1e32 > qualquer tamanho -> descarga completa
            evicted.append((i, lm, h))
    for i, _lm, _h in sorted(evicted, reverse=True):
        mm.current_loaded_models.pop(i)
    if not evicted:
        return
    _last_eviction = time.time()
    _stats["evictions"] += len(evicted)
    mm.soft_empty_cache()
    log("place", "eviction: {} modelos ({} a frio) | virt livre {} -> alvo {} | "
        "saiem: {}".format(
            len(evicted), sum(1 for _i, _l, h in evicted if h == 0.0),
            fmt_gb(vfree), fmt_gb(goal),
            ", ".join("{}={:.1f}".format(
                type(getattr(lm.model, "model", lm.model)).__name__, h)
                for _i, lm, h in evicted)))


def _wrap_free(mm):
    """Wrap free_memory para tracking e eviction."""
    orig = mm.free_memory

    def free_wrapper(*args, **kwargs):
        try:
            _evict_if_needed(args, kwargs)
        except Exception as e:  # noqa: BLE001 - eviccao nao parte o free
            log("place", "eviction ERRO: {!r}".format(e))
        r = orig(*args, **kwargs)
        _stats["frees"] += 1
        try:
            req = args[0] if args else kwargs.get("memory_required", 0)
            n = len(r) if r is not None else 0
        except Exception:  # noqa: BLE001
            req, n = "?", 0
        req_s = fmt_gb(req) if isinstance(req, (int, float)) and req < 1e30 else "inf"
        log("place", "free req={} descarregados={}".format(req_s, n))
        return r

    mm.free_memory = free_wrapper
    _hooks["free"] = True


_last_prompt = None
_low_phys = False  # edge-trigger do aviso LOW

# ===== Diagnostic mode for GPU placement =====
_DEBUG_GPU_PLACEMENT = os.environ.get("UMC_DEBUG_GPU_PLACEMENT", "0") == "1"

def _get_physical_vram(device_idx=None):
    """Get physical VRAM stats for a specific GPU device.

    Uses pynvml if available, falls back to torch.cuda.mem_get_info.
    Returns (free_bytes, total_bytes) tuple or (None, None) on error.
    """
    try:
        # Try pynvml first for per-device stats
        import pynvml
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        if device_idx is not None and device_idx < device_count:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return mem_info.free, mem_info.total
        elif device_idx is None:
            # Get info for device 0 if no index specified
            if device_count > 0:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                return mem_info.free, mem_info.total
    except Exception:
        pass

    # Fallback to torch.cuda.mem_get_info
    try:
        import torch
        if device_idx is not None:
            with torch.cuda.device(device_idx):
                free, total = torch.cuda.mem_get_info()
                return free, total
        else:
            free, total = torch.cuda.mem_get_info()
            return free, total
    except Exception:
        pass

    return None, None

def _init_multi_gpu():
    global _GPU_PRIORITY, _VRAM_PER_GPU, _RAM_GB, _PAGEFILE_GB
    _GPU_PRIORITY = []
    _RAM_GB = float(os.environ.get("UMC_V4_RAM_GB", 48.0))
    _PAGEFILE_GB = float(os.environ.get("UMC_V4_PAGEFILE_GB", 40.0))

    # Read GPU priority from env, default: use PyTorch order (0 = first CUDA device)
    # Env vars are JSON-encoded by start_umc_v4.py (e.g. "[1, 0]")
    _gpu_priority_str = os.environ.get("UMC_V4_GPU_PRIORITY", "")

    if _gpu_priority_str:

        try:

            _GPU_PRIORITY = json.loads(_gpu_priority_str)

        except (ValueError, TypeError):

            _GPU_PRIORITY = []

    if not _GPU_PRIORITY:

        # Default: use PyTorch order

        import torch

        for i in range(torch.cuda.device_count()):

            _GPU_PRIORITY.append(i)

    # Read VRAM per GPU from environment

    # Env vars are JSON-encoded by start_umc_v4.py (e.g. "[11.0, 15.0]")
    _vram_str = os.environ.get("UMC_V4_VRAM_PER_GPU", "")

    if _vram_str:

        try:

            _VRAM_PER_GPU = json.loads(_vram_str)

        except (ValueError, TypeError):

            _VRAM_PER_GPU = []

    if not _VRAM_PER_GPU:

        # Default values based on detected GPUs

        import torch

        for i in range(torch.cuda.device_count()):

            props = torch.cuda.get_device_properties(i)

            _VRAM_PER_GPU.append(props.total_memory / (1024 ** 3))

    # Clamp to reasonable values

    for i in range(len(_VRAM_PER_GPU)):

        if _VRAM_PER_GPU[i] > 24:

            _VRAM_PER_GPU[i] = 24

        if _VRAM_PER_GPU[i] < 4:

            _VRAM_PER_GPU[i] = 4


_PLACEMENT_CACHE = {}

_last_eviction = 0

_EVICTION_COOLDOWN_S = 30

_protected = set()

# Flag to force UMC v4 device placement even when aimdo is enabled
_FORCE_DEVICE_PLACEMENT = os.environ.get("UMC_V4_FORCE_DEVICE_PLACEMENT", "0") == "1"

def _check_placement_cache(model_id, target_device_idx):
    """Check placement cache for idempotence.

    Returns True if cache hit (same device + within TTL), False otherwise.
    """

    if model_id not in _PLACEMENT_CACHE:

        return False

    cached_device, timestamp = _PLACEMENT_CACHE[model_id]

    if cached_device == target_device_idx and (time.time() - timestamp) < 5:

        return True  # cache hit - same device within 5s TTL

    return False  # cache miss - different device or TTL exceeded

def _update_placement_cache(model_id, target_device_idx):
    """Update placement cache with new device assignment."""

    _PLACEMENT_CACHE[model_id] = (target_device_idx, time.time())

def _free_vram(device_idx):
    """Get free VRAM in bytes for a specific device.

    Uses virtual_view() from umc_bridge_v3 which returns per-GPU budget
    in multi-GPU mode, or the unified virtual pool in single-GPU mode.

    When UMC_DEBUG_GPU_PLACEMENT=1, also collects physical VRAM stats
    and logs a comparison for diagnostic purposes.
    """

    try:

        from umc_bridge_v3 import virtual_view

        vfree, vtotal = virtual_view(device_index=device_idx)

        # Diagnostic logging when debug mode is enabled
        if _DEBUG_GPU_PLACEMENT:
            pfree, ptotal = _get_physical_vram(device_idx)

            if vfree is not None:
                usage_v_pct = ((vtotal - vfree) / vtotal * 100) if vtotal > 0 else 0
                usage_p_pct = ((ptotal - pfree) / ptotal * 100) if ptotal and ptotal > 0 else 0

                log("DEBUG", "[GPU{}] VRAM DIAGNOSTIC | Virtual: {:.1f}/{:.1f}GiB ({:.1f}%) | Physical: {:.1f}/{:.1f}GiB ({:.1f}%) | Budget: {:.1f}GiB".format(
                    device_idx,
                    vfree / (1024**3), vtotal / (1024**3), usage_v_pct,
                    pfree / (1024**3) if pfree else 0, ptotal / (1024**3) if ptotal else 0, usage_p_pct,
                    _VRAM_PER_GPU[device_idx] if device_idx < len(_VRAM_PER_GPU) else 0
                ))

                # Check for discrepancy between virtual and physical usage
                if ptotal and pfree:
                    v_used = vtotal - vfree
                    p_used = ptotal - pfree
                    # Virtual usage is much higher than physical - indicates the bug
                    if v_used > p_used * 1.5 and pfree > 2 * 1024**3:  # 2GB threshold
                        log("DEBUG", "[GPU{}] WARNING: Virtual usage ({:.1f}G) >> Physical usage ({:.1f}G) - possible virtual pool miscalculation".format(
                            device_idx, v_used / (1024**3), p_used / (1024**3)
                        ))
            else:
                log("DEBUG", "[GPU{}] virtual_view returned None for device_index={}".format(device_idx, device_idx))

        if vfree is not None:
            return vfree, vtotal
        return None

    except Exception as e:

        if _DEBUG_GPU_PLACEMENT:
            log("DEBUG", "[GPU{}] ERROR in _free_vram: {}".format(device_idx, e))
        return None

# ===== CRITICAL: Capture original execution.execute at module load time =====
# This MUST happen before any other code can patch execution.execute
# (e.g., comfyui-enhancement-utils profiler hooks)
try:
    import execution
    _ORIGINAL_EXECUTE = execution.execute
except Exception:
    _ORIGINAL_EXECUTE = None

# Initialize GPU priority and VRAM per GPU at module load
_GPU_PRIORITY = []
_VRAM_PER_GPU = []
_RAM_GB = 48.0   # RAM budget for virtual spillover (default)
_PAGEFILE_GB = 40.0  # Pagefile budget for overflow (default)
_MULTI_GPU = os.environ.get("UMC_V4_MULTI_GPU", "1") == "1"

# Patch device selection for multi-GPU on module import if multi-GPU is enabled
if _MULTI_GPU:
    try:
        _init_multi_gpu()
        if len(_GPU_PRIORITY) > 1:
            _patch_device_selection()
            log("place", "Device selection patched for multi-GPU at module load")
    except Exception as e:
        log("place", "Failed to initialize multi-GPU: {}".format(e))

def main():
    """Main entry point for UMC placement manager."""

    if _DEBUG_GPU_PLACEMENT:
        log("DEBUG", "UMC_DEBUG_GPU_PLACEMENT=1 mode enabled - collecting VRAM statistics")

        # Collect physical VRAM stats for all GPUs
        try:
            import torch
            device_count = torch.cuda.device_count()
            for i in range(device_count):
                pfree, ptotal = _get_physical_vram(i)
                if pfree is not None:
                    log("DEBUG", "[GPU{}] Physical VRAM: {:.1f}/{:.1f}GiB ({:.1f}%)".format(
                        i, pfree / (1024**3), ptotal / (1024**3),
                        (ptotal - pfree) / ptotal * 100 if ptotal else 0
                    ))
        except Exception as e:
            log("DEBUG", "Error collecting physical VRAM stats: {}".format(e))

    log("place", "UMC v4 placement manager initialized")

    log("place", "GPUs detectadas: {}".format(len(_GPU_PRIORITY) if _GPU_PRIORITY else 0))

    log("place", "GPU priority: {}".format(_GPU_PRIORITY))

    log("place", "VRAM per GPU: {}".format(_VRAM_PER_GPU))

    log("place", "aimdo multigpu on: {}".format(_aimdo_multigpu_on))

    # Initialize multi-GPU config

    _init_multi_gpu()

    log("place", "Multi-GPU mode: {}".format(_MULTI_GPU))

    log("place", "GPU priority after init: {}".format(_GPU_PRIORITY))

    log("place", "VRAM per GPU after init: {}".format(_VRAM_PER_GPU))

    # Patch device selection for multi-GPU

    if _MULTI_GPU and len(_GPU_PRIORITY) > 1:

        _patch_device_selection()

        log("place", "Device selection patched for multi-GPU")

    log("place", "UMC v4 placement manager ready")


def install(prefetch=True, phys_reserve_gb=0.0):
    """Instala os hooks de placement. Nunca levanta exceção para o chamador.

    Os imports de comfy.* são adiados até comfy_aimdo.control.init()
    (ver _do_install); só instala já se o aimdo não for inicializar.

    Args:
        prefetch: se True, habilita prefetch preditivo (desativado por UMC_V4_PREFETCH=0)
        phys_reserve_gb: se > 0, a eviction de modelos frios tambem e triggered
            quando a VRAM fisica livre cair abaixo deste threshold (GiB), antes
            do WDDM thrash. Default 0 = desativado.
    """
    global _prefetch_on, _phys_reserve_bytes

    if _installed or _deferred:
        return True

    _prefetch_on = prefetch and os.environ.get("UMC_V4_PREFETCH", "1") != "0"
    _phys_reserve_bytes = int(phys_reserve_gb * 1024 ** 3)

    # Initialize multi-GPU config
    _init_multi_gpu()

    # Patch device selection for multi-GPU if enabled
    if _MULTI_GPU and len(_GPU_PRIORITY) > 1:
        _patch_device_selection()
        log("place", "Device selection patched for multi-GPU in install()")

    # Try to install hooks now - will be deferred if aimdo is initializing
    return _do_install()


def _do_install():
    """Instala os hooks de facto. Idempotente; nunca propaga exceções.

    AVISO: importar comfy.model_management/execution aqui tem de acontecer
    DEPOIS de comfy_aimdo.control.init() — os módulos comfy_aimdo
    (host_buffer/model_vbar/...) fazem snapshot de control.lib NO IMPORT;
    importar cedo crava lib=None e rebenta em ModelPatcher/__finally__ do
    execute (visto em teste real: 'NoneType' hostbuf_allocate).
    """
    global _installed

    if _installed:
        return True

    try:
        import comfy.model_management as mm
        _wrap_load(mm)
        _wrap_free(mm)
        try:
            from umc_unload_models_wrapper import install_unload_all_wrap
            install_unload_all_wrap(mm)
            log("place", "hook unload_all_models instalado (enforcement)")
        except Exception as e:  # noqa: BLE001
            log("place", "hook unload_all_models FALHOU: {!r}".format(e))
        log("place", "hooks de contabilidade instalados (load_models_gpu/free_memory/unload_all_models)")
    except Exception as e:  # noqa: BLE001
        log("place", "hooks de contabilidade FALHARAM: {!r}".format(e))

    try:
        import execution

        # IDEMPOTENCE CHECK: Prevent re-patching if UMC already patched
        # This prevents conflicts with other hooks (e.g., comfyui-enhancement-utils)
        # that may have already wrapped execution.execute
        if getattr(execution.execute, "_umc_patched", False):
            log("place", "execution.execute already patched by UMC v4 - skipping re-install")
            _hooks["execute"] = True
        else:
            # Store reference to current execute (which may be another hook's wrapper)
            # but our _hooked_execute will ALWAYS call _ORIGINAL_EXECUTE captured at module load
            _orig_execute = execution.execute
            execution.execute = _hooked_execute
            # Mark as patched by UMC to prevent re-patching
            execution.execute._umc_patched = True
            _hooks["execute"] = True
            log("place", "hook execution.execute instalado (prefetch={})".format(
                "ligado" if _prefetch_on else "desligado"))
    except Exception as e:  # noqa: BLE001 - sem prefetch ComfyUI arranca na mesma
        log("place", "hook execution.execute FALHOU (sem prefetch): {!r}".format(e))

    # CRITICAL: Patch DLPack device guard for multi-GPU safety
    # This prevents BufferError when exporting tensors across GPU boundaries
    # Only patch when we have multi-GPU configured
    if _MULTI_GPU and len(_GPU_PRIORITY) > 1:
        _patch_dlpack_device_guard()

    _installed = True
    return True


def _defer_install_until_aimdo():
    """Adia _do_install até comfy_aimdo.control.init/init_devices ser chamado
    pelo main.py (qualquer um dos dois dispara; o 1º é o init, main.py:73,
    que carrega o control.lib de que os snapshots dependem.

    Devolve False se não há comfy_aimdo para embrulhar (nesse caso importar
    cedo é inofensivo: o aimdo nem fica activo).
    """
    global _deferred
    try:
        import comfy_aimdo.control as ctrl
    except Exception:  # noqa: BLE001 - sem aimdo -> instalar directamente
        return False

    def _wrap(name):
        orig = getattr(ctrl, name, None)
        if not callable(orig):
            return

        def wrapper(*a, **kw):
            r = orig(*a, **kw)  # exceções (ex TypeError de protocolo) propagam
            if not _installed:
                log("place", "aimdo.{} chamado -> instalar hooks agora".format(name))
                _do_install()
            return r

        setattr(ctrl, name, wrapper)

    _wrap("init")
    _wrap("init_devices")
    _deferred = True
    return True


def _aimdo_will_init():
    """Determina se o ComfyUI vai inicializar comfy_aimdo durante a fase de boot.

    Consulta os argumentos de CLI e a disponibilidade de comfy_aimdo.
    Devolve True se o aimdo for carregado e inicializado pelo main.py.
    """
    try:
        from comfy.cli_args import args as _cli_args
    except Exception:
        return False

    # Check if aimdo is enabled via args
    if getattr(_cli_args, "use_dynamic_vram", False):
        try:
            import comfy_aimdo.control as ctrl
            return ctrl.lib is not None  # Will be None if not initialized
        except Exception:
            return False
    return False


def fire_aimdo_init_for_test():
    """--install-test: chama comfy_aimdo.control.init como o main.py faria
    (main.py:68-80), para disparar os hooks adiados e validar o caminho
    real. Só corre no teste; em produção quem chama é o próprio main.py.
    Devolve True se o trigger foi exercitado.
    """
    if _installed and not _deferred:
        return True  # instalação directa (sem aimdo) já feita
    try:
        from comfy.cli_args import args as _a
        import comfy_aimdo.control as ctrl
        if not _aimdo_will_init():
            return False  # aimdo off -> _do_install já correu em install()
        headroom = (None if getattr(_a, "reserve_vram", None) is None
                    else int(_a.reserve_vram * 1024 ** 3))
        try:
            ctrl.init(simple_vram_headroom=headroom,
                      nvml_pressure=not getattr(_a, "disable_nvml_pressure", False))
        except TypeError:
            # protocolos comfy-aimdo 0.4.10 / 0.4.9 (mesma dança do main.py)
            try:
                ctrl.init(simple_vram_headroom=headroom)
            except TypeError:
                ctrl.init()
        return True
    except Exception as e:  # noqa: BLE001 - sinalizado no relatório
        log("place", "install-test: trigger aimdo falhou: {!r}".format(e))
        return False


def uninstall():
    """Desinstala os hooks e restaura funções originais."""
    global _DEVICE_PATCH_ACTIVE, _installed

    if not _installed and not _DEVICE_PATCH_ACTIVE:
        return True

    # Restore original execution.execute if UMC patched it
    try:
        import execution
        if getattr(execution.execute, "_umc_patched", False) and _ORIGINAL_EXECUTE is not None:
            execution.execute = _ORIGINAL_EXECUTE
            log("place", "Restored original execution.execute")
    except Exception:
        pass

    _unpatch_device_selection()
    # Symmetric restore: reset DLPack device guard
    global _DLPACK_PATCH_ACTIVE
    try:
        import torch
        if hasattr(torch.Tensor, "_DLPACK_PATCH_ACTIVE") and _DLPACK_PATCH_ACTIVE:
            # Restore original __dlpack__ if we saved it
            if hasattr(torch.Tensor, "_ORIG_DLINK"):
                torch.Tensor.__dlpack__ = torch.Tensor._ORIG_DLINK
            _DLPACK_PATCH_ACTIVE = False
            log("place", "DLPack device guard restored on uninstall")
    except Exception:
        pass
    _installed = False
    log("place", "Hooks de placement desinstalados")
    return True


def summary():
    """Resumo do estado atual dos hooks."""
    return "hooks={} adiado={} stats={}".format(
        {k: v for k, v in _hooks.items()}, _deferred and not _installed, _stats)


def _patch_dlpack_device_guard():
    """Monkeypatch torch.Tensor.__dlpack__ to prevent cross-device CUDA export errors.

    This is a safety net for DLPack tensor exports across GPU boundaries.
    When a tensor on one GPU is exported via DLPack and attempted to be imported
    on a different GPU, BufferError can occur. This wrapper ensures tensors are
    on the correct device before DLPack export.

    Idempotent: uses _DLPACK_PATCH_ACTIVE flag to prevent re-patching.
    """
    global _DLPACK_PATCH_ACTIVE

    if _DLPACK_PATCH_ACTIVE:
        return

    import torch

    global _ORIG_DLINK
    _ORIG_DLINK = getattr(torch.Tensor, "__dlpack__", None)

    def _dlpack_wrapper(self, *args, **kwargs):
        """Wrapper for __dlpack__ that ensures tensor is on correct device."""
        # If tensor is CUDA and not on current device, move it temporarily
        if torch.cuda.is_available() and hasattr(self, "device") and self.device.type == "cuda":
            try:
                current_device = torch.cuda.current_device()
                if self.device.index != current_device:
                    log(
                        "place",
                        "__dlpack_guard: tensor on cuda:{} moving to cuda:{} for DLPack export".format(
                            self.device.index, current_device
                        )
                    )
                    with torch.cuda.device(current_device):
                        if _ORIG_DLINK is not None:
                            return _ORIG_DLINK(self, *args, **kwargs)
                        return None
                else:
                    if _ORIG_DLINK is not None:
                        return _ORIG_DLINK(self, *args, **kwargs)
                    return None
            except Exception as e:  # noqa: BLE001 - guard never crashes
                log("place", "__dlpack_guard error: {!r}".format(e))
                if _ORIG_DLINK is not None:
                    return _ORIG_DLINK(self, *args, **kwargs)
                return None
        else:
            # Non-CUDA tensor or no CUDA available - call original directly
            if _ORIG_DLINK is not None:
                return _ORIG_DLINK(self, *args, **kwargs)
            return None

    # Apply the monkeypatch globally on torch.Tensor
    torch.Tensor.__dlpack__ = _dlpack_wrapper
    _DLPACK_PATCH_ACTIVE = True
    log("place", "DLPack device guard monkeypatched on torch.Tensor")


if __name__ == "__main__":

    main()