"""UMC v4 - launcher do ComfyUI com bridge dual-track + placement/prefetch.

Contrato de linha de comandos igual ao start_umc_v2 (mesmos --umc-* e
passthrough para o main.py), acrescentado de:
  --no-prefetch    desliga o prefetch preditivo
  --install-test   instala bridge+placement, imprime diagnóstico e sai

Ordem crítica (invariantes UMC):
  argv final -> env (antes do torch) -> bridge.install (antes de torch.cuda)
  -> cli_args parseado (ANTES de importar execution, senão main.py ficava
  sem as flags) -> placement.install -> runpy main.py.
"""
import argparse
import os
import runpy
import sys


def _parse_gpu_priority(s):
    """Parse GPU priority list from string like '0,1' -> [0, 1]"""
    try:
        return [int(x.strip()) for x in s.split(",") if x.strip()]
    except ValueError:
        return None


def _parse_vram_per_gpu(s, priority_len):
    """Parse VRAM per GPU from string like '15,10' -> [15.0, 10.0]"""
    try:
        vals = [float(x.strip()) for x in s.split(",") if x.strip()]
        if len(vals) != priority_len:
            return None
        return vals
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser(description="UMC v4 launcher para ComfyUI")
    parser.add_argument("--umc-vram", type=float, default=48.0, help="Virtual VRAM limit in GB (single GPU or first GPU in priority list)")
    parser.add_argument("--umc-ram", type=float, default=48.0, help="RAM limit in GB")
    parser.add_argument("--umc-pagefile", type=float, default=40.0, help="Pagefile limit in GB")
    parser.add_argument("--umc-priority", type=str, default="balanced",
                        help="balanced | max-performance | max-capacity")
    parser.add_argument("--umc-phys-reserve", type=float, default=0.0,
                        help="Physical VRAM reserve in GiB (0 = desativado; eviction de modelos frios quando livre < este valor, antes do WDDM thrash)")
    parser.add_argument("--umc-gpu-priority", type=str, default="0,1",
                        help="Comma-separated GPU device indices in priority order (e.g., '0,1'). Default uses all GPUs in PyTorch order.")
    parser.add_argument("--umc-vram-per-gpu", type=str, default=None,
                        help="Comma-separated VRAM budget in GB per GPU, matching --umc-gpu-priority order (e.g., '15,10'). If not set, uses --umc-vram for first GPU and proportional for others.")
    parser.add_argument("--umc-multi-gpu", action="store_true", default=None,
                        help="Enable multi-GPU support (auto-enabled if >1 GPU detected)")
    parser.add_argument("--no-multi-gpu", action="store_true", default=False,
                        help="Force disable multi-GPU support")
    parser.add_argument("--comfyui-dir", type=str, required=True, help="Path to ComfyUI directory")
    parser.add_argument("--no-prefetch", action="store_true",
                        help="desliga o prefetch preditivo (ou env UMC_V4_PREFETCH=0)")
    parser.add_argument("--install-test", action="store_true",
                        help="instalar hooks, diagnosticar e sair sem arrancar ComfyUI")
    parser.add_argument("--aimdo-force", action="store_true", default=False,
                        help="Força o UMC v4 a ignorar a deteccao de AIMDO e controlar device placement propriamente (padrao: respeita aimdo_enabled se estiver ativo)")
    args, comfy_args = parser.parse_known_args()

    this_dir = os.path.dirname(os.path.abspath(__file__))
    main_py = os.path.join(args.comfyui_dir, "main.py")
    if not os.path.exists(main_py):
        print("[UMC v4] ERROR: main.py nao encontrado em {}".format(main_py))  # noqa: T201
        sys.exit(1)

    # Add this_dir to path for umc_common import
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)

    # ===== Multi-GPU configuration (Passo 1) =====
    import torch
    from umc_common import log
    gpu_count = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    gpu_props = [torch.cuda.get_device_properties(i) for i in range(gpu_count)]
    gpu_phys_vram = [props.total_memory for props in gpu_props]
    log("start", "GPUs detectadas ({}): {}".format(gpu_count, gpu_names))
    # BUG 4 FIX: Log explicit index->GPU mapping (PyTorch order) to confirm
    for i in range(gpu_count):
        log("start", "  cuda:{} = {} (phys VRAM: {:.2f} GB)".format(
            i, gpu_names[i], gpu_phys_vram[i] / 1024**3))

    # Parse GPU priority list
    priority_list = _parse_gpu_priority(args.umc_gpu_priority)
    if priority_list is None:
        print("[UMC v4] ERROR: --umc-gpu-priority invalido: '{}'".format(args.umc_gpu_priority))
        sys.exit(1)
    # Validate indices
    for idx in priority_list:
        if idx < 0 or idx >= gpu_count:
            print("[UMC v4] ERROR: GPU index {} fora do intervalo (0-{})".format(idx, gpu_count - 1))
            sys.exit(1)

    # Determine if multi-GPU is enabled
    multi_gpu_enabled = False
    if args.no_multi_gpu:
        multi_gpu_enabled = False
    elif args.umc_multi_gpu is True:
        multi_gpu_enabled = True
    elif gpu_count > 1:
        multi_gpu_enabled = True  # auto-enable if >1 GPU
    else:
        multi_gpu_enabled = False

    if multi_gpu_enabled and len(priority_list) < 2:
        print("[UMC v4] WARNING: multi-GPU ligado mas so {} GPU na prioridade; desligando multi-GPU".format(len(priority_list)))
        multi_gpu_enabled = False

    # Parse VRAM per GPU
    vram_per_gpu = None
    if multi_gpu_enabled:
        if args.umc_vram_per_gpu:
            vram_per_gpu = _parse_vram_per_gpu(args.umc_vram_per_gpu, len(priority_list))
            if vram_per_gpu is None:
                print("[UMC v4] ERROR: --umc-vram-per-gpu invalido ou tamanho nao corresponde a prioridade ({} GPUs)".format(len(priority_list)))
                sys.exit(1)
        else:
            # Default: first GPU gets --umc-vram, others get proportional based on physical VRAM
            vram_per_gpu = []
            total_phys = 0
            for idx in priority_list:
                props = torch.cuda.get_device_properties(idx)
                total_phys += props.total_memory
            for idx in priority_list:
                props = torch.cuda.get_device_properties(idx)
                share = props.total_memory / total_phys if total_phys > 0 else 1.0 / len(priority_list)
                vram_per_gpu.append(args.umc_vram * share)
            log("start", "VRAM per GPU (auto): {}".format([round(v, 1) for v in vram_per_gpu]))
    else:
        # Single GPU mode: use legacy --umc-vram for the first (default) GPU
        vram_per_gpu = [args.umc_vram] if gpu_count > 0 else []

    # Pass multi-GPU config via environment for bridge/placement to pick up
    import json
    os.environ["UMC_V4_GPU_PRIORITY"] = json.dumps(priority_list)
    os.environ["UMC_V4_VRAM_PER_GPU"] = json.dumps(vram_per_gpu)
    os.environ["UMC_V4_MULTI_GPU"] = "1" if multi_gpu_enabled else "0"
    # Flag to force UMC v4 to ignore aimdo_enabled and control device placement
    os.environ["UMC_V4_FORCE_DEVICE_PLACEMENT"] = "1" if args.aimdo_force else "0"
    log("start", "Multi-GPU: {} | Priority: {} | VRAM/GPU: {}".format(
        "ON" if multi_gpu_enabled else "OFF", priority_list, [round(v, 1) for v in vram_per_gpu]))
    log("start", "Force device placement: {} (aimdo_force={})".format(
        "ON" if args.aimdo_force else "OFF (respects aimdo_enabled)", args.aimdo_force))

    # O argv tem de ficar EXATAMENTE como o main.py o veria ANTES de qualquer
    # import que toque em comfy.cli_args (o parse acontece no import; se
    # acontecesse com args default, as flags do ComfyUI perderam-se tudo).
    sys.argv = [main_py] + comfy_args

    # Ambiente antes de o torch ser importado (regras v2).
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    os.environ.pop("PYTORCH_ALLOC_CONF", None)
    os.environ["DISABLE_SAGEATTENTION"] = "1"
    os.environ["UMC_V2"] = "1"

    # v2 só metia os scripts no path; o v3 importa comfy.* cedo (hooks), por
    # isso a raiz do ComfyUI também. this_dir por último fica em sys.path[0].
    for p in (args.comfyui_dir, this_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    # 1. Bridge ANTES de qualquer operação torch.cuda.
    import umc_bridge_v3

    dll_dir = os.path.join(args.comfyui_dir, "umc", "build")
    # Use first GPU VRAM for bridge (it manages the unified virtual pool)
    bridge_vram = vram_per_gpu[0] if vram_per_gpu else args.umc_vram
    ok = umc_bridge_v3.install(
        dll_dir=dll_dir if os.path.isdir(dll_dir) else None,
        vram_gb=bridge_vram,
        ram_gb=args.umc_ram,
        pagefile_gb=args.umc_pagefile,
        priority=args.umc_priority,
        phys_reserve_gb=args.umc_phys_reserve,
        gpu_priority=priority_list if multi_gpu_enabled else None,
        vram_per_gpu=vram_per_gpu if multi_gpu_enabled else None,
    )
    if not ok:
        print("[UMC v4] ERROR: instalacao do bridge falhou")  # noqa: T201
        sys.exit(3)

    # VRAM física no arranque (sinal honesto da Fase 1/3); LOW se < 512 MiB.
    from umc_common import log
    # Check primary GPU (first in priority list)
    primary_gpu = priority_list[0] if priority_list else 0
    pfree = umc_bridge_v3.physical_free(primary_gpu)
    if pfree is not None:
        msg = "{} MiB de VRAM fisicos livres no arranque (cuda:{})".format(pfree // 1024 ** 2, primary_gpu)
        log("start", ("LOW: " if pfree < 512 * 1024 ** 2 else "") + msg)

    # 2. cli_args com o argv final, antes de importar execution (que o lê).
    import comfy.options
    comfy.options.enable_args_parsing()
    try:
        import comfy.cli_args  # noqa: F401
    except SystemExit:
        print("[UMC v4] ERROR: argumentos recusados pelo ComfyUI (ver mensagem acima)")  # noqa: T201
        sys.exit(4)

    # Com UMC o backend tem de ser sempre o pluggable, mas o cuda_malloc.py do
    # ComfyUI (>= 0.34) ja nao honra a env UMC_V2 e, quando o argv vem SEM
    # --disable-cuda-malloc (ex.: UMCv3.exe de duplo-clique), força
    # PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync depois do bridge instalado.
    # O torch re-parseia a config em runtime (ex.: torch.istft, SAM3) e faz
    # assert "cudaMallocAsync != pluggable" contra o allocator do UMC.
    comfy.cli_args.args.disable_cuda_malloc = True

    # 3. Placement: contabilidade de loads + prefetch preditivo.
    import umc_placement
    umc_placement.install(prefetch=not args.no_prefetch, phys_reserve_gb=args.umc_phys_reserve)

    if args.install_test:
        # Dispara o trigger adiado (mesma chamada que o main.py:68-80 faria)
        # para validar o caminho real de instalação diferida dos hooks.
        umc_placement.fire_aimdo_init_for_test()
        import umc_diag
        dlls_ok = umc_diag.install_test_report(dll_dir=dll_dir if os.path.isdir(dll_dir) else None)
        print("[UMC v4] " + umc_placement.summary())  # noqa: T201
        hooks_ok = all(umc_placement._hooks.values())  # noqa: SLF001 - relatório do próprio módulo
        print("[UMC v4] INSTALL-TEST {}".format("OK" if (dlls_ok and hooks_ok) else "PARCIAL (ver linhas acima)"))  # noqa: T201
        sys.exit(0 if (dlls_ok and hooks_ok) else 6)

    runpy.run_path(main_py, run_name="__main__")


if __name__ == "__main__":
    main()
