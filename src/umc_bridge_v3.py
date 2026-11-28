"""UMC v4 - bridge Python para o PyTorch.

Baseado no umc_bridge v2 (já testado em produção nesta máquina) com a evolução
central da "Fase 1": contabilidade dual-track.

  - Visao VIRTUAL (48GB etc.) continua a ser reportada em mem_get_info para o
    ComfyUI admitir/carregar modelos maiores que a VRAM fisica -- NAO se muda a
    semantica de admissao do v2 (qualquer mudanca aqui altera a politica de
    load do comfy.model_management e tem de ser decidida com dados).
  - Visao FISICA (pynvml) passa a estar disponivel e exposta em
    physical_total/free/used() + nas chaves physical_bytes.* do memory_stats.
    E o sinal honesto que a Fase 3 (politica de calor) consome -- e as chaves
    heat_bytes.* (so leitura) expõem o calor agregado do umc_heat.

A camada nativa (allocator_v2.dll / umc_hook_v2.dll / VirtualGpuMemory.dll) é
reutilizada do UMC v2 -- nao há fonte nativa disponivel; vê README.md.
"""
import ctypes
import os

from umc_common import fmt_gb, log

_installed = False
_CORE = None      # VirtualGpuMemory.dll
_PHYS = None      # (pynvml, handle) ou None
_GPU_PRIORITY = None     # list of device indices in priority order
_VRAM_PER_GPU = None     # list of VRAM budgets in GB per GPU
_MULTI_GPU = False       # whether multi-GPU mode is enabled


def _init_multi_gpu():
    """Initialize multi-GPU config from environment (called lazily)."""
    global _GPU_PRIORITY, _VRAM_PER_GPU, _MULTI_GPU
    if _GPU_PRIORITY is not None:
        return
    import json
    import os
    env_priority = os.environ.get("UMC_V4_GPU_PRIORITY")
    env_vram = os.environ.get("UMC_V4_VRAM_PER_GPU")
    env_multi = os.environ.get("UMC_V4_MULTI_GPU")
    if env_priority and env_vram and env_multi == "1":
        try:
            _GPU_PRIORITY = json.loads(env_priority)
            _VRAM_PER_GPU = json.loads(env_vram)
            _MULTI_GPU = True
        except Exception:
            _MULTI_GPU = False
    else:
        _MULTI_GPU = False


def _gb(n):
    return int(n * 1024 ** 3)


def _strip_async_backend_env():
    """Remove tokens 'backend:...' do PYTORCH allocator config.

    Igual ao v2: o backend:cudaMallocAsync conflita com o pluggable allocator
    (torch faz assert no mismatch quando o config é re-analisado em runtime,
    ex. dentro de torch.istft).
    """
    for var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        val = os.environ.get(var)
        if not val:
            continue
        kept = [t for t in val.split(",") if t.strip() and not t.strip().lower().startswith("backend:")]
        os.environ[var] = ",".join(kept)


def resolve_dll_dir(explicit=None):
    """Procura os .dll nativos do UMC.

    Ordem: dir explícito -> env UMC_V4_DLL_DIR -> instalação UMC v2 junto do
    ComfyUI (produção) -> cópias locais conhecidas. Devolve None se não achar.
    """
    names = ("allocator_v2.dll", "umc_hook_v2.dll", "VirtualGpuMemory.dll")
    cands = []
    if explicit:
        cands.append(explicit)
    if os.environ.get("UMC_V4_DLL_DIR"):
        cands.append(os.environ["UMC_V4_DLL_DIR"])
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # UMC_v4_strata (ou _MEIPASS)
    cands += [
        os.path.join(os.getcwd(), "ComfyUI", "umc", "build"),
        os.path.join(base, "..", "ComfyUI", "umc", "build"),
        os.path.join(base, "build"),
        os.path.join(os.getcwd(), "build"),
    ]
    for c in cands:
        try:
            c = os.path.normpath(c)
        except OSError:
            continue
        if all(os.path.exists(os.path.join(c, n)) for n in names):
            return c
    return None


def _init_physical():
    """Arranca NVML para a visão física real (best-effort)."""
    global _PHYS
    if _PHYS is not None:
        return True
    try:
        import pynvml
        pynvml.nvmlInit()
        # Store pynvml module reference, handles will be obtained per-device
        _PHYS = (pynvml, None)
        return True
    except Exception as e:  # noqa: BLE001 - diagnóstico, nunca bloquear o arranque
        log("bridge", "pynvml indisponivel ({}); metrica fisica desativada".format(e))
        return False


def physical_total(device_index=0):
    if not _PHYS:
        return None
    try:
        pynvml = _PHYS[0]
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).total)
    except Exception:  # noqa: BLE001
        return None


def physical_free(device_index=0):
    if not _PHYS:
        return None
    try:
        pynvml = _PHYS[0]
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).free)
    except Exception:  # noqa: BLE001
        return None


def physical_used(device_index=0):
    t = physical_total(device_index)
    f = physical_free(device_index)
    if t is None or f is None:
        return None
    return t - f


def virtual_view(device_index=None):
    """(livre, total) da visão virtual que o UMC apresenta ao torch.
    Se device_index especificado em multi-GPU, retorna o budget virtual dessa GPU."""
    if _CORE is None:
        return None, None
    free_b = ctypes.c_size_t(0)
    total_b = ctypes.c_size_t(0)
    _CORE.umc_v2_mem_info(ctypes.byref(free_b), ctypes.byref(total_b))
    vfree, vtotal = free_b.value, total_b.value

    # Se multi-GPU e device especificado, clamp ao budget dessa GPU
    if device_index is not None and _MULTI_GPU and _GPU_PRIORITY and _VRAM_PER_GPU:
        try:
            pos = _GPU_PRIORITY.index(device_index)
            budget_b = int(_VRAM_PER_GPU[pos] * 1024 ** 3)
            used = vtotal - vfree
            # Free virtual para esta GPU = budget - usado (proporcional)
            # Nota: isto é uma aproximação pois o pool virtual é unificado
            free_clamped = max(0, budget_b - used)
            return free_clamped, budget_b
        except (ValueError, IndexError):
            pass
    return vfree, vtotal


def mem_view(device_index=None):
    """Mapa unificado das duas contabilidades (para diag/placement)."""
    vfree, vtotal = virtual_view(device_index)
    return {
        "physical_total": physical_total(device_index or 0),
        "physical_free": physical_free(device_index or 0),
        "virtual_total": vtotal,
        "virtual_free": vfree,
    }


def get_gpu_priority():
    """Returns the GPU priority list (device indices in priority order)."""
    return _GPU_PRIORITY


def get_vram_per_gpu():
    """Returns the VRAM budget per GPU in GB."""
    return _VRAM_PER_GPU


def is_multi_gpu():
    """Returns True if multi-GPU mode is enabled."""
    return _MULTI_GPU


def get_free_vram(device_index):
    """Returns free VRAM in bytes for a specific GPU device."""
    if _PHYS is None:
        return None
    try:
        pynvml = _PHYS[0]
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return info.free
    except Exception:
        return None


def get_total_vram(device_index):
    """Returns total VRAM in bytes for a specific GPU device."""
    if _PHYS is None:
        return None
    try:
        pynvml = _PHYS[0]
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return info.total
    except Exception:
        return None


def umc_hook_install_multi(gpu_priority, vram_per_gpu, ram_gb=48, pagefile_gb=40, priority=0, phys_reserve_mb=0):
    """Pure-Python multi-GPU hook installation.

    This function provides multi-GPU support when the native DLLs don't have
    umc_hook_install_multi. It sets up the environment for umc_placement.py
    to manage per-GPU memory budgets and device selection.

    Args:
        gpu_priority: list of device indices in priority order (e.g., [0, 1])
        vram_per_gpu: list of VRAM budgets in GB per GPU, matching gpu_priority order
        ram_gb: RAM budget for virtual spillover (default 48)
        pagefile_gb: pagefile budget for overflow (default 40)
        priority: 0=balanced, 1=max-performance, 2=max-capacity
        phys_reserve_mb: physical VRAM reserve threshold in MiB

    Returns True on success, False on failure.
    """
    global _GPU_PRIORITY, _VRAM_PER_GPU, _MULTI_GPU, _RAM_GB, _PAGEFILE_GB, _phys_reserve_bytes

    if not gpu_priority or not vram_per_gpu or len(gpu_priority) < 2:
        return False

    _GPU_PRIORITY = list(gpu_priority)
    _VRAM_PER_GPU = list(vram_per_gpu)
    _MULTI_GPU = True
    _RAM_GB = float(ram_gb)
    _PAGEFILE_GB = float(pagefile_gb)
    _phys_reserve_bytes = int(phys_reserve_mb * 1024 ** 2)

    log("bridge", "Python multi-GPU hooks installed: priority={}, vram={}".format(
        gpu_priority, vram_per_gpu))
    return True


def install(dll_dir=None, vram_gb=48, ram_gb=48, pagefile_gb=40, priority="balanced", phys_reserve_gb=0,
            gpu_priority=None, vram_per_gpu=None):
    """Instala o UMC v4: pluggable allocator + IAT hooks + mem_get_info fake.

    Tem de ser chamado ANTES de qualquer operação torch.cuda (mesma regra v2).

    Args:
        gpu_priority: list of device indices in priority order (e.g., [0, 1])
        vram_per_gpu: list of VRAM budgets in GB per GPU, matching gpu_priority order
    """
    global _installed, _CORE, _GPU_PRIORITY, _VRAM_PER_GPU, _MULTI_GPU
    if _installed:
        return True

    # Multi-GPU config (Passo 1)
    _init_multi_gpu()
    # Override with explicit args if provided
    if gpu_priority is not None:
        _GPU_PRIORITY = gpu_priority
    if vram_per_gpu is not None:
        _VRAM_PER_GPU = vram_per_gpu
    _MULTI_GPU = bool(_GPU_PRIORITY and _VRAM_PER_GPU and len(_GPU_PRIORITY) > 1)

    # Diz ao cuda_malloc.py do ComfyUI para não forçar backend:cudaMallocAsync.
    # Tem de ser antes do torch importar (mesma regra do v2).
    os.environ["UMC_V2"] = "1"
    _strip_async_backend_env()

    dll_dir = resolve_dll_dir(dll_dir)
    if dll_dir is None:
        log("bridge", "ERRO: DLLs nativas do UMC nao encontradas (use --dll-dir ou UMC_V4_DLL_DIR)")
        return False

    alloc_dll = os.path.join(dll_dir, "allocator_v2.dll")
    hook_dll = os.path.join(dll_dir, "umc_hook_v2.dll")
    core_dll = os.path.join(dll_dir, "VirtualGpuMemory.dll")
    log("bridge", "DLLs: {}".format(dll_dir))

    prio = {"balanced": 0, "max-performance": 1, "max-capacity": 2}.get(priority, 0)
    _init_physical()

    # 1. Pluggable allocator (antes de o CUDA ser tocado).
    import torch
    try:
        alloc = torch.cuda.memory.CUDAPluggableAllocator(alloc_dll, "umc_alloc", "umc_free")
        torch.cuda.memory.change_current_allocator(alloc)
    except Exception as e:  # noqa: BLE001 - degrada para o caminho v2+hooks
        log("bridge", "WARN: troca de pluggable allocator falhou: {}".format(e))

    # 2. IAT hooks (rede de segurança p/ chamadas CUDA fora do torch).
    hook = ctypes.CDLL(hook_dll)
    hook.umc_hook_install.argtypes = [ctypes.c_size_t] * 3 + [ctypes.c_int]
    hook.umc_hook_install.restype = ctypes.c_int

    # Pass multi-GPU config to hook if available
    if _MULTI_GPU and _GPU_PRIORITY and _VRAM_PER_GPU:
        # Calculate total VRAM for hook (unified virtual pool)
        total_vram_gb = sum(_VRAM_PER_GPU)
        # Check if hook has multi-GPU support function
        if hasattr(hook, 'umc_hook_install_multi'):
            hook.umc_hook_install_multi.argtypes = [
                ctypes.POINTER(ctypes.c_int),  # gpu_priority array
                ctypes.c_int,                   # num_gpus
                ctypes.POINTER(ctypes.c_size_t),  # vram_per_gpu array
                ctypes.c_size_t,                # ram_gb
                ctypes.c_size_t,                # pagefile_gb
                ctypes.c_int                    # priority
            ]
            hook.umc_hook_install_multi.restype = ctypes.c_int
            # Convert to ctypes arrays
            priority_arr = (ctypes.c_int * len(_GPU_PRIORITY))(*_GPU_PRIORITY)
            vram_arr = (ctypes.c_size_t * len(_VRAM_PER_GPU))(*[int(v * 1024**3) for v in _VRAM_PER_GPU])
            rc = hook.umc_hook_install_multi(priority_arr, len(_GPU_PRIORITY), vram_arr,
                                             _gb(ram_gb), _gb(pagefile_gb), prio)
            log("bridge", "IAT hooks (multi-GPU): {}".format("sim" if rc == 1 else "nao"))
        else:
            # Fallback to single-GPU hook with total VRAM
            rc = hook.umc_hook_install(_gb(total_vram_gb), _gb(ram_gb), _gb(pagefile_gb), prio)
            log("bridge", "IAT hooks (single-GPU fallback, total VRAM={:.1f}GB): {}".format(
                total_vram_gb, "sim" if rc == 1 else "nao"))
    else:
        # Single GPU mode
        rc = hook.umc_hook_install(_gb(vram_gb), _gb(ram_gb), _gb(pagefile_gb), prio)
        log("bridge", "IAT hooks: {}".format("sim" if rc == 1 else "nao (torch usa CUDA dinamico)"))

    # 3. Patch de mem_get_info -> visão virtual (mantém semântica v2 de admissão).
    # BUG 1 FIX: Respeitar device_index - cada GPU deve reportar o seu budget virtual,
    # não o pool virtual global. O ComfyUI chama mem_get_info(device) para popular
    # o bloco "Devices" do error report.
    _CORE = ctypes.CDLL(core_dll)
    _CORE.umc_v2_mem_info.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    _CORE.umc_v2_mem_info.restype = None

    def fake_mem_get_info(device=None):
        # Se device não especificado, usa device atual do torch
        if device is None:
            try:
                import torch
                device = torch.cuda.current_device()
            except Exception:
                device = 0
        # Em multi-GPU, cada GPU tem o seu budget virtual configurado
        _init_multi_gpu()
        if _MULTI_GPU and _GPU_PRIORITY and _VRAM_PER_GPU:
            try:
                # Encontrar posição deste device na priority list
                pos = _GPU_PRIORITY.index(device)
                budget_gb = _VRAM_PER_GPU[pos]
                budget_b = int(budget_gb * 1024 ** 3)
                # Retornar (free, total) baseado no budget virtual desta GPU
                # Usamos a visão virtual global para "free" mas clamp ao budget
                vfree, vtotal = virtual_view()
                if vtotal is not None and vfree is not None:
                    used = vtotal - vfree
                    # Free virtual = budget - usado (aproximado proporcionalmente)
                    # Melhor: delegar ao core DLL que sabe o estado por device
                    # Por enquanto, clamp ao budget desta GPU
                    free_clamped = max(0, budget_b - used)
                    return free_clamped, budget_b
            except (ValueError, IndexError):
                # Device não está na nossa priority list - retorna visão global
                pass
        return virtual_view()

    import torch.cuda.memory as cuda_memory
    cuda_memory.mem_get_info = fake_mem_get_info
    try:
        torch.cuda.mem_get_info = fake_mem_get_info
    except Exception:  # noqa: BLE001
        pass

    # 4. Enforcement wrappers: empty_cache + ipc_collect (CACHE_CLEAR / IPC_COLLECT).
    try:
        from umc_empty_cache_wrapper import install_empty_cache_wrap
        install_empty_cache_wrap()
    except Exception as e:  # noqa: BLE001
        log("bridge", "WARN: empty_cache wrap failed: {}".format(e))
    try:
        from umc_ipc_collect_wrapper import install_ipc_collect_wrap
        install_ipc_collect_wrap()
    except Exception as e:  # noqa: BLE001
        log("bridge", "WARN: ipc_collect wrap failed: {}".format(e))

    # 5. Shim de memory_stats (compat v2) + chaves physical_* honestas.
    _install_stats_shim(torch, cuda_memory)

    _installed = True
    mv = mem_view()
    log("bridge", "Virtual {} | Fisica {} (pynvml {}) | RAM {}GB | Pagefile {}GB | {}".format(
        fmt_gb(mv["virtual_total"]), fmt_gb(mv["physical_total"]),
        "ok" if _PHYS else "INDISPONIVEL", ram_gb, pagefile_gb, priority))
    return True


def _install_stats_shim(torch, cuda_memory):
    """memory_stats: semântica v2 (usado virtual) + entradas physical_* reais.

    Porque não substituímos tudo por números físicos já: o comfy.model_management
    lê 'reserved_bytes.all.current' em get_total_memory(); mudar aqui muda a
    política de admissão/unload do ComfyUI inteiro. É a Fase 3, com dados.
    """
    import collections

    # Lista completa do shim v2 (copiada verbatim do umc_bridge.py): qualquer
    # chave que o ComfyUI/nodes peçam a memory_stats() tem de existir, senão
    # KeyError em runtime. Nao encurtar.
    _STAT_KEYS = (
        "active.all.allocated", "active.all.current", "active.all.freed",
        "active.all.peak", "active.large_pool.allocated",
        "active.large_pool.current", "active.large_pool.freed",
        "active.large_pool.peak", "active.small_pool.allocated",
        "active.small_pool.current", "active.small_pool.freed",
        "active.small_pool.peak", "active_bytes.all.allocated",
        "active_bytes.all.current", "active_bytes.all.freed",
        "active_bytes.all.peak", "active_bytes.large_pool.allocated",
        "active_bytes.large_pool.current", "active_bytes.large_pool.freed",
        "active_bytes.large_pool.peak", "active_bytes.small_pool.allocated",
        "active_bytes.small_pool.current", "active_bytes.small_pool.freed",
        "active_bytes.small_pool.peak", "allocated_bytes.all.allocated",
        "allocated_bytes.all.current", "allocated_bytes.all.freed",
        "allocated_bytes.all.peak", "allocated_bytes.large_pool.allocated",
        "allocated_bytes.large_pool.current", "allocated_bytes.large_pool.freed",
        "allocated_bytes.large_pool.peak", "allocated_bytes.small_pool.allocated",
        "allocated_bytes.small_pool.current", "allocated_bytes.small_pool.freed",
        "allocated_bytes.small_pool.peak", "allocation.all.allocated",
        "allocation.all.current", "allocation.all.freed", "allocation.all.peak",
        "allocation.large_pool.allocated", "allocation.large_pool.current",
        "allocation.large_pool.freed", "allocation.large_pool.peak",
        "allocation.small_pool.allocated", "allocation.small_pool.current",
        "allocation.small_pool.freed", "allocation.small_pool.peak",
        "inactive_split.all.allocated", "inactive_split.all.current",
        "inactive_split.all.freed", "inactive_split.all.peak",
        "inactive_split.large_pool.allocated", "inactive_split.large_pool.current",
        "inactive_split.large_pool.freed", "inactive_split.large_pool.peak",
        "inactive_split.small_pool.allocated", "inactive_split.small_pool.current",
        "inactive_split.small_pool.freed", "inactive_split.small_pool.peak",
        "inactive_split_bytes.all.allocated", "inactive_split_bytes.all.current",
        "inactive_split_bytes.all.freed", "inactive_split_bytes.all.peak",
        "inactive_split_bytes.large_pool.allocated",
        "inactive_split_bytes.large_pool.current",
        "inactive_split_bytes.large_pool.freed",
        "inactive_split_bytes.large_pool.peak",
        "inactive_split_bytes.small_pool.allocated",
        "inactive_split_bytes.small_pool.current",
        "inactive_split_bytes.small_pool.freed",
        "inactive_split_bytes.small_pool.peak", "max_split_size",
        "num_alloc_retries", "num_device_alloc", "num_device_free", "num_ooms",
        "num_sync_all_streams", "oversize_allocations.allocated",
        "oversize_allocations.current", "oversize_allocations.freed",
        "oversize_allocations.peak", "oversize_segments.allocated",
        "oversize_segments.current", "oversize_segments.freed",
        "oversize_segments.peak", "requested_bytes.all.allocated",
        "requested_bytes.all.current", "requested_bytes.all.freed",
        "requested_bytes.all.peak", "requested_bytes.large_pool.allocated",
        "requested_bytes.large_pool.current", "requested_bytes.large_pool.freed",
        "requested_bytes.large_pool.peak",
        "requested_bytes.small_pool.allocated",
        "requested_bytes.small_pool.current",
        "requested_bytes.small_pool.freed",
        "requested_bytes.small_pool.peak", "reserved_bytes.all.allocated",
        "reserved_bytes.all.current", "reserved_bytes.all.freed",
        "reserved_bytes.all.peak", "reserved_bytes.large_pool.allocated",
        "reserved_bytes.large_pool.current", "reserved_bytes.large_pool.freed",
        "reserved_bytes.large_pool.peak", "reserved_bytes.small_pool.allocated",
        "reserved_bytes.small_pool.current", "reserved_bytes.small_pool.freed",
        "reserved_bytes.small_pool.peak", "segment.all.allocated",
        "segment.all.current", "segment.all.freed", "segment.all.peak",
        "segment.large_pool.allocated", "segment.large_pool.current",
        "segment.large_pool.freed", "segment.large_pool.peak",
        "segment.small_pool.allocated", "segment.small_pool.current",
        "segment.small_pool.freed", "segment.small_pool.peak",
        # extras honestos (Fase 1) - nao sao lidos pelo ComfyUI, so por nos/diag
        "physical_bytes.all.current", "physical_bytes.all.free", "physical_bytes.all.peak",
        # extras da Fase 3 - calor agregado do umc_heat (so leitura)
        "heat_bytes.all.current", "heat_bytes.all.peak",
    )

    def _virtual_used(device=None):
        free_b, total_b = virtual_view(device)
        if not total_b:
            return 0
        return total_b - free_b

    def fake_memory_stats(device=None):
        used = _virtual_used(device)
        stats = collections.OrderedDict((k, 0) for k in _STAT_KEYS)
        for k in ("reserved_bytes.all.current", "reserved_bytes.all.peak",
                  "active_bytes.all.current", "allocated_bytes.all.current",
                  "requested_bytes.all.current", "segment.all.current"):
            stats[k] = used
        stats["active.all.current"] = used // 512
        stats["allocation.all.current"] = used // 512
        dev_idx = device.index if hasattr(device, 'index') else (device if isinstance(device, int) else 0)
        p_used = physical_used(dev_idx)
        if p_used is not None:
            stats["physical_bytes.all.current"] = p_used
            stats["physical_bytes.all.free"] = physical_free(dev_idx)
            stats["physical_bytes.all.peak"] = p_used
        try:
            import umc_heat
            hot_b, _n_hot, hot_peak = umc_heat.totals()
            stats["heat_bytes.all.current"] = hot_b
            stats["heat_bytes.all.peak"] = hot_peak
        except Exception:  # noqa: BLE001 - calor e observacao, nunca parte stats
            pass
        return stats

    def fake_memory_allocated(device=None):
        return _virtual_used()

    fns = {
        "memory_stats": fake_memory_stats,
        "memory_allocated": fake_memory_allocated,
        "max_memory_allocated": fake_memory_allocated,
        "memory_reserved": fake_memory_allocated,
        "max_memory_reserved": fake_memory_allocated,
        "reset_peak_memory_stats": lambda device=None: None,
    }
    for name, fn in fns.items():
        setattr(torch.cuda, name, fn)
        setattr(cuda_memory, name, fn)


def verify():
    mv = mem_view()
    log("bridge", "mem_get_info(virtual) free={} total={} | NVML(fisica) free={} total={}".format(
        fmt_gb(mv["virtual_free"]), fmt_gb(mv["virtual_total"]),
        fmt_gb(mv["physical_free"]), fmt_gb(mv["physical_total"])))
    return mv
