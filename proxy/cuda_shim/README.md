# UMC CUDA Shim - Arquitetura

## Objectivo

Tornar o UMC transparente no Windows sem configurar aplicacoes: interceptar
as chamadas de alocacao CUDA e rotear memoria entre GPU0 (RTX 5060 Ti,
16 GB, compute primario), GPU1 (RTX 3060, 12 GB, armazenamento), e RAM,
depois disk/pagefile. Nao e para jogos; e para capacidade agregada.

## Estrategia de interceptacao

O shim e uma DLL (`cuda_shim.dll`) que se posiciona **na frente** da DLL
CUDA real (`nvcuda.dll`) no processo da aplicacao. duas abordagens:

### 1. Export table override (implementada neste prototipo)
A DLL exportada tem os mesmos nomes de funcao que a CUDA Driver API
(`cuMemAlloc`, `cuMemFree`, etc.). O Windows resolve imports por nome;
se `cuda_shim.dll` e carregada antes da DLL real, as chamadas da app
vao para o shim. O shim carrega a DLL real via `LoadLibrary` e
encaminha as chamadas nao interceptadas.

**Limitacao**: funciona apenas se a app carrega a DLL explicitamente
ou se o shim e colocado no PATH antes da DLL real. PyTorch e CUDA
apps tipicamente carregam `nvcuda.dll` pelo sistema, nao pelo PATH.

### 2. API hooking via Import Table (mais robusto, nao implementado)
Usar DLL injection via `SetWindowsHookEx` ou import table patching
para interceptar chamadas mesmo quando a app carrega `nvcuda.dll`
diretamente do sistema. Requer admin ou config do sistema.

## Fluxo de alocaçao

```
App -> cuMemAlloc(size)
  -> shim_cuda.c: cuMemAlloc()
       -> pool_manager.c: umc_pool_register(ptr, size, TIER_GPU0)
            -> decide tier (gpu0 cheio? -> gpu1)
            -> regista no tracking table
       -> real cuMemAlloc() [nvcuda.dll]
       -> http_post_track() [fire-and-forget para umc_service.py]
```

## Tiering actual (prototipo)

- **gpu0**: RTX 5060 Ti (16 GB) - primeira escolha
- **gpu1**: RTX 3060 (12 GB) - overflow quando gpu0 enche
- **ram**: system RAM (stub, nao implementado)
- **frozen**: disk (requer UMC_FROZEN_DIR, stub)

Migracao real (mover blocos entre tiers) exige:
1. `umc_service.py` a correr em `127.0.0.1:8745`
2. Checksum SHA-256 antes de copiar (regra do projecto)
3. Nunca apagar a fonte ate verificar o destino

## Limitacoes conhecidas

1. **CUDA apps usam cuInit + cuDeviceGetCount primeiro**: o shim nao
   intercepta estas chamadas ainda; a app pode falhar se detectar um
   device desconhecido.

2. **PyTorch usa CUDA Runtime API (cuda_runtime), nao Driver API directa**:
   o PyTorch vai chamar `cudaMalloc` (runtime) que por sua vez chama
   `cuMemAlloc` (driver). Interceptamos o driver level, o que e correcto,
   mas o PyTorch pode ter o seu proprio caching allocator que nao passa
   pelo driver para allocations pequenas.

3. **Apps estaticas linked estaticamente contra CUDA**: se a app linka
   estaticamente contra a CUDA library, nao ha DLL para interceptar.
   Requer patch binario ou re-link.

4. **Multi-GPU**: o shim atribui tudo a gpu0 por defeito; a deteCCao
   de device correcto (qual GPU esta activa) requer interceptar
   `cuCtxCreate` e `cuDeviceGet`.

## Seguridad e instalacao futura

Este prototipo NAO faz instalacao de sistema. Para producao:

- **One-time install**: `installer/` ja tem o fluxo (UMC Manager
  scheduled task, device registration via SetupAPI).
- **DLL placement**: copiar `cuda_shim.dll` para o directorio da app
  OU registar como AppInit_DLLs (requer admin, menos seguro).
- **Assinatura**: a DLL deve ser assinada com o cert UMC Virtual GPU
  Test para funcionar com test-signing mode.
- **Nunca substituir nvcuda.dll** do sistema - apenas shadow.

## Build

```bat
cd proxy\cuda_shim
build_shim.bat
```

Requisitos: MSVC 2022 Build Tools (cl.exe) ou MinGW gcc.
Saida: `build/cuda_shim.dll` + `lib/cuda_shim.lib`

## Teste manual

```bat
set PATH=%CD%\build;%PATH%
python -c "import torch; print(torch.cuda.is_available())"
```

Se o shim foi interceptado, deve aparecer `[UMC_SHIM]` no stderr.