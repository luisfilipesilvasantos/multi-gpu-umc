# Relatório Fase 12 — IddCx Presentation Driver Skeleton

**Data:** 2026-12-24
**Estado:** Concluído — compila e liga, não instalado
**Commits:** `090f9d3` + `5296d24` em `main`
**DLL:** `umc_vgpu_driver.dll` = 138240 bytes

---

## Resultado

| Item | Estado |
|---|---|
| `umc_vgpu_driver.cpp` | ✅ Reescrito com nomes reais do IddCx |
| `dbgprint_stub.cpp` | ✅ Stub `DbgPrintEx` via `OutputDebugStringW` |
| `build.bat` | ✅ Compila e liga — `BUILD OK` |
| `umc_vgpu.inf` | ✅ `ROOT\UMC_VGPU` |
| `umc_vgpu_driver.dll` | ✅ Gerado (não assinado, não instalado) |
| Instalação do driver | ❌ Não feita (sem autorização) |
| `teste_compute_cuda1.py` (tarefa separada) | ✅ 18/18 verificações PASS |

---

## O que foi feito

### 1. Reescrita do driver com nomes reais do header

O fonte original usava tipos inventados (`IDDcxAdapter`, `IID_IDDcxAdapter`,
`IDDCX_DEVICE_CONFIG`) que não existem no IddCx. O IddCx usa **handles WDF**,
não interfaces COM.

Todos os nomes foram confirmados por grep em:
`C:\Program Files (x86)\Windows Kits\10\Include\10.0.22000.0\um\iddcx\1.8\IddCx.h`

| Tipo | Nome real no header |
|---|---|
| Handle adapter | `IDDCX_ADAPTER` (DECLARE_HANDLE) |
| Handle monitor | `IDDCX_MONITOR` (DECLARE_HANDLE) |
| Handle swapchain | `IDDCX_SWAPCHAIN` (DECLARE_HANDLE) |
| Adapter caps | `IDDCX_ADAPTER_CAPS` (struct) |
| Monitor info | `IDDCX_MONITOR_INFO` (struct) |
| Client config | `IDD_CX_CLIENT_CONFIG` (struct) + `IDD_CX_CLIENT_CONFIG_INIT` |

**Nomes que NÃO existem** (eram fornecidos, corrigidos):
- `IDDCX_DEVICE_CONFIG` → real: `IDD_CX_CLIENT_CONFIG`
- `EVT_IDDCX_ADAPTER_INIT_FINISHED` → real: `EVT_IDD_CX_ADAPTER_INIT_FINISHED`
- `IDDCX_MONITOR_CONFIG` → real: `IDDCX_MONITOR_INFO`

### 2. Fluxo implementado

```
DriverEntry (extern "C", assinatura UMDF)
  └─ WdfDriverCreate(WDF_DRIVER_CONFIG_INIT → EvtDeviceAdd)
       └─ EvtDeviceAdd
            ├─ IDD_CX_CLIENT_CONFIG_INIT(&clientConfig)
            ├─ clientConfig.EvtIddCxAdapterInitFinished = UmcAdapterInitFinished
            ├─ clientConfig.EvtIddCxAdapterCommitModes  = UmcAdapterCommitModes
            ├─ IddCxDeviceInitConfig(DeviceInit, &clientConfig)
            ├─ WdfDeviceCreate
            ├─ IddCxDeviceInitialize(device)
            └─ IddCxAdapterInitAsync(&adapterIn, &adapterOut)
                 pCaps: MaxMonitorsSupported = 1
                 └─ [callback] UmcAdapterInitFinished(AdapterObject, pInArgs)
                      ├─ IddCxMonitorCreate(AdapterObject, &createIn, &createOut)
                      │    IDDCX_MONITOR_INFO: MonitorType=DISPLAYCONFIG_OUTPUT_TECHNOLOGY_OTHER,
                      │                        ConnectorIndex=0, sem EDID
                      └─ IddCxMonitorArrival(createOut.MonitorObject, &arrivalOut)
```

### 3. Stub DbgPrintEx

O `WdfDriverStubUm.lib` referencia `DbgPrintEx`. Criado `dbgprint_stub.cpp`
com a assinatura exacta do `WudfWdm.h` (linha 3233):

```c
NTSYSAPI ULONG __cdecl DbgPrintEx(ULONG ComponentId, ULONG Level, PCSTR Format, ...)
```

Implementado via `OutputDebugStringW` — sem ligar ntdll directamente.
O `umc_vgpu_driver.cpp` usa `#pragma comment(lib, "kernel32.lib")`.

### 4. Build

Ambiente:
- **MSVC:** Visual Studio 18 Community, `VC/Tools/MSVC/14.52.37025`
- **WDK:** 10.0.22000.0
- **UMDF:** wdf.h 2.33
- **IddCx:** 1.8

Comando (via `build.bat`):
```bat
cl /c /O2 /W4 /DUNICODE /D_UNICODE ... umc_vgpu_driver.cpp
cl /c /O2 /W4 /DUNICODE /D_UNICODE ... dbgprint_stub.cpp
link /DLL /OUT:umc_vgpu_driver.dll /MACHINE:X64 ^
    umc_vgpu_driver.obj dbgprint_stub.obj ^
    iddcxstub.lib WdfDriverStubUm.lib
```

Resultado: `BUILD OK`

---

## O que NÃO foi feito (por instrução)

- **Driver não instalado** — sem test-signing, sem `pnputil`, sem registry
- **Driver não carregado** — o `ROOT\UMC_VGPU` não foi verificado no Device Manager
- **Sem swapchains** — o driver regista o monitor mas não apresenta frames

---

## Próximo passo — instalação controlada

Testar se o `ROOT\UMC_VGPU` aparece no Device Manager e se o monitor virtual
é detectado.

**Isto precisa sempre da minha aprovação antes de acontecer.** Não é automático
nem faz parte de nenhum plano anterior — quando chega a altura, aviso e espera
o teu OK explícito.

Antes de qualquer coisa, cria-se um **ponto de restauro**:

```powershell
# Ponto de restauro do sistema (requer PowerShell como admin)
Checkpoint-Computer -Description "Antes-Fase12-install" -RestorePointType MODIFY_SETTINGS
```

Com o ponto de restauro criado, a instalação controlada seria:
1. Confirmar que o ponto de restauro existe e é restaurável
2. `bcdedit /set testsigning on` (ou instalar com certificado, se preferires)
3. Reiniciar em modo test-signing
4. `pnputil /add-driver umc_vgpu.inf /install`
5. Verificar `ROOT\UMC_VGPU` no Device Manager
6. **Reverter tudo** se falhar — test-signing off, driver removido, restaurar ponto

Se algo falhar, o ponto de restauro permite voltar atrás sem reinstalar Windows.

**Regras permanentes para esta fase:**
- Micro-tarefas: um passo proven por sessão
- Grep antes de ler ficheiros grandes do Windows
- Números de aceitação explícitos em cada verificação
- Parar antes de push sem ordem do Luis
- Nunca mexer no driver NVIDIA 621.47
- `nvidia-smi` funciona ao contrário do esperado — confirmar sempre com `torch.cuda.get_device_name(i)`
- cuda:0 = RTX 5060 Ti, cuda:1 = RTX 3060

---

## Tarefa separada — compute CUDA (concluída)

`teste_compute_cuda1.py` na raiz do projecto:

- cuda:0 = NVIDIA GeForce RTX 5060 Ti
- cuda:1 = NVIDIA GeForce RTX 3060
- **18/18 verificações PASS**
- Confirma `current_device()==1` antes de cada operação
- Verifica device via `get_device()` e `cudaPointerGetAttributes`
- SHA-256 dos inputs inalterados antes/depois
- Comparação numérica vs CPU (max_diff < 1e-5)
- alloc 0→0 no fim