# Relatório Fase 12 — IddCx Presentation Driver Skeleton

**Data:** 2026-12-24
**Estado:** Em progresso

---

## O que já foi feito

### 1. Ficheiros criados

| Ficheiro | Tamanho | Estado |
|---|---|---|
| `umc_vgpu.inf` | 1315 bytes | ✅ Completo e correcto |
| `build.bat` | 1080 bytes | ✅ Completo e funcional |
| `umc_vgpu_driver.cpp` | 3551 bytes | ⚠️ Precisa de reescrita |

### 2. Ambiente confirmado

- **WDK root:** `C:\Program Files (x86)\Windows Kits\10\`
- **IddCx headers:** `Include/10.0.22000.0/um/iddcx/1.8/IddCx.h`
- **IddCx stub lib:** `Lib/10.0.22000.0/um/x64/iddcx/1.8/iddcxstub.lib`
- **UMDF wdf.h:** `Include/wdf/umdf/2.33/wdf.h`
- **MSVC:** Visual Studio 18 Community, `VC/Tools/MSVC/14.52.37025`
- **vcvarsall:** `VC/Auxiliary/Build/vcvarsall.bat`

### 3. Build script — erros corrigidos

O `build.bat` foi corrigido e agora passa todos os problemas de headers/includes:
- `wdf.h` incluído correctamente
- `IDDCX_VERSION_MAJOR`/`IDDCX_VERSION_MINOR` definidos antes de `IddCx.h`
- Include paths correctos: `um`, `um/iddcx/1.8`, `shared`, `wdf/umdf/2.33`
- Link contra `iddcxstub.lib`

### 4. Erros de compilação actuais (no fonte)

O `umc_vgpu_driver.cpp` actual usa tipos inventados que não existem no IddCx:

```
error C3646: 'Adapter': especificador de substituição desconhecido
error C4430: faltando especificador de tipo - int assumido
error C2065: 'Callbacks': identificador não declarado
error C2146: erro de sintaxe: ';' ausente antes do identificador 'g_Callbacks'
error C2065: 'IID_IDDcxAdapter': identificador não declarado
```

**Causa:** O fonte usa `IDDcxAdapter`, `IDDcxAdapterCallbacks`, `IID_IDDcxAdapter` — tipos que não existem no IddCx. O IddCx usa handles WDF, não COM.

---

## O que está a fazer agora

### 5. Nomes reais confirmados no header (grep em IddCx.h)

**Nomes que EXISTEM no header:**

| Tipo | Nome real |
|---|---|
| Handle adapter | `IDDCX_ADAPTER` (DECLARE_HANDLE) |
| Handle monitor | `IDDCX_MONITOR` (DECLARE_HANDLE) |
| Handle swapchain | `IDDCX_SWAPCHAIN` (DECLARE_HANDLE) |
| Adapter caps | `IDDCX_ADAPTER_CAPS` (struct) |
| Monitor info | `IDDCX_MONITOR_INFO` (struct) |
| Metadata | `IDDCX_METADATA` (struct) |
| Client config | `IDD_CX_CLIENT_CONFIG` (struct) |
| Init finished callback | `EVT_IDD_CX_ADAPTER_INIT_FINISHED` |
| Commit modes callback | `EVT_IDD_CX_ADAPTER_COMMIT_MODES` |
| Parse monitor desc | `EVT_IDD_CX_PARSE_MONITOR_DESCRIPTION` |
| Assign swapchain | `EVT_IDD_CX_MONITOR_ASSIGN_SWAPCHAIN` |
| Unassign swapchain | `EVT_IDD_CX_MONITOR_UNASSIGN_SWAPCHAIN` |
| Get default modes | `EVT_IDD_CX_MONITOR_GET_DEFAULT_DESCRIPTION_MODES` |
| Query target modes | `EVT_IDD_CX_MONITOR_QUERY_TARGET_MODES` |
| Device init config | `IddCxDeviceInitConfig` |
| Device initialize | `IddCxDeviceInitialize` |
| Adapter init async | `IddCxAdapterInitAsync` |
| Monitor create | `IddCxMonitorCreate` |
| Monitor arrival | `IddCxMonitorArrival` |
| Monitor departure | `IddCxMonitorDeparture` |

**Nomes que NÃO existem no header (foram fornecidos mas não constam):**

| Nome fornecido | Realidade |
|---|---|
| `IDDCX_DEVICE_CONFIG` | ❌ Não existe — o nome real é `IDD_CX_CLIENT_CONFIG` |
| `EVT_IDDCX_ADAPTER_INIT_FINISHED` | ❌ Não existe — real: `EVT_IDD_CX_ADAPTER_INIT_FINISHED` |
| `EVT_IDDCX_ADAPTER_COMMIT_MODES` | ❌ Não existe — real: `EVT_IDD_CX_ADAPTER_COMMIT_MODES` |
| `EVT_IDDCX_MONITOR_GET_DEFAULT_DESCRIPTION_MODES` | ❌ Não existe — real: `EVT_IDD_CX_MONITOR_GET_DEFAULT_DESCRIPTION_MODES` |
| `EVT_IDDCX_MONITOR_QUERY_TARGET_MODES` | ❌ Não existe — real: `EVT_IDD_CX_MONITOR_QUERY_TARGET_MODES` |
| `EVT_IDDCX_MONITOR_ASSIGN_SWAPCHAIN` | ❌ Não existe — real: `EVT_IDD_CX_MONITOR_ASSIGN_SWAPCHAIN` |
| `EVT_IDDCX_MONITOR_UNASSIGN_SWAPCHAIN` | ❌ Não existe — real: `EVT_IDD_CX_MONITOR_UNASSIGN_SWAPCHAIN` |
| `IDDCX_MONITOR_CONFIG` | ❌ Não existe — só existe `IDDCX_MONITOR_INFO` |

### 6. Fluxo correcto do driver (confirmado no header)

```
DriverEntry
  └─ WdfDriverCreate
       └─ EvtDeviceAdd
            ├─ WdfDeviceCreate com IDD_CX_CLIENT_CONFIG
            │    (config->EvtIddCxAdapterInitFinished = callback)
            ├─ IddCxDeviceInitialize(Device)
            └─ IddCxAdapterInitAsync com IDDCX_ADAPTER_CAPS
                 └─ [callback] EVT_IDD_CX_ADAPTER_INIT_FINISHED
                      ├─ IddCxMonitorCreate
                      └─ IddCxMonitorArrival
```

### 7. Próximos passos

1. **Reescrever `umc_vgpu_driver.cpp`** com os nomes reais do header
2. **Compilar** e reportar erros reais
3. **Corrigir** qualquer erro restante
4. **Reportar** resultado final

---

## Regras seguidas

- Sem instalação do driver
- Sem commit
- Sem push
- Nomes confirmados sempre com grep no header instalado
- Se um nome não aparecer no grep, não é usado

---

## Ficheiro de teste CUDA (tarefa separada)

Foi também criado `teste_compute_cuda1.py` para testar compute na RTX 3060 (cuda:1).
Este é um tarefa separada e não está relacionada com o driver IddCx.