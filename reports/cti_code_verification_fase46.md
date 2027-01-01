# Verificação Crítica CTL_CODE — Fase 46 (CONSOLIDADA)

**Data:** 2027-01-01
**Branch:** main
**HEAD:** ad33132 (início da fase) → próximo commit (correção aplicada)
**Objectivo:** Corrigir a incompatibilidade CTL_CODE entre header, testes e SDK
oficial, criar cliente real e reconstruir o `.sys` sem instalar/assinar/carregar.

---

## 1. Definição Oficial no SDK/WDK

**Localização:** `C:\Program Files (x86)\Windows Kits\10\Include\10.0.28000.0\um\winioctl.h`

```c
#define CTL_CODE( DeviceType, Function, Method, Access ) (
    ((DeviceType) << 16) | ((Access) << 14) | ((Function) << 2) | (Method)
)
```

**Constantes relevantes:**
- `FILE_DEVICE_UNKNOWN = 0x00000022` (winioctl.h:202)
- `METHOD_BUFFERED = 0` (winioctl.h)
- `FILE_ANY_ACCESS = 0` (km/wdm.h)

---

## 2. Correção Aplicada

### Header partilhado: `kernel/umc_monitor/umc_monitor_ioctl.h`

**Antes (errado):**
```c
#define UMC_MONITOR_FILE_DEVICE 0x80000000
```

**Depois (corrigido):**
```c
#define UMC_MONITOR_FILE_DEVICE FILE_DEVICE_UNKNOWN  /* 0x22 — winioctl.h:202 */
```

Os três IOCTLs passam a usar a fórmula oficial:

```c
#define UMC_MONITOR_IOCTL_QUERY_CAPS   CTL_CODE(UMC_MONITOR_FILE_DEVICE, 0x901, METHOD_BUFFERED, FILE_ANY_ACCESS)
#define UMC_MONITOR_IOCTL_QUERY_EVENTS CTL_CODE(UMC_MONITOR_FILE_DEVICE, 0x902, METHOD_BUFFERED, FILE_ANY_ACCESS)
#define UMC_MONITOR_IOCTL_GET_STATUS   CTL_CODE(UMC_MONITOR_FILE_DEVICE, 0x903, METHOD_BUFFERED, FILE_ANY_ACCESS)
```

### Dispatch: `kernel/umc_monitor/umc_monitor_driver.c`

O dispatch usa exclusivamente as macros do header — nenhuma constante duplicada.
A correção no header propaga-se automaticamente ao driver recompilado.

- `case UMC_MONITOR_IOCTL_QUERY_CAPS:`  (linha 417)
- `case UMC_MONITOR_IOCTL_QUERY_EVENTS:` (linha 439)
- `case UMC_MONITOR_IOCTL_GET_STATUS:`   (linha 510)

---

## 3. Client Real: `kernel/umc_monitor/umc_monitor_client.py`

Cliente Python mínimo (user-mode) criado nesta fase:

- Faz `parse_header()` ao `umc_monitor_ioctl.h` via regex — não duplica constantes.
- Implementa a fórmula oficial: `((device_type << 16) | (access << 14) | (function << 2) | method)`.
- Expõe `query_caps()`, `query_events()`, `get_status()` sobre `DeviceIoControl`.
- Abre o device com `CreateFileW` em `\\.\UMC_MONITOR`.

Os valores `0x80000000 | 0x40000000` no cliente são `GENERIC_READ | GENERIC_WRITE`
para `CreateFileW` — flags de acesso legítimos, não o device type antigo.

---

## 4. Tabela de Valores Hex

| IOCTL        | Fórmula oficial (FILE_DEVICE_UNKNOWN=0x22) | Valor esperado |
|-------------|--------------------------------------------|----------------|
| QUERY_CAPS  | `(0x22<<16) \| (0<<14) \| (0x901<<2) \| 0` | `0x00222404`   |
| QUERY_EVENTS| `(0x22<<16) \| (0<<14) \| (0x902<<2) \| 0` | `0x00222408`   |
| GET_STATUS  | `(0x22<<16) \| (0<<14) \| (0x903<<2) \| 0` | `0x0022240C`   |

Sem colisão com o intervalo vGPU (functions 0x800-0x802, mesmo device type):
`0x00222404/0x00222408/0x0022240C` ∉ `{0x00220800, 0x00220801, 0x00220802}`. ✓

---

## 5. Reconstrução do `.sys`

Reconstruído manualmente com `build_manual.ps1` (cl.exe + link.exe, WDK 10.0.28000.0):

```
[1/3] Compiling umc_monitor_driver.c ...
[2/3] Linking umc_monitor.sys ...
[3/3] Build OK
```

**Artefatos:**

| Ficheiro                          | Tamanho  | SHA-256                                                                  |
|-----------------------------------|----------|-------------------------------------------------------------------------|
| `x64/Release/umc_monitor.sys`     | 18432 B  | `7691cf7718501f505bfa18b21dd65bbcf296b9e9fb538245606c275ba538cf87`      |
| `umc_monitor.inf`                 | 1446 B   | `46735f545b7dc29856cc7fb0f371be894a4a45b53c022ea713cd3794960bc225`      |

Warnings de compilação existentes (não bloqueantes): C4267, C4311, C4133, C4047 —
conversões de ponteiro/size_t e inicializações incompatíveis em callbacks FLT;
não alteram a lógica do CTL_CODE.

O INF não contém códigos IOCTL — apenas entradas de serviço/registro — logo não
precisa de alteração para refletir a correção.

**Sem instalação, sem assinatura, sem carregamento.**

---

## 6. Testes: `teste_umc_monitor_fase46_standalone.py`

Executado com `python -I` (modo isolado):

```
Results: 57 PASS, 0 FAIL
EXIT_CODE=0
```

Cobertura:

- **Header:** `FILE_DEVICE == 0x22`, constantes de buffer/extensões/eventos.
- **IOCTL oficial:** fórmula CTL_CODE verificada com valores hardcoded
  `0x00222404 / 0x00222408 / 0x0022240C` calculados à mão, independentes do header.
- **Correspondência:** header ↔ dispatch (3 IOCTLs definidos = 3 cases, sem extras,
  todos com `UMC_MONITOR_FILE_DEVICE`/`METHOD_BUFFERED`/`FILE_ANY_ACCESS`).
- **Cliente:** referencia o header, não tem literal de device type `0x80000000`,
  usa `FILE_DEVICE_UNKNOWN`, implementa a fórmula oficial, faz `parse_header`,
  expõe `query_caps`/`query_events`/`get_status` sobre `DeviceIoControl`.
- **Ring buffer:** push/drain, overflow descarta mais antigo, dreno parcial,
  acumulação de drops.
- **Filtro de extensões:** allowlist `.safetensors/.ckpt/.gguf/.pt/.bin`,
  bloqueio `.exe/.dll/.sys`, case-insensitive, subcaminhos.
- **Flags:** bitmask OPEN|READ|PROC_CREATE == `0x7`.

---

## 7. Bloqueador CAT — Mantido

Conforme `kernel/umc_monitor/BLOCKER_CAT.md`:

- `inf2cat.exe` não instalado.
- `makecat.exe` falha com `ERROR_INVALID_PARAMETER (0x57)`.
- **Não** usar signtool, cert store ou test-signing sem instrução explícita.
- **Não** instalar o driver sem confirmação.

O `.cat` não foi gerado nem assinado nesta fase.

---

## 8. Arquivos Alterados

| Ficheiro                                     | Alteração                                  |
|----------------------------------------------|-------------------------------------------|
| `kernel/umc_monitor/umc_monitor_ioctl.h`     | Device type corrigido para FILE_DEVICE_UNKNOWN |
| `kernel/umc_monitor/umc_monitor_client.py`  | NOVO — cliente real                       |
| `teste_umc_monitor_fase46_standalone.py`     | Testes reescritos com fórmula oficial      |
| `kernel/umc_monitor/x64/Release/umc_monitor.sys` | RECONSTRUÍDO (novo hash)                 |
| `reports/cti_code_verification_fase46.md`    | REESCRITO — este documento                 |

---

## 9. Verificação Final

- ✓ `FILE_DEVICE_UNKNOWN = 0x22` confirmado no SDK (winioctl.h:202)
- ✓ Header corrigido; driver recompilado usa só macros do header
- ✓ Cliente real criado, derive do header, fórmula oficial
- ✓ Testes: 57 PASS / 0 FAIL / exit 0
- ✓ `.sys` reconstruído, hashes SHA-256 registados
- ✓ INF consistente (sem IOCTL codes embutidos)
- ✓ Bloqueador CAT documentado, não resolvido (sem assinatura)
- ✓ Sem instalação / carregamento / test-signing