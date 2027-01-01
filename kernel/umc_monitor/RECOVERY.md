# UMC Monitor — Recovery Guide

**Fase 46** — umc_monitor.sys (KMDF + minifilter), ROOT\UMC_MONITOR  
**Status:** Built, not installed, not signed, not loaded.

---

## Artefactos

| Ficheiro | Tamanho | SHA-256 |
|----------|---------|---------|
| `kernel/umc_monitor/x64/Release/umc_monitor.sys` | 18432 bytes | `3870ac0abf6fb0bcf6815dc8aac1384519ad54f5494837158a30fbb5e08d37df` |
| `kernel/umc_monitor/umc_monitor.inf` | 1446 bytes | `46735f545b7dc29856cc7fb0f371be894a4a45b53c022ea713cd3794960bc225` |
| `kernel/umc_monitor/x64/Release/umc_monitor.cat` | **NAO EXISTE** — ver BLOCKER_CAT.md | — |

---

## Pre-condicoes para instalacao (manual, requer admin)

1. **Test signing activo:** `bcdedit /set testsigning on` — fazer manualmente, nunca automatizar.
   - Apos: reboot obrigatorio.
   - Remover: `bcdedit /set testsigning off` + reboot.

2. **Driver store limpo (se reinstalacao):**
   ```powershell
   pnputil /delete-driver oem$XX.inf /uninstall /force
   ```
   Substituir `oem$XX.inf` pelo nome real encontrado com:
   ```powershell
   pnputil /enum-drivers | Select-String "umc_monitor"
   ```

3. **Inf2cat / assinatura:** O .cat ainda nao existe (ver BLOCKER_CAT.md).  
   Para instalar sem .cat (test signing apenas): usar `inf2cat` quando disponivel,  
   ou instalar via Device Manager com "Have Disk" apontando para o .inf.

---

## Revertir / desinstalar

```powershell
# 1. Remover o dispositivo
pnputil /delete-driver oem$XX.inf /uninstall /force

# 2. Desactivar test signing
bcdedit /set testsigning off

# 3. Reboot
shutdown /r /t 0
```

**NUNCA** usar `bcdedit` ou test-signing sem instrucao explicita do utilizador.

---

## Verificacao pos-instalacao (se instalado)

```powershell
# Device deve aparecer como "UMC Model Monitor (KMDF + minifilter)"
Get-PnpDevice | Where-Object { $_.FriendlyName -like "*UMC*" }

# Estado do servico
sc.exe query umc_monitor

# Carregar manualmente (test only):
sc.exe start umc_monitor
```

---

## Logs

- Driver: Event Viewer -> Windows Logs -> System (source: `umc_monitor`)
- Minifilter: `fltmc instances` e `fltmc filters`

---

## Notas de seguranca

- O driver e **READ-ONLY**: observa eventos, nunca modifica ficheiros ou processos.
- IOCTL codes: `0x901/0x902/0x903` (funcoes), device `0x80000000`.
- Sem codigo de assinaturas — requer test-signing ou assinaturas Microsoft.
- NAO instalar sem confirmacao explicita do utilizador.