# uninstall-umc.ps1
# UMC Virtual GPU - Desinstalacao (requer admin)
# Para tarefa agendada, remove driver, apaga pasta destino apos confirmar.
# ASCII, CRLF.

#requires -RunAsAdministrator

$ErrorActionPreference = "Stop"

$Dest = "C:\Program Files\UMC Virtual GPU"
$LogsBase = "C:\ProgramData\UMC Virtual GPU"

# --- 1. Para tarefa agendada ---
Write-Host "[1/4] Parando tarefa agendada UMC Manager..."

$TaskName = "UMC Manager"
$existingTask = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($existingTask) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "  Tarefa removida."
} else {
    Write-Host "  Tarefa UMC Manager nao encontrada."
}

# Apos parar a tarefa, mata qualquer processo python que ainda execute o servico.
$procs = Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" |
         Where-Object { $_.CommandLine -like "*umc_service.py*" }
foreach ($proc in $procs) {
    Write-Host ("  A terminar processo python PID " + $proc.ProcessId + " (umc_service.py)")
    Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue
}
if ($procs) {
    Write-Host ("  " + $procs.Count + " processo(s) python terminado(s).")
} else {
    Write-Host "  Nenhum processo python do manager a correr."
}

# --- 2. Remove driver via umc_device.exe (pasta instalada ou installer) ---
Write-Host "[2/4] Removendo driver..."

$DeviceExe = Join-Path $Dest "tools\umc_device.exe"
if (-Not (Test-Path $DeviceExe)) {
    $ScriptRaiz = Split-Path -Parent $MyInvocation.MyCommand.Path
    $DeviceExe = Join-Path $ScriptRaiz "umc_device.exe"
    if (-Not (Test-Path $DeviceExe)) {
        $DeviceExe = Join-Path $ScriptRaiz "payload\tools\umc_device.exe"
    }
}
if (Test-Path $DeviceExe) {
    & $DeviceExe remove 2>&1 | Out-Host
} else {
    Write-Host "  umc_device.exe nao encontrado. Salta remove."
}

# Parse do driver store: guarda oem<numero>.inf; se o bloco tem umc_vgpu.inf,
# adiciona ao deletar; linha vazia limpa o atual. Sem rotulos Published/Original.
$InfPath = Join-Path $Dest "driver\umc_vgpu.inf"
Write-Host ("  Procurando driver store para: " + $InfPath)
$driversList = pnputil /enum-drivers 2>&1
$oemNames = @()
$current = $null
foreach ($line in $driversList) {
    $text = [string]$line
    if ($text -match 'oem\d+\.inf') {
        $current = $Matches[0]
    } elseif ($text -like "*umc_vgpu.inf*" -and $current) {
        $oemNames += $current
        Write-Host ("  Entrada encontrada: " + $current)
    } elseif ([string]::IsNullOrWhiteSpace($text)) {
        $current = $null
    }
}
if ($oemNames.Count -eq 0) {
    Write-Host "  Nenhuma entrada oem para umc_vgpu.inf no driver store."
} else {
    foreach ($oem in $oemNames) {
        Write-Host ("  A remover driver do store: " + $oem)
        pnputil /delete-driver $oem /uninstall /force 2>&1 | Out-Host
    }
}

# --- 3. Remove logs ProgramData (so path exacto) ---
Write-Host "[3/4] Removendo logs em ProgramData..."

$LogsPath = Join-Path $LogsBase "logs"
$resolvedLogs = (Resolve-Path $LogsPath -ErrorAction SilentlyContinue).Path
if ($resolvedLogs -and $resolvedLogs.TrimEnd('\') -eq $LogsPath.TrimEnd('\')) {
    Remove-Item -Recurse -Force $LogsPath
    Write-Host "  Logs apagados: " $LogsPath
} else {
    Write-Host "  Pasta logs nao encontrada ou path difere. Salta."
}

# --- 4. Confirma path exacto antes de apagar ---
Write-Host "[4/4] Confirmacao de remocao de pasta..."
Write-Host "  Pasta a apagar: " $Dest
Write-Host ""

$confirm = Read-Host "  Introduz 'APAGAR' para confirmar (ou qualquer coisa para cancelar)"
if ($confirm -ne "APAGAR") {
    Write-Host "  Cancelado. Pasta mantida."
} else {
    $exactPath = (Resolve-Path $Dest -ErrorAction SilentlyContinue).Path
    if ($exactPath -and $exactPath.TrimEnd('\') -eq $Dest.TrimEnd('\')) {
        Remove-Item -Recurse -Force $Dest
        Write-Host "  Pasta apagada: " $Dest
    } else {
        Write-Host "  ERRO: path nao corresponde a espera. Pasta nao apagada."
        throw "Confirmacao de path falhou."
    }
}

Write-Host ""
Write-Host "=== Desinstalacao concluida ==="
Write-Host "  Driver removido."
Write-Host "  Tarefa agendada removida."
Write-Host "  Logs ProgramData removidos."
if ($confirm -eq "APAGAR") {
    Write-Host "  Pasta: APAGADA"
} else {
    Write-Host "  Pasta: MANTIDA"
}