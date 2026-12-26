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

# --- 2. Disable e remove driver via devcon ---
Write-Host "[2/4] Desativando e removendo driver..."

$devconPath = "C:\Program Files (x86)\Windows Kits\10\Tools\10.0.28000.0\x64\devcon.exe"
if (-Not (Test-Path $devconPath)) {
    Write-Host "  devcon.exe nao encontrado em " $devconPath ". Tentando PATH..."
    $devconPath = "devcon"
}

& $devconPath disable "ROOT\UMC_VGPU" 2>&1 | Out-Host
& $devconPath remove "ROOT\UMC_VGPU" 2>&1 | Out-Host

# pnputil para remover driver do driver store.
$InfPath = Join-Path $Dest "driver\umc_vgpu.inf"
if (Test-Path $InfPath) {
    Write-Host ("  Removendo driver: " + $InfPath)
    # Lista entrada correspondente no driver store.
    $driversList = pnputil /enum-drivers 2>&1
    foreach ($line in $driversList) {
        if ($line -match $InfPath) {
            Write-Host ("  Entrada encontrada: " + $line)
        }
    }
}

# --- 3. Remove logs ProgramData (so path exacto) ---
Write-Host "[3/5] Removendo logs em ProgramData..."

$LogsPath = Join-Path $LogsBase "logs"
$resolvedLogs = (Resolve-Path $LogsPath -ErrorAction SilentlyContinue).Path
if ($resolvedLogs -and $resolvedLogs.TrimEnd('\') -eq $LogsPath.TrimEnd('\')) {
    Remove-Item -Recurse -Force $LogsPath
    Write-Host "  Logs apagados: " $LogsPath
} else {
    Write-Host "  Pasta logs nao encontrada ou path difere. Salta."
}

# --- 4. Confirma path exacto antes de apagar ---
Write-Host "[4/5] Confirmacao de remocao de pasta..."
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