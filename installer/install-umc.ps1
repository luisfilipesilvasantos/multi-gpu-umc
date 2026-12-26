# install-umc.ps1
# UMC Virtual GPU - Instalacao (requer admin)
# Copia payload, instala driver, cria tarefa agendada UMC Manager.
# ASCII, CRLF.

#requires -RunAsAdministrator

$ErrorActionPreference = "Stop"

$Raiz = Split-Path -Parent $MyInvocation.MyCommand.Path
$Payload = Join-Path $Raiz "payload"
$Dest = "C:\Program Files\UMC Virtual GPU"
$LogsBase = "C:\ProgramData\UMC Virtual GPU"

# Verifica payload.
if (-Not (Test-Path $Payload)) {
    throw "Payload nao encontrado em: " + $Payload + ". Corre build-payload.ps1 primeiro."
}

# --- 1. Copia payload para destino ---
Write-Host "[1/5] Copiando payload para " $Dest

if (Test-Path $Dest) {
    Write-Host "  Directorio ja existe. A sobrescrever..."
    Remove-Item -Recurse -Force (Join-Path $Dest "driver") -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force (Join-Path $Dest "manager") -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force (Join-Path $Dest "tools") -ErrorAction SilentlyContinue
}

foreach ($sub in @("driver", "manager", "tools")) {
    New-Item -ItemType Directory -Force (Join-Path $Dest $sub) | Out-Null
}
# Logs ficam em ProgramData, criado pelo instalador.
New-Item -ItemType Directory -Force (Join-Path $LogsBase "logs") | Out-Null

Copy-Item (Join-Path $Payload "driver\*") (Join-Path $Dest "driver\") -Force
Copy-Item (Join-Path $Payload "manager\*") (Join-Path $Dest "manager\") -Force
Copy-Item (Join-Path $Payload "tools\*") (Join-Path $Dest "tools\") -Force
Copy-Item (Join-Path $Payload "config.json") (Join-Path $Dest "config.json") -Force

Write-Host "  Payload copiado."

# --- 2. Instala driver ---
Write-Host "[2/5] Instalando driver..."

$InfPath = Join-Path $Dest "driver\umc_vgpu.inf"
if (-Not (Test-Path $InfPath)) {
    throw "umc_vgpu.inf nao encontrado em: " + $InfPath
}

# pnputil para instalar (mais compativel em Win11).
$pnputilOut = pnputil /add-driver $InfPath /install 2>&1
Write-Host ("  pnputil: " + ($pnputilOut -join " | "))

# --- 3. Verifica ROOT\UMC_VGPU e aplica update via devcon se necessario ---
Write-Host "[3/5] Verificando dispositivo ROOT\UMC_VGPU..."

$devconPath = "C:\Program Files (x86)\Windows Kits\10\Tools\10.0.28000.0\x64\devcon.exe"
if (-Not (Test-Path $devconPath)) {
    Write-Host "  devcon.exe nao encontrado em " $devconPath ". Tentando PATH..."
    $devconPath = "devcon"
}

$devconOut = cmd /c "`"$devconPath`" status ""ROOT\UMC_VGPU""" 2>&1
$devconExit = $LASTEXITCODE
$devconText = ($devconOut | Out-String)

# devcon status devolve 0 mesmo sem dispositivo; deteCCao so pelo output.
$presente = ($devconText -match 'ROOT\\DISPLAY' -or $devconText -match 'Driver is running')

if (-not $presente) {
    Write-Host "  ROOT\UMC_VGPU nao encontrado via devcon. A instalar via devcon..."
    cmd /c "`"$devconPath`" install ""$InfPath"" ""ROOT\UMC_VGPU""" 2>&1 | Out-Host
    $devconInstallExit = $LASTEXITCODE
    if ($devconInstallExit -ne 0) {
        Write-Host "  AVISO: devcon install devolveu exit code $devconInstallExit"
    }
} else {
    Write-Host "  ROOT\UMC_VGPU ja presente. A atualizar..."
    cmd /c "`"$devconPath`" update ""$InfPath"" ""ROOT\UMC_VGPU""" 2>&1 | Out-Host
    $devconUpdateExit = $LASTEXITCODE
    if ($devconUpdateExit -ne 0) {
        Write-Host "  AVISO: devcon update devolveu exit code $devconUpdateExit"
    }
}

# --- 4. Cria tarefa agendada UMC Manager ---
Write-Host "[4/5] Criando tarefa agendada UMC Manager..."

$PythonPath = "python"
$PythonExe = (Get-Command python -ErrorAction SilentlyContinue).Source
if ($PythonExe) {
    $PythonPath = $PythonExe
}

$ServiceScript = Join-Path $Dest "manager\umc_service.py"
$LogsDir = Join-Path $LogsBase "logs"
$WorkDir = Join-Path $Dest "manager"
$TaskName = "UMC Manager"
$StartBat = Join-Path $Dest "tools\start-manager.bat"

# Garante que a pasta tools existe.
New-Item -ItemType Directory -Force (Join-Path $Dest "tools") | Out-Null

# Escreve start-manager.bat com python path resolvido.
$BatContent = "@echo off`r`n" +
              "cd /d `"$($Dest -replace '\\', '\\')\manager`"`r`n" +
              "`"$($PythonPath)`" -u umc_service.py >> `"$($LogsBase -replace '\\', '\\')\logs\manager.log`" 2>&1`r`n"
$BatContent | Set-Content -Path $StartBat -Encoding ASCII
Write-Host ("  start-manager.bat criado em: " + $StartBat)

# Remove tarefa anterior se existir.
$existingTask = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($existingTask) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "  Tarefa anterior removida."
}

$Action = New-ScheduledTaskAction -Execute $StartBat -WorkingDirectory $WorkDir
$Trigger = New-ScheduledTaskTrigger -AtLogOn
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Description "UMC Virtual GPU Manager Service" -Force | Out-Null

Write-Host "  Tarefa agendada 'UMC Manager' criada (gatilho: logon)."

# --- 5. Guarda python path em config.json e corre query ---
Write-Host "[5/5] A guardar config e correr query_umc_pool..."

$configPath = Join-Path $Dest "config.json"
$config = @{
    python_path = $PythonPath
    driver_dest = $Dest
} | ConvertTo-Json
$config | Set-Content -Path $configPath -Encoding UTF8

$QueryExe = Join-Path $Dest "tools\query_umc_pool.exe"
if (Test-Path $QueryExe) {
    & $QueryExe 2>&1 | Out-Host
} else {
    Write-Host "  query_umc_pool.exe nao encontrado. Salta query."
}

Write-Host ""
Write-Host "=== Instalacao concluida ==="
Write-Host "  Destino: " $Dest
Write-Host "  Tarefa agendada: UMC Manager (logon)"
Write-Host "  Log: " (Join-Path $LogsBase "logs")