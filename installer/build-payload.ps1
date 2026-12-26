# build-payload.ps1
# UMC Virtual GPU - Build de payload para instalacao
# Copia artefactos de build para installer/payload/
# ASCII, CRLF, sem acentos.

$ErrorActionPreference = "Stop"

$Raiz = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Payload = Join-Path $Raiz "installer\payload"

# Limpa payload anterior.
if (Test-Path $Payload) {
    Remove-Item -Recurse -Force $Payload
}

# Estrutura de pastas.
foreach ($sub in @("driver", "manager", "tools")) {
    New-Item -ItemType Directory -Force (Join-Path $Payload $sub) | Out-Null
}

# --- driver ---
foreach ($f in @("umc_vgpu.inf", "umc_vgpu_driver.dll", "umc_vgpu.cat")) {
    $src = Join-Path $Raiz ("wddm\" + $f)
    if (-Not (Test-Path $src)) {
        throw "Ficheiro obrigatorio em falta: " + $src
    }
    Copy-Item $src (Join-Path $Payload ("driver\" + $f))
    Write-Host ("driver/" + $f + " copiado.")
}

# --- manager ---
$srcManager = Join-Path $Raiz "src"
if (-Not (Test-Path $srcManager)) {
    throw "Directorio obrigatorio em falta: " + $srcManager
}
$dstManager = Join-Path $Payload "manager"
Get-ChildItem $srcManager -Filter "*.py" | ForEach-Object {
    Copy-Item $_.FullName (Join-Path $dstManager $_.Name)
    Write-Host ("manager/" + $_.Name + " copiado.")
}

# --- tools ---
$srcTool = Join-Path $Raiz "query_umc_pool.exe"
if (-Not (Test-Path $srcTool)) {
    throw "Ferramenta obrigatoria em falta: " + $srcTool
}
Copy-Item $srcTool (Join-Path $Payload ("tools\" + "query_umc_pool.exe"))
Write-Host "tools/query_umc_pool.exe copiado."

# Compila umc_manager.exe com PyInstaller (onefile, sem torch).
$pyinstaller = "C:\Users\luisf\AppData\Roaming\Python\Python312\Scripts\pyinstaller"
if (-Not (Test-Path $pyinstaller)) {
    $pyinstaller = "pyinstaller"
}
$pyCmd = Get-Command $pyinstaller -ErrorAction SilentlyContinue
if (-Not $pyCmd) {
    throw "PyInstaller nao encontrado. Instala com: pip install pyinstaller"
}
$managerSrc = Join-Path $Raiz "src\umc_service.py"
if (-Not (Test-Path $managerSrc)) {
    throw "Ficheiro obrigatorio em falta: " + $managerSrc
}
$managerOut = Join-Path $Payload "manager\umc_manager.exe"
& $pyinstaller --onefile --console --name umc_manager `
    --distpath (Join-Path $Payload "manager") `
    --workpath (Join-Path $env:TEMP "umc_build") `
    --specpath (Join-Path $env:TEMP "umc_spec") `
    --add-data ($Raiz + "\src;.") `
    --paths (Join-Path $Raiz "src") `
    --exclude-module torch `
    $managerSrc
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller falhou ao compilar umc_manager.exe (exit " + $LASTEXITCODE + ")"
}
Write-Host "manager/umc_manager.exe compilado."

# Compila umc_device.exe com csc Framework64.
$srcDevice = Join-Path $Raiz "installer\umc_device.cs"
if (-Not (Test-Path $srcDevice)) {
    throw "Ficheiro obrigatorio em falta: " + $srcDevice
}
$csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-Not (Test-Path $csc)) {
    throw "csc.exe nao encontrado: " + $csc
}
$deviceExe = Join-Path $Payload "tools\umc_device.exe"
& $csc /nologo /out:$deviceExe $srcDevice
if ($LASTEXITCODE -ne 0) {
    throw "csc falhou ao compilar umc_device.cs (exit " + $LASTEXITCODE + ")"
}
Write-Host "tools/umc_device.exe compilado."

# --- config.json base ---
$config = @{
    python_path = ""
    driver_dest = "C:\Program Files\UMC Virtual GPU"
} | ConvertTo-Json
$config | Set-Content -Path (Join-Path $Payload "config.json") -Encoding UTF8
Write-Host "config.json criado."

Write-Host ""
Write-Host "=== payload construido em: " $Payload "==="
Write-Host ""

# Arvore com tamanhos.
Write-Host "=== Arvore payload ==="
foreach ($f in Get-ChildItem $Payload -Recurse | Sort-Object FullName) {
    if ($f.PSIsContainer) { continue }
    $size = [math]::Round($f.Length / 1024, 1)
    $rel = $f.FullName.Substring($Payload.Length + 1)
    Write-Host ("{0,-45} {1,8} KB" -f $rel, $size)
}
Write-Host ""
Write-Host "Build-payload concluido."