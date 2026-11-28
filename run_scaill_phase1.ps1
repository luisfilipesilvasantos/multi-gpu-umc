<#
.SYNOPSIS
    SCAIL-2 Phase 1: Baseline Testing with aimodo disabled
    Starts ComfyUI with UMC v4 multi-GPU placement manager (GPU priority [1, 0])

.DESCRIPTION
    Executes the Phase 1 baseline test for SCAIL-2 workflow validation.
    Sets required environment variables and launches ComfyUI with UMC v4 placement.

.PARAMETER ComfyUIDir
    Path to ComfyUI directory (default: ..\ComfyUI relative to script)

.PARAMETER PythonExe
    Path to Python embedded executable (default: ..\python_embeded\python.exe)

.PARAMETER UMCVram
    Virtual VRAM limit in GB for first GPU (default: 48)

.PARAMETER UMCVramPerGPU
    VRAM per GPU as JSON array string (default: '[11, 15]')

.PARAMETER GPUPriority
    GPU priority list as JSON array string (default: '[1, 0]')

.PARAMETER NoPrefetch
    Disable predictive prefetch (default: false)

.PARAMETER Help
    Show usage information

.EXAMPLE
    .\run_scaill_phase1.ps1

.EXAMPLE
    .\run_scaill_phase1.ps1 -ComfyUIDir "D:\ComfyUI" -UMCVramPerGPU '[11, 15]' -GPUPriority '[1, 0]'
#>

param(
    [Parameter(Mandatory = $false)]
    [string]$ComfyUIDir = "..\ComfyUI",

    [Parameter(Mandatory = $false)]
    [string]$PythonExe = "..\python_embeded\python.exe",

    [Parameter(Mandatory = $false)]
    [float]$UMCVram = 48,

    [Parameter(Mandatory = $false)]
    [string]$UMCVramPerGPU = '[11, 15]',

    [Parameter(Mandatory = $false)]
    [string]$GPUPriority = '[1, 0]',

    [Parameter(Mandatory = $false)]
    [switch]$NoPrefetch,

    [Parameter(Mandatory = $false)]
    [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptName = [System.IO.Path]::GetFileName($PSCommandPath)
$ScriptDir = [System.IO.Path]::GetDirectoryName($PSCommandPath)

function Show-Usage {
    Write-Output "Usage: $ScriptName [-ComfyUIDir <path>] [-PythonExe <path>] [-UMCVram <GB>] [-UMCVramPerGPU '<json>'] [-GPUPriority '<json>'] [-NoPrefetch] [-Help]"
    Write-Output ""
    Write-Output "  -ComfyUIDir      Path to ComfyUI directory (default: ..\ComfyUI)"
    Write-Output "  -PythonExe       Path to Python executable (default: ..\python_embeded\python.exe)"
    Write-Output "  -UMCVram         Virtual VRAM limit in GB (default: 48)"
    Write-Output "  -UMCVramPerGPU   VRAM per GPU as JSON array (default: '[11, 15]')"
    Write-Output "  -GPUPriority     GPU priority as JSON array (default: '[1, 0]')"
    Write-Output "  -NoPrefetch      Disable predictive prefetch"
    Write-Output "  -Help            Show this help"
}

if ($Help) {
    Show-Usage
    exit 0
}

# Resolve paths
$ComfyUIDir = [System.IO.Path]::GetFullPath([System.IO.Path]::Combine($ScriptDir, $ComfyUIDir))
$PythonExe = [System.IO.Path]::GetFullPath([System.IO.Path]::Combine($ScriptDir, $PythonExe))

if (-not (Test-Path -LiteralPath $ComfyUIDir)) {
    [Console]::Error.WriteLine("${ScriptName}: error: ComfyUI directory not found: $ComfyUIDir")
    exit 1
}

if (-not (Test-Path -LiteralPath $PythonExe)) {
    [Console]::Error.WriteLine("${ScriptName}: error: Python executable not found: $PythonExe")
    exit 1
}

$MainPy = Join-Path $ComfyUIDir "main.py"
if (-not (Test-Path -LiteralPath $MainPy)) {
    [Console]::Error.WriteLine("${ScriptName}: error: main.py not found in ComfyUI dir: $MainPy")
    exit 1
}

# Validate JSON arrays
try {
    $priority = $GPUPriority | ConvertFrom-Json
    $vramPerGpu = $UMCVramPerGPU | ConvertFrom-Json
} catch {
    [Console]::Error.WriteLine("${ScriptName}: error: Invalid JSON in GPUPriority or UMCVramPerGPU")
    exit 2
}

# Set environment variables for UMC v4 placement
$env:UMC_V4_AIMDO_MULTIGPU = "0"
$env:UMC_V4_MULTI_GPU = "1"
$env:UMC_V4_GPU_PRIORITY = $GPUPriority
$env:UMC_V4_VRAM_PER_GPU = $UMCVramPerGPU
$env:UMC_V4_HEAT_POLICY = "1"

Write-Output "=== SCAIL-2 Phase 1: Baseline Testing (aimodo disabled) ==="
Write-Output "ComfyUI Dir:  $ComfyUIDir"
Write-Output "Python Exe:   $PythonExe"
Write-Output "GPU Priority: $GPUPriority"
Write-Output "VRAM/GPU:     $UMCVramPerGPU"
Write-Output "Aimodo:       DISABLED (UMC_V4_AIMDO_MULTIGPU=0)"
Write-Output "Multi-GPU:    ENABLED (UMC_V4_MULTI_GPU=1)"
Write-Output "Heat Policy:  ON (UMC_V4_HEAT_POLICY=1)"
Write-Output ""

# Build command
$comfyArgs = @("--windows-standalone-build")
if ($NoPrefetch) {
    $comfyArgs += "--no-prefetch"
}

$cmd = @(& $PythonExe -s $MainPy @comfyArgs)

Write-Output "Starting ComfyUI..."
Write-Output "Command: $PythonExe -s $MainPy $($comfyArgs -join ' ')"
Write-Output ""

# Execute
try {
    & $PythonExe -s $MainPy @comfyArgs
} catch {
    [Console]::Error.WriteLine("${ScriptName}: error: ComfyUI exited with exception: $_")
    exit 3
}

exit $LASTEXITCODE