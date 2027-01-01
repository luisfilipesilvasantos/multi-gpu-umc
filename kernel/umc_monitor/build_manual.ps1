# Manual build of umc_monitor.sys using cl.exe + link.exe directly.
# Used because the WindowsKernelModeDriver10.0 PlatformToolset is not
# registered in VS 18 (MSB8020). WDK content (headers + libs) is present.
# Build only - does NOT install, sign, or load anything.
$ErrorActionPreference = "Stop"

$vcdir  = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.52.37025"
$wdk    = "C:\Program Files (x86)\Windows Kits\10"
$projdir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$outdir = Join-Path $projdir "x64\Release"

if (-not (Test-Path $outdir)) { New-Item -ItemType Directory -Path $outdir | Out-Null }

$cl   = Join-Path $vcdir "bin\Hostx64\x64\cl.exe"
$link = Join-Path $vcdir "bin\Hostx64\x64\link.exe"

$src   = Join-Path $projdir "umc_monitor_driver.c"
$obj   = Join-Path $outdir "umc_monitor_driver.obj"
$sys   = Join-Path $outdir "umc_monitor.sys"

$inc = @(
    (Join-Path $wdk "Include\10.0.28000.0\km\crt"),
    (Join-Path $wdk "Include\10.0.28000.0\km"),
    (Join-Path $wdk "Include\10.0.28000.0\shared"),
    (Join-Path $wdk "Include\10.0.28000.0\um"),
    (Join-Path $wdk "Include\wdf\kmdf\1.33"),
    $projdir
)

Write-Host "[1/3] Compiling umc_monitor_driver.c ..."
$clArgs = @(
    "/c", "/kernel", "/O2", "/W3", "/Zl",
    "/D", "NATIVE_KERNEL", "/D", "POINTER_SIZE=8", "/D", "NDEBUG",
    "/D", "_AMD64_", "/D", "_M_X64", "/D", "_WIN64"
)
foreach ($i in $inc) { $clArgs += "/I$I" }
$clArgs += "/Fo$obj", $src
& $cl @clArgs
if ($LASTEXITCODE -ne 0) { Write-Host "COMPILE FAILED"; exit 1 }

Write-Host "[2/3] Linking umc_monitor.sys ..."
$libdir = @(
    (Join-Path $wdk "Lib\10.0.28000.0\km\x64"),
    (Join-Path $wdk "Lib\wdf\kmdf\x64\1.33")
)
$libs = @(
    "ntoskrnl.lib", "hal.lib", "bufferoverflowfastfailk.lib",
    "wdfdriverentry.lib", "wdfldr.lib", "fltMgr.lib"
)
$linkArgs = @(
    "/DEBUG:NONE", "/SUBSYSTEM:NATIVE", "/DRIVER",
    "/ENTRY:FxDriverEntry"
)
foreach ($l in $libdir) { $linkArgs += "/LIBPATH:$l" }
foreach ($l in $libs)   { $linkArgs += $l }
$linkArgs += "/OUT:$sys", $obj
& $link @linkArgs
if ($LASTEXITCODE -ne 0) { Write-Host "LINK FAILED"; exit 1 }

Write-Host "[3/3] Build OK: $sys"
Get-Item $sys | Select-Object Name, Length, LastWriteTime