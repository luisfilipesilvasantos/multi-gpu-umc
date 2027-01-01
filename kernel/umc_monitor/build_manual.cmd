@echo off
REM Manual build of umc_monitor.sys using cl.exe + link.exe directly.
REM Used because the WindowsKernelModeDriver10.0 PlatformToolset is not
REM registered in VS 18 (MSB8020). WDK content (headers + libs) is present.
REM This does NOT install or sign anything - build only.

setlocal enabledelayedexpansion

set "VCDIR=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.52.37025"
set "WDKROOT=C:\Program Files (x86)\Windows Kits\10"
set "OUTDIR=%~dp0x64\Release"

if not exist "%OUTDIR%" mkdir "%OUTDIR%"

set "CL=%VCDIR%\bin\Hostx64\x64\cl.exe"
set "LINK=%VCDIR%\bin\Hostx64\x64\link.exe"

REM ---- includes ----
set "INC=/I "%WDKROOT%\Include\10.0.22000.0\km" ^
      /I "%WDKROOT%\Include\10.0.22000.0\shared" ^
      /I "%WDKROOT%\Include\10.0.22000.0\um" ^
      /I "%WDKROOT%\Include\10.0.28000.0\km" ^
      /I "%WDKROOT%\Include\10.0.28000.0\shared" ^
      /I "%WDKROOT%\Include\wdf\kmdf\1.33" ^
      /I "%~dp0""

set "DEFS=/D NATIVE_KERNEL /D POINTER_SIZE=8 /D NDEBUG"

REM ---- compile ----
echo [1/3] Compiling umc_monitor_driver.c ...
"%CL%" /c /kernel /O2 /W3 /Zl %DEFS% %INC% ^
    /Fo"%OUTDIR%\umc_monitor_driver.obj" ^
    "%~dp0umc_monitor_driver.c"
if errorlevel 1 (
    echo COMPILE FAILED
    exit /b 1
)

REM ---- link ----
echo [2/3] Linking umc_monitor.sys ...
set "LIBDIR=/LIBPATH:"%WDKROOT%\Lib\10.0.28000.0\km\x64" ^
          /LIBPATH:"%WDKROOT%\Lib\wdf\kmdf\x64\1.33""
set "LIBS=ntoskrnl.lib hal.lib bufferoverflowfastfailk.lib ^
          wdfdriverentry.lib wdfldr.lib fltMgr.lib"

"%LINK%" /DEBUG:NONE /SUBSYSTEM:NATIVE /DRIVER ^
    /ENTRY:FxDriverEntry /BASE:0x10000 ^
    %LIBDIR% %LIBS% ^
    /OUT:"%OUTDIR%\umc_monitor.sys" ^
    "%OUTDIR%\umc_monitor_driver.obj"
if errorlevel 1 (
    echo LINK FAILED
    exit /b 1
)

echo [3/3] Build OK: %OUTDIR%\umc_monitor.sys
dir "%OUTDIR%\umc_monitor.sys"
endlocal