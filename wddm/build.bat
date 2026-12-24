@echo off
REM UMC Virtual GPU - build script
REM Compila com WDK 10.0.22000.0 e MSVC x64
REM Sem assinatura, sem instalacao.

setlocal

set "VCVARS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvarsall.bat"
set "WDKROOT=C:\Program Files (x86)\Windows Kits\10"
set "WDKINC=%WDKROOT%\Include\10.0.22000.0"
set "WDKLIB=%WDKROOT%\Lib\10.0.22000.0"
set "WDFINC=%WDKROOT%\Include\wdf\umdf\2.33"
set "WDFLIB=%WDKROOT%\Lib\wdf\umdf\2.33"

call "%VCVARS%" x64
if %errorlevel% neq 0 (
    echo ERRO: vcvarsall falhou
    exit /b 1
)

cl /c /O2 /W4 /DUNICODE /D_UNICODE ^
    /I"%WDKINC%\um" ^
    /I"%WDKINC%\um\iddcx\1.8" ^
    /I"%WDKINC%\shared" ^
    /I"%WDFINC%" ^
    umc_vgpu_driver.cpp

if %errorlevel% neq 0 (
    echo ERRO: compilacao umc_vgpu_driver falhou
    exit /b 1
)

cl /c /O2 /W4 /DUNICODE /D_UNICODE ^
    /I"%WDKINC%\um" ^
    /I"%WDKINC%\shared" ^
    /I"%WDFINC%" ^
    dbgprint_stub.cpp

if %errorlevel% neq 0 (
    echo ERRO: compilacao dbgprint_stub falhou
    exit /b 1
)

if %errorlevel% neq 0 (
    echo ERRO: compilacao falhou
    exit /b 1
)

link /DLL /OUT:umc_vgpu_driver.dll /MACHINE:X64 ^
    umc_vgpu_driver.obj ^
    dbgprint_stub.obj ^
    "%WDKLIB%\um\x64\iddcx\1.8\iddcxstub.lib" ^
    "%WDKROOT%\Lib\wdf\umdf\x64\2.33\WdfDriverStubUm.lib"

if %errorlevel% neq 0 (
    echo ERRO: link falhou
    exit /b 1
)

echo BUILD OK
dir umc_vgpu_driver.dll

endlocal