@echo off
REM ============================================================
REM UMC CUDA Shim - build script
REM Requires: MSVC 2022 Build Tools
REM ============================================================

setlocal EnableExtensions

set "VS_ROOT=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
set "VCVARS=%VS_ROOT%\VC\Auxiliary\Build\vcvarsall.bat"

if not exist "%VCVARS%" (
    echo [FAIL] vcvarsall.bat not found
    exit /b 1
)

set "SRC_DIR=%~dp0src"
set "OUT_DIR=%~dp0build"
set "LIB_DIR=%~dp0lib"
set "DEF_FILE=%~dp0shim_cuda.def"

if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
if not exist "%LIB_DIR%" mkdir "%LIB_DIR%"

echo === Setting up MSVC environment ===
call "%VCVARS%" x64

echo === UMC CUDA Shim build ===
cl.exe /LD /O2 /W3 /I"%SRC_DIR%" ^
    "%SRC_DIR%\shim_cuda.c" ^
    "%SRC_DIR%\pool_manager.c" ^
    /link ^
    /OUT:"%OUT_DIR%\cuda_shim.dll" ^
    /IMPLIB:"%LIB_DIR%\cuda_shim.lib" ^
    /DEF:"%DEF_FILE%" ^
    kernel32.lib user32.lib advapi32.lib

if %errorlevel%==0 (
    echo [PASS] Built: %OUT_DIR%\cuda_shim.dll
    echo Import lib:  %LIB_DIR%\cuda_shim.lib
) else (
    echo [FAIL] Build failed with error %errorlevel%
    exit /b 1
)

endlocal