@echo off
REM ============================================================
REM UMC Torch Allocator - build script
REM Builds umc_torch_alloc.dll for CUDAPluggableAllocator
REM Requires: MSVC 2022 Build Tools, CUDA Toolkit 13.x
REM ============================================================

setlocal EnableExtensions

set "VS_ROOT=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
set "VCVARS=%VS_ROOT%\VC\Auxiliary\Build\vcvarsall.bat"

if not exist "%VCVARS%" (
    echo [FAIL] vcvarsall.bat not found
    exit /b 1
)

REM CUDA include/lib paths (adjust if CUDA installed elsewhere)
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
if not exist "%CUDA_PATH%\include\cuda_runtime.h" (
    echo [FAIL] CUDA headers not found at %CUDA_PATH%
    exit /b 1
)

set "SRC_DIR=%~dp0src"
set "OUT_DIR=%~dp0build"
set "DEF_FILE=%~dp0src\umc_torch_alloc.def"
set "OUT_DLL=%OUT_DIR%\umc_torch_alloc.dll"

if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

echo === Setting up MSVC environment ===
call "%VCVARS%" x64

echo === UMC Torch Allocator build ===
cl.exe /LD /O2 /W3 ^
    /I"%CUDA_PATH%\include" ^
    "%SRC_DIR%\umc_torch_alloc.c" ^
    /link ^
    /OUT:"%OUT_DLL%" ^
    /DEF:"%DEF_FILE%" ^
    "%CUDA_PATH%\lib\x64\cudart.lib" ^
    kernel32.lib

if %errorlevel%==0 (
    echo [PASS] Built: %OUT_DLL%
    echo Import lib: %OUT_DIR%\umc_torch_alloc.lib
) else (
    echo [FAIL] Build failed with error %errorlevel%
    exit /b 1
)

endlocal