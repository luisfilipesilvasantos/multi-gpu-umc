@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64

echo === Building cuda_shim.dll ===
cd /d "%~dp0"
cl.exe /LD /O2 /W3 /Isrc src\shim_cuda.c src\pool_manager.c /link /OUT:build\cuda_shim.dll /IMPLIB:lib\cuda_shim.lib /DEF:shim_cuda.def kernel32.lib user32.lib advapi32.lib
if %errorlevel% neq 0 (
    echo [FAIL] DLL build failed
    exit /b 1
)
echo [PASS] DLL built

echo === Building test_overflow.exe ===
cl.exe /O2 /W3 /Isrc src\test_overflow.c /link /OUT:build\test_overflow.exe /IMPLIB:lib\test_overflow.lib kernel32.lib user32.lib
if %errorlevel% neq 0 (
    echo [FAIL] test build failed
    exit /b 1
)
echo [PASS] test_overflow.exe built