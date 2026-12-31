@echo off
cd /d "%~dp0"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cl /nologo /O2 /Fe:umc_blockmap_test.exe umc_blockmap_test.c
if %errorlevel% neq 0 exit /b 1
"%~dp0umc_blockmap_test.exe"