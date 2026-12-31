@echo off
cd /d %~dp0
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat"
call "%VCVARS%" x64 >nul
cl /nologo /O2 umc_shim_app.c /Fe:umc_shim_app.exe
if %ERRORLEVEL% NEQ 0 (echo FAIL: compile & exit /b 1)
echo PASS: built umc_shim_app.exe
