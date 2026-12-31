@echo off
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat"
cd /d %~dp0
call "%VCVARS%" x64 >nul
cl /nologo /O2 /I src src\umc_pool_test.c /Fe:umc_pool_test.exe
