@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cl /nologo /Od /Fe:umc_prefetch_test.exe umc_prefetch_test.c kernel32.lib