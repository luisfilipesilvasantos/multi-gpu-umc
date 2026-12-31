@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cl /nologo /O2 /W3 bench_block_words.c /Febench_block_words.exe
echo EXIT_CODE=%ERRORLEVEL%
