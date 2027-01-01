@echo off
REM Build umc_monitor.sys — Phase B skeleton
REM Run from: C:\Users\luisf\driver-umc\kernel\umc_monitor\

set WDK_ROOT=C:\Program Files (x86)\Windows Kits\10
set MSBUILD=C:\Program Files\Microsoft Visual Studio\18\Community\MSBuild\Current\Bin\MSBuild.exe

"%MSBUILD%" umc_monitor.vcxproj /p:Configuration=Release /p:Platform=x64 /p:WDKVersionDir="%WDK_ROOT%" /p:KMDF_VERSION_MAJOR=1 /p:KMDF_VERSION_MINOR=33 /v:minimal
if %ERRORLEVEL% NEQ 0 (
    echo BUILD FAILED — error %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)
echo BUILD OK