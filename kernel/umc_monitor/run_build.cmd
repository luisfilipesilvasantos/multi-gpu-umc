@echo off
set WDK_ROOT=C:\Program Files (x86)\Windows Kits\10
set MSBUILD=C:\Program Files\Microsoft Visual Studio\18\Community\MSBuild\Current\Bin\MSBuild.exe
"%MSBUILD%" umc_monitor.vcxproj /p:Configuration=Release /p:Platform=x64 /p:WDKVersionDir="%WDK_ROOT%" /p:KMDF_VERSION_MAJOR=1 /p:KMDF_VERSION_MINOR=33 /v:minimal
exit /b %ERRORLEVEL%