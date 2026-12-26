@echo off
REM UMC Virtual GPU - Instalador (requer admin)
REM Chama install-umc.ps1 como administrator.
REM ASCII, CRLF.

REM Eleva para admin se necessario.
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo A elevar para administrator...
    powershell -Command "Start-Process '%~f0' -Verb RunAs"
    exit /b
)

set PS1="%~dp0install-umc.ps1"
echo A executar instalacao...
powershell -NoProfile -ExecutionPolicy Bypass -File %PS1%
if %errorlevel% neq 0 (
    echo.
    echo ERRO: Instalacao falhou. Exit code: %errorlevel%
    pause
    exit /b %errorlevel%
)

echo.
echo Instalacao concluida.
pause