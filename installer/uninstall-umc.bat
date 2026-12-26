@echo off
REM UMC Virtual GPU - Desinstalador (requer admin)
REM Chama uninstall-umc.ps1 como administrator.
REM ASCII, CRLF.

REM Eleva para admin se necessario.
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo A elevar para administrator...
    powershell -Command "Start-Process '%~f0' -Verb RunAs"
    exit /b
)

set PS1="%~dp0uninstall-umc.ps1"
echo A executar desinstalacao...
powershell -NoProfile -ExecutionPolicy Bypass -File %PS1%
if %errorlevel% neq 0 (
    echo.
    echo ERRO: Desinstalacao falhou. Exit code: %errorlevel%
    pause
    exit /b %errorlevel%
)

echo.
echo Desinstalacao concluida.
pause