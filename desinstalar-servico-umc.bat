@echo off
REM Desinstala o servico Windows "UMCService".
REM Executar como Administrador (clic direito -> Executar como administrador).

set SERVICE_NAME=UMCService

rem -- verificar que o servico existe --
sc query %SERVICE_NAME% >nul 2>&1
if %errorlevel% equ 1051 (
    echo [ERRO] Servico %SERVICE_NAME% nao existe.
    pause
    exit /b 1
)

rem -- parar o servico se estiver a correr --
sc query %SERVICE_NAME% | find /i "RUNNING" >nul
if %errorlevel% equ 0 (
    echo [INFO] A parar o servico %SERVICE_NAME% ...
    sc stop %SERVICE_NAME%
) else (
    echo [INFO] Servico %SERVICE_NAME% ja estava parado.
)

rem -- apagar o servico --
sc delete %SERVICE_NAME%
if %errorlevel% neq 0 (
    echo [ERRO] Falha ao apagar o servico %SERVICE_NAME%.
    pause
    exit /b 1
)

echo [OK] Servico %SERVICE_NAME% desinstalado.
pause
exit /b 0
