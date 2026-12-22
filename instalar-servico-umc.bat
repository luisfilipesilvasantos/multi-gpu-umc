@echo off
REM Instala src\umc_service.py como servico Windows "UMCService".
REM Executar como Administrador (clic direito -> Executar como administrador).

cd /d "%~dp0"

set SERVICE_NAME=UMCService
set DISPLAY_NAME=UMC Memory Service
set SCRIPT=%~dp0src\umc_service.py
set PYTHON=python

rem -- localizar python (PATH, depois launcher py) --
where python >nul 2>&1
if %errorlevel% equ 0 (
    set "PYTHON=python"
    goto :found
)
where py >nul 2>&1
if %errorlevel% equ 0 (
    set "PYTHON=py"
    goto :found
)
echo [ERRO] Python nao encontrado no PATH. Instala Python 3 com "Add to PATH".
pause
exit /b 1

:found

rem -- verificar que o script existe --
if not exist "%SCRIPT%" (
    echo [ERRO] Ficheiro nao encontrado: %SCRIPT%
    pause
    exit /b 1
)

rem -- verificar que o servico ainda nao existe --
sc query %SERVICE_NAME% >nul 2>&1
if %errorlevel% equ 0 (
    echo [ERRO] O servico %SERVICE_NAME% ja existe. Usa desinstalar-servico-umc.bat primeiro.
    pause
    exit /b 1
)

rem -- criar o servico --
echo [INFO] A registar o servico %SERVICE_NAME% ...
%PYTHON% -c "import sys; print(sys.version)" || (
    echo [ERRO] Python nao responde.
    pause
    exit /b 1
)

%PYTHON% -m pip show pywin32 >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERRO] pywin32 nao esta instalado. Executa primeiro:
    echo         %PYTHON% -m pip install pywin32
    pause
    exit /b 1
)

"%~dp0src\tools\install_service.py" 2>nul

sc create %SERVICE_NAME% binPath= "%~dp0instalar-servico-umc-wrapper.bat" start= auto
if %errorlevel% neq 0 (
    echo [ERRO] Falha ao criar o servico.
    pause
    exit /b 1
)

sc description %SERVICE_NAME% "Servico de memoria UMC (GPU0 16GB + GPU1 12GB + RAM 32GB)"

sc start %SERVICE_NAME%
if %errorlevel% neq 0 (
    echo [AVISO] Servico registado mas falhou ao iniciar.
    echo         Verifica logs\umc_service.log e tenta: sc start %SERVICE_NAME%
    pause
    exit /b 1
)

echo [OK] Servico %SERVICE_NAME% registado e em execucao.
echo      Porta: 8745  (http://127.0.0.1:8745/health)
pause
exit /b 0