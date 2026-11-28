@echo off
REM UMC v4 - Push to GitHub
REM Execute este script para fazer push do repositório

cd /d "D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable\UMC_v4_strata"

echo ============================================
echo    UMC v4 - Push to GitHub
echo ============================================
echo.

echo [*] Verificando autenticacao GitHub CLI...
gh auth status

echo.
echo [*] Status do repositorio local:
git status --short

echo.
echo [*] Commits locais:
git log --oneline -5

echo.
echo [*] Remote configurado:
git remote -v

echo.
echo [*] Tentando push para origin/main...
git push -u origin main

echo.
echo ============================================
echo    Concluido!
echo ============================================
pause