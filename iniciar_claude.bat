@echo off
set ANTHROPIC_BASE_URL=<o URL do teu proxy>
set ANTHROPIC_AUTH_TOKEN=<a tua key>
set ANTHROPIC_MODEL=<nome exato do qwen no proxy>
set ANTHROPIC_DEFAULT_HAIKU_MODEL=<nome exato do qwen no proxy>
set ANTHROPIC_DEFAULT_SONNET_MODEL=<nome exato do qwen no proxy>
cd /d D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable\UMC_v4_strata
claude --dangerously-skip-permissions