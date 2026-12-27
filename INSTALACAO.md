# UMC Virtual GPU — Instalacao e cuidados

> Estado: projecto pessoal, provado na maquina do autor em 26 dez 2026.
> Nao e produto de producao. Nenhum driver e 100% seguro; le os limites
> e a recuperacao antes de instalar.

## O que e

Driver Windows 11 (IddCx, monitor virtual) + manager cooperativo que
gere um pool de memoria: GPU0 16 GB + GPU1 12 GB + 32 GB RAM = 60 GB
(61440 MB). Blocos migram GPU -> GPU -> RAM por calor/pressao, com
checksum SHA-256 verificado no destino antes de libertar a fonte.

Nao e fusao de hardware, nao e para jogos e nao torna qualquer
programa automaticamente capaz de usar 60 GB. So aplicacoes ligadas
ao cliente UMC usam a migracao. A capacidade soma; a velocidade nao.

## Configuracao provada

- Windows 11, test-signing ligado, Secure Boot desligado.
- RTX 5060 Ti 16 GB (cuda:0) + RTX 3060 12 GB (cuda:1), driver NVIDIA 621.47.
- 64 GB RAM; pool usa 32 GB.
- Manager compilado umc_manager.exe (sem Python nem torch em runtime);
  Python/PyInstaller so para construir o payload. Testes/app cliente
  usam Python com torch CUDA.
- Sem devcon: umc_device.exe (SetupAPI) cria/remove ROOT\UMC_VGPU.

Outra configuracao pode funcionar, mas nao esta provada. Os valores
16384/12288/32768 MB estao fixos no driver 1.0.0.15.

## Antes de instalar

1. Cria um ponto de restauro do Windows.
2. Confirma que consegues recuperar um desktop preso (seccao Recuperacao).
3. O driver e test-signed: exige test-signing ligado e o certificado
   de teste em LocalMachine Root + TrustedPublisher. Isto reduz a
   proteccao de arranque; so faz em maquina tua.
4. Constroi o payload: `installer\build-payload.ps1`
   (driver INF/DLL/CAT assinados + umc_manager.exe + umc_device.exe +
   query_umc_pool.exe).

## Instalar

```powershell
cd installer
.\install-umc.bat
```

O instalador, como administrador:

- copia para `C:\Program Files\UMC Virtual GPU` (driver/manager/tools);
- logs em `C:\ProgramData\UMC Virtual GPU\logs`;
- publica o pacote com pnputil e cria ROOT\UMC_VGPU com umc_device.exe;
- cria a tarefa agendada **UMC Manager** (arranque no logon);
- corre query_umc_pool: deve mostrar total_mb 61440.

Verificar:

```powershell
Start-ScheduledTask "UMC Manager"
Invoke-RestMethod http://127.0.0.1:8745/health
Invoke-RestMethod http://127.0.0.1:8745/pools
& "C:\Program Files\UMC Virtual GPU\tools\query_umc_pool.exe"
```

Provado: instalacao limpa, desinstalacao limpa, reinstalacao e reboot
com driver + manager automaticos (26 dez 2026).

## Desinstalar

```powershell
cd installer
.\uninstall-umc.bat
```

Para a tarefa e o processo manager, desactiva/remove o dispositivo,
apaga todos os pacotes oem*.inf do umc_vgpu.inf no driver store,
apaga logs e, apos escreveres APAGAR, apaga a pasta de instalacao.
Nao desliga test-signing nem remove o certificado de teste.

## Recuperacao

Se o desktop ficar preto/preso apos instalar ou actualizar:

1. Ctrl+Shift+Esc, Executar nova tarefa, `powershell` como administrador.
2. Desactiva o dispositivo:

```powershell
& "C:\Program Files (x86)\Windows Kits\10\Tools\10.0.28000.0\x64\devcon.exe" disable "ROOT\UMC_VGPU"
```

3. Reinicia o Explorer ou o PC. As GPUs fisicas e o driver NVIDIA
   nao sao tocados pelo UMC.

ACCESS_LOST nas primeiras tentativas de AssignSwapChain e conhecido:
o Windows reatribui e a swapchain fica activa. Log do driver:
`C:\Users\Public\umc_vgpu.log`.

## Limites honestos

- Monitor virtual nao acelera nada sozinho; nao soma VRAM real no
  Task Manager (contadores podem mostrar N/A).
- Sem assinatura de producao Microsoft/WHQL: test-signing obrigatorio.
- Construir payload depende de PyInstaller e csc (Framework64);
  instalar/correr nao depende de devcon nem Python. Manager exe nao
  inclui NVML: pools mostra capacidade certa com available false.
- Transporte no manager exige torch; sem torch usa cliente/executor.
- Escala provada: 8 GiB e modelo Qwen4 completo 23,40 GB (88 blocos)
  migrados sob pressao e reconstruidos com hash igual; app real CLIP
  ViT-L distribuida GPU/GPU/RAM com logits iguais a referencia CPU;
  LLM Qwen2.5-0.5B gera tokens greedy distribuido GPU/GPU/RAM iguais
  a referencia CPU; Wan2.1 14B local 31.272 MB (maior que as duas
  VRAM somadas) carregado em stream para os tiers e movido sob pressao
  com checksum de fatias igual. ComfyUI/llama-server/jogos sem
  integracao UMC nao ganham nada e podem dar OOM a maneira deles.
- Corrupcao injectada no destino e detectada por checksum e a fonte
  fica intacta; nao e garantia contra todas as falhas de hardware.

## Fases provadas

Pressao manager, app cliente, IOCTL driver-cliente 61440 MB,
instalador automatico, corrupcao injectada, blocos modelo real,
inferencia distribuida igual a referencia CPU, desinstalar/reinstalar,
reboot, escala 8 GiB, modelo completo 23,40 GB, app CLIP real,
instalador sem devcon, manager exe sem Python/torch, LLM a gerar
tokens e Wan 14B maior que a VRAM somada sob pressao.
Ver historico de commits do repositorio.
