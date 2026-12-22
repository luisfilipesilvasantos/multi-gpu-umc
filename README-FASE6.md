# UMC Fase 6 - Servico user-mode multi-GPU

Data: 22 de dezembro de 2026
Pasta de trabalho: `%USERPROFILE%\driver-umc`

## O que e

A Fase 6 e o servico manager em Python (user-mode) do conceito UMC
vGPU: um pool virtual unico de 60 GB composto por:

| Pool | Capacidade |
|---|---:|
| GPU0 - RTX 5060 Ti (cuda:0) | 16384 MB |
| GPU1 - RTX 3060 (cuda:1) | 12288 MB |
| RAM do sistema (metade de 64 GB) | 32768 MB |
| **Total** | **61440 MB (60 GB)** |

Nota de ordenacao nesta maquina: `nvidia-smi` 0 = RTX 3060 e
1 = RTX 5060 Ti; em CUDA, cuda:0 = RTX 5060 Ti e cuda:1 = RTX 3060.
O servico identifica cada GPU pelo nome NVML e pela capacidade real,
nao pelo indice do nvidia-smi.

Isto ainda nao e o driver kernel vGPU. O driver sera C/C++ com WDK,
numa fase posterior. O Python aqui e so o manager em user-mode.
O objetivo e CUDA/PyTorch/ComfyUI/LLMs locais, nao jogos nem DirectX.

## Ficheiros

- `src/umc_service.py` - servico HTTP local, monitor NVML das duas
  GPUs e da RAM, log em `logs/umc_service.log`. pynvml/psutil com
  fallback se nao estiverem disponiveis.
- `src/umc_service_client.py` - cliente stdlib (urllib), 2115 bytes.
  Se o servico nao responder, entra em modo degradado em vez de falhar.
- `src/umc_integrity.py` - integridade da migracao (ver abaixo).
- `src/umc_migration.py` - `migrate_and_report(dados, destino,
  fonte=None)`: usa `migrate_block`, regista OK/ERRO em
  `logs/umc_service.log` e devolve `{ok, checksum, erro}`.
  O import e `from umc_integrity import migrate_block`, por isso
  precisa de `src/` no PYTHONPATH ou de correr de dentro de `src/`.
- `instalar-servico-umc.bat` - 2036 bytes. **Criado, nao executado.**
- `desinstalar-servico-umc.bat` - 872 bytes. **Criado, nao executado.**

Nada foi instalado. Instalar o servico precisa de aprovacao do dono.
O modo de teste de assinatura do Windows (test-signing) nao foi
ativado; existe um ponto de restauro anterior a qualquer alteracao
desse tipo (sequencia 157, "Antes modo de teste UMC vGPU").

## API local

Base: `http://127.0.0.1:8745` (so localhost)

- `GET /health` - estado basico do servico.
- `GET /pools` - capacidade, usado e livre por pool, e total.
- `GET /status` - estado completo.
- `POST /shutdown` - termina o servico. E POST; GET devolve 404.

Arranque manual (sem instalar nada):

```
python src/umc_service.py
curl -s 127.0.0.1:8745/pools
curl -s -X POST 127.0.0.1:8745/shutdown
```

## Regra de integridade (obrigatoria)

Dados nao podem perder-se nem corromper-se ao migrar entre GPUs/RAM:

1. Calcular o checksum SHA-256 do bloco antes de migrar.
2. Escrever no destino (ficheiro temporario primeiro).
3. Verificar o checksum do que foi escrito.
4. So depois de verificado, mover para o destino final e libertar
   a fonte.
5. Se falhar: remover o temporario, manter a copia original,
   levantar `IOError`, registar no log e reportar o erro.

`verify_block(caminho, checksum_esperado)` recalcula o SHA-256 e
levanta `IOError` se nao coincidir.

## Testes provados (22 dez 2026, com numeros)

### /pools (20:47)

```
gpu0 RTX 5060 Ti: capacity 16384, used 9590, free 6794
gpu1 RTX 3060:    capacity 12288, used 5675, free 6613
ram:              capacity 32768, used 20381, free 12387
total_capacity_mb: 61440
POST /shutdown: {"status": "shutting_down"}
```

`nvidia-smi` logo a seguir: 0 = RTX 3060 used 5501/12288,
1 = RTX 5060 Ti used 9330/16311. A diferenca para os valores do
servico e a normal de segundos entre medicoes. Nenhum livre
negativo, usado dos tres pools diferente entre si: cada pool le
a placa certa.

### Integridade isolada (19:30-19:38)

- Teste 1 OK: migracao basica, checksum do destino igual ao da
  fonte, fonte removida so depois da verificacao.
- `teste_corrupcao.py` passou: apos migrar, corromper 1 byte no
  destino faz `verify_block` levantar `IOError` de checksum
  mismatch.

### migrate_and_report funcional (20:50)

Bloco aleatorio de 4096 bytes migrado para ficheiro temporario:

```
{'ok': True,
 'checksum': '5f079c151ef91aa637d5cada30a271badff7ae1a31e37511132ed0eb053bf392',
 'erro': None}
destino existe: True, bytes: 4096
log: OK migracao para ...\bloco_migrado.bin checksum 5f079c...
```

Checksum verificado e linha registada em `logs/umc_service.log`.
Nada foi instalado.

## Limites honestos

- Nao ha driver kernel nem vGPU apresentada ao Windows/CUDA ainda.
  O pool de 60 GB e, nesta fase, contabilidade e monitorizacao do
  manager, nao memoria unificada acessivel a aplicacoes.
- A migracao provada e via ficheiro (blocos de bytes), ainda nao e
  transporte real de VRAM entre GPUs.
- A integridade esta ligada ao log via `umc_migration.py`, mas
  ainda nao ha endpoint no servico a usa-la.
- Os scripts de instalar/desinstalar existem mas nunca foram
  executados; o servico so correu a mao, em foreground/background.
- Aviso visto no arranque: o pacote `pynvml` esta deprecated e o
  substituto e `nvidia-ml-py`. Nao trocar enquanto funciona; se
  trocar, repetir o teste `/pools` completo.
- Falta o teste de aceitacao final da fase e qualquer job GPU real
  sobre o pool. Sem testes de stress e sem mexer em drivers,
  registo, servicos ou energia sem aprovacao do dono.
