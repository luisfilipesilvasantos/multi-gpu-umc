# UMC Fase 9 - execucao, API user-mode e coordenador

Driver UMC para Windows 11: servico gestor em background mais API
user-mode que apresenta RTX 5060 Ti 16 GB + RTX 3060 12 GB + 32 GB
de RAM como um pool gerido de 60 GB para aplicacoes CUDA/PyTorch/LLM.
Nao e fusao de hardware, nao e para jogos, nao e uma GPU transparente
de 60 GB para qualquer programa. Colocacao por calor (conceito
Strata): o mais necessario reside nas VRAMs, o resto em RAM/frozen.
Integridade obrigatoria: checksum por bloco, escrever destino,
verificar, so entao libertar a origem; em falha manter o original,
registar e reportar.

Ordenacoes nesta maquina, sempre distintas: cuda:0 = RTX 5060 Ti,
cuda:1 = RTX 3060; nvidia-smi 0 = RTX 3060, 1 = RTX 5060 Ti.

## O que a Fase 9 acrescentou

1. Executor do plano Strata (`src/umc_executor.py`): pre-valida o
   plano inteiro antes de mover (ids/tensores existem, pinned nao
   muda de tier, destino frozen recusado), move em sequencia,
   substitui tensor e tier so com ok=True, para e reporta em falha.
   `set_tier` em `src/umc_blocks.py`.
2. API user-mode do driver (`src/umc_client.py`): `UmcClient`, um
   por processo, registo de blocos com heat, plano e execucao local
   dentro do processo dono dos tensores. O servico nunca move
   tensores de outras aplicacoes.
3. Troca de fase com ordem frio-primeiro: destinos ordenados
   frozen, ram, gpu1, gpu0, heat descendente dentro do destino.
   A VRAM esvazia antes de encher, evitando OOM numa placa cheia.
4. Servico como coordenador Windows (`src/umc_service.py`):
   `POST /plan` devolve o plano Strata a partir de metadados
   validados, `POST /report-placement` regista o placement por app,
   `GET /placements` mostra o ultimo por app. Sem tensores nem
   caminhos de ficheiros; pedidos invalidos devolvem 400;
   `POST /execute-plan` nao existe (404) por desenho.

## Aceitacao, 23 Dez 2026, 7 suites PASS exit 0

- `teste_blocos.py` PASS: ordem por heat, duplicados, size<=0 e
  remocao de pinned recusados.
- `teste_strata.py` PASS: modelo sintetico 40960 MB, gpu0 16384,
  gpu1 12288, resto em ram, overflow marcado.
- `teste_executor.py` PASS: 2 movidos, SHA-256 preservados,
  alloc 0->0 nas duas GPUs, frozen recusado.
- `teste_client.py` PASS: 2 movidos, frio-primeiro confirmado
  (destinos gpu1 antes de gpu0), alloc 0->0.
- `teste_fases.py` PASS: 2 fases, vae->ram antes de qualquer
  movimento para gpu0, alloc 0->0.
- `teste_coordenador.py` PASS 22/22, porta 8745 fechada no fim.
- `teste_aceitacao_fase8.py` PASS 28/28, /transport-test com
  lock 409 em paralelo, porta fechada.

Numeros de fase medidos antes: fase 1 encoder+vae em gpu0 e
difusao-a em gpu1 em 0.578 s; fase 2 vae gpu0->ram a 6668 MiB/s
primeiro, depois encoder->gpu1, difusoes->gpu0, 0.622 s, SHA
preservados. Transporte 256 MiB: RAM->5060 Ti 5745 MiB/s,
5060 Ti->3060 1308 MiB/s, 3060->RAM 1539 MiB/s. A perna da
3060 em PCIe x4 e o gargalo: tier de residencia longa, nao de
transito nem de dados por token/passo.

## Limites honestos

- Nada instalado: sem servico Windows registado, sem driver
  kernel/WDDM, sem test-signing. Isso precisa de aprovacao
  explicita e e fase posterior.
- Sem journaling/recovery: um crash a meio de um plano pode
  deixar tiers a mentir.
- Tier frozen ainda nao executavel: o plano coloca la, o
  transporte recusa. Falta ficheiro mapeado em NVMe com checksum.
- Capacidades fixas gpu0/gpu1; falta descoberta NVML de N GPUs
  por UUID, nunca por indice.
- O plano enche tiers ate a capacidade nominal; falta margem de
  packing para uso real.
- Um cliente por processo sobre registo global; sem perfis/quotas
  por aplicacao ainda.

## Commits da fase

- `fd8e39e` executor do plano Strata, set_tier, 22/22 PASS
- `de75f98` API user-mode, troca de fase frio-primeiro, PASS
- `04532bf` servico coordenador, PASS

Pasta de trabalho: `%USERPROFILE%\driver-umc`.
