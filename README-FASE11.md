# Fase 11 - selecao por prompt e colocacao inteligente

Driver UMC para Windows 11: gestor de pool de memoria
(RTX 5060 Ti 16 GB + RTX 3060 12 GB + 32 GB de RAM = 60 GB),
nao e para jogos, nao e so para ComfyUI. Prioridade dos
tiers: 5060 Ti, depois 3060, depois RAM, depois frozen em
disco em emergencia. Capacidade soma, velocidade nao.
Integridade por bloco: checksum SHA-256 antes, escrita,
verificacao, so depois libertar a origem.

## O que a Fase 11 acrescentou

1. **Tags de fase e expert** (`src/umc_blocks.py`): cada bloco
   pode declarar fase e expert; snapshot inclui as tags;
   `blocos_da_fase()` e `blocos_do_expert()` filtram. API
   anterior intacta, tags None por omissao.
2. **Preparar para o trabalho** (`UmcClient.preparar`): a
   aplicacao declara a fase, o expert ou os ids que o prompt
   vai usar; o gestor promove esses blocos para o tier mais
   quente com espaco e despromove os restantes por heat,
   executando frio-primeiro com journal e checksum. O driver
   nao le semantica do prompt sozinho.
3. **Colocacao inicial** (`tier_inicial` em
   `src/umc_strata.py`): bloco quente nasce logo em gpu0/gpu1,
   frio em RAM, overflow marcado. Colocar bem a nascenca e
   mais barato que migrar depois.
4. **Indice persistente** (`src/umc_indice.py`): registo de
   blocos em SQLite local, id como chave primaria, tier,
   tamanho, checksum, heat, ultimo acesso, pinned, fase,
   expert e caminho frozen. Ao arrancar o cliente sabe onde
   tudo esta, sem mover nada. Indice corrompido e reportado
   sem crash.

## Aceitacao

15 suites, 24 de dezembro de 2026. Novas da fase:
teste_tags 22/22, teste_preparar 31/31,
teste_colocacao_inicial 23/23, teste_indice 28/28.
Regressao das Fases 9-10 verde, incluindo teste_journal
42/42 e teste_frozen 23/23. Porta 8745 fechada, alloc
cuda:0 e cuda:1 de 0 MB para 0 MB. Nada instalado.

Nota: teste_blocos precisou de atualizacao do conjunto de
campos esperado (8 para 10, com fase e expert); o modulo
estava correcto, o teste era anterior as tags.

## Limites honestos

- Preparar depende da aplicacao declarar fase/expert/ids;
  nao ha leitura automatica do prompt.
- O indice regista onde os blocos estavam; nao reconstroi
  tensores nem move memoria ao arrancar.
- Sem driver WDDM ainda: o vGPU nao aparece no Gestor de
  Dispositivos. Apresentacao e fase futura, com aprovacao.
- Nada instalado, sem test-signing, sem servico registado.
