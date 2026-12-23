# UMC Fase 8 — registo de blocos, placement Strata e transporte no serviço

Pasta de trabalho: `%USERPROFILE%\driver-umc`

A Fase 8 junta três peças ao serviço user-mode da Fase 6 e ao transporte
real de VRAM da Fase 7: um registo de blocos com calor medido, um plano
de placement Strata e um endpoint de transporte dentro do serviço.
Nada está instalado: o serviço corre à mão, sem test-signing e sem
driver kernel.

Ordenações das placas (não confundir):

- `nvidia-smi 0` = RTX 3060 12 GB, `nvidia-smi 1` = RTX 5060 Ti 16 GB
- `cuda:0` = RTX 5060 Ti 16 GB (`gpu0`, tier quente)
- `cuda:1` = RTX 3060 12 GB (`gpu1`, tier morno, slot PCIe x4)

## O que foi acrescentado

### `src/umc_blocks.py` — registo de blocos com heat

Só stdlib, sem threads, sem ficheiros, sem GPU. Cada bloco tem `id`,
`size_mb`, `tier` atual (`gpu0`/`gpu1`/`ram`/`frozen`), `heat`,
`acessos`, `ultimo_acesso`, `checksum` e `pinned`.

- `register(id, size_mb, tier, checksum=None, pinned=False)` recusa
  id duplicado e `size_mb <= 0`
- `touch(id, peso=1.0)` soma acessos e heat, atualiza `ultimo_acesso`
- `decay(fator=0.5)` multiplica o heat de todos por `fator`
- `get(id)`, `remove(id)` (recusa bloco `pinned`)
- `snapshot()` devolve lista de dicts por heat descendente,
  desempate por id

### `src/umc_strata.py` — placement Strata, só plano

`plan_placement(blocos, capacidades_mb)` recebe o `snapshot()` e as
capacidades por tier e devolve `{"plano": {id: tier_destino},
"overflow": [ids], "totais": {...}}` **sem executar migração nenhuma**.

Regras: bloco `pinned` fica onde está e consome a capacidade desse
tier primeiro; os restantes, por heat descendente (desempate: maior
`size_mb` primeiro, depois id), vão para o tier mais quente com
espaço livre suficiente, na ordem `gpu0 > gpu1 > ram > frozen`.
Bloco que não cabe em nenhum tier vai para `frozen` e fica marcado
em `overflow`.

É o conceito Strata: as partes mais necessárias residentes nas VRAMs,
o resto menos necessário em RAM e no tier gelado. Migração só nas
fronteiras de fase, nunca por passo de denoising nem por token.

### `POST /transport-test` no serviço (127.0.0.1:8745)

O serviço passou a importar `src/umc_transport.py` e a correr com
`ThreadingHTTPServer`, para o `/health` não ficar bloqueado atrás de
uma migração.

Entrada JSON só com `size_mib` (inteiro, máximo 64, acima é recusado)
e `destino` (`gpu0` ou `gpu1`). Nenhum caminho de ficheiro é aceite
na entrada. O serviço gera o padrão sintético, transporta
RAM → destino → RAM, verifica SHA-256 nas duas pernas, liberta tudo
e responde `{ok, size_mib, destino, mib_s_ida, mib_s_volta,
checksum_ok, alloc_apos}`.

Um transporte de cada vez: o lock é `acquire(blocking=False)` e um
segundo pedido em simultâneo recebe **409** de imediato, sem esperar.
Pedidos inválidos recebem 400 sem derrubar o serviço. `/health`,
`/pools`, `/status` e `POST /shutdown` não foram alterados.

Integridade em cada movimento, como nas fases anteriores: checksum
por bloco, escrever destino, verificar, só depois libertar a fonte;
se falhar, manter o original, registar e reportar.

## Testes

```text
python teste_blocos.py
python teste_strata.py
python teste_aceitacao_fase8.py
```

A aceitação arranca o serviço, confirma pools e capacidades, corre
transporte nas duas placas, recusa `size_mib=999`, prova o 409 com
dois POST simultâneos e fecha com `POST /shutdown`.

## Números provados (23 dez 2026, no PC)

Aceitação da Fase 8: **28 verificações, 28 PASS, 0 FAIL**, exit 0.

- Capacidades: gpu0 16384 MB, gpu1 12288 MB, RAM 32768 MB,
  total 61440 MB; `free_mb` sem negativos (6412 / 6267 / 14378
  nessa corrida, com outro processo a usar VRAM)
- Placement Strata, modelo sintético de 40960 MB: gpu0 16384/16384
  (3 blocos, incluindo o pinned), gpu1 12288/12288 (2 blocos),
  RAM 12288/32768 (2 blocos), frozen 0, overflow vazio
- Transporte 16 MiB para gpu0 e para gpu1: `checksum_ok=true` nos
  dois, VRAM de volta ao baseline (0 MB alocados pelo serviço)
- `size_mib=999` recusado com 400 e `/health` a responder a seguir
- Dois POST simultâneos de 64 MiB (barreira a sincronizar o arranque):
  um 200 em 0,241 s com `checksum_ok=true`, o outro **409 em
  0,003 s** com `{"ok": false, "erro": "transporte em curso"}`
- Paragem limpa: exit code 0 e porta 8745 fechada

Notas de medição: a taxa de ida baixa nos 16 MiB inclui o primeiro
contexto CUDA de cada placa dentro do processo do serviço; já quente,
a volta fez 6448 MiB/s na gpu0 e 1523 MiB/s na gpu1, e o bloco de
64 MiB fez 5455 MiB/s de ida e 6709 MiB/s de volta na gpu0 — valores
da ordem de grandeza da Fase 7. E `alloc_apos=0` é o contexto CUDA do
próprio serviço, não a placa vazia — outro processo pode estar a usar
aquela VRAM,
como o `/pools` mostra.

## Limites honestos

- Na Fase 8 o placement era **só plano**; a execução de migrações a
  partir do plano chegou na Fase 9 (`src/umc_executor.py`). Ainda
  não há bridge ComfyUI/PyTorch a pedir memória ao serviço
- Sem journaling do registo nem recuperação após queda do serviço a
  meio de uma migração; o lock serializa transportes dentro deste
  serviço, mas não há locking entre aplicações
- O tier `frozen` ainda não tem ficheiro mapeado próprio no NVMe
- Não é uma GPU transparente de 60 GB para qualquer programa, não é
  para jogos e não é velocidade NVLink: a perna da 3060 continua
  limitada pelo slot PCIe x4 (~1,3–1,5 GiB/s medidos na Fase 7)
- Nada instalado, scripts instalar/desinstalar nunca executados,
  test-signing desligado; serviço instalado e driver kernel só em
  fase posterior, com aprovação explícita
