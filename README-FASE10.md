# README-FASE10 — Aceitação da Fase 10

**Data:** 2026-12-24
**Estado:** 12 suites, todas PASS, exit 0
**Commits:** `0195af7`, `68f6454` (pushed a `origin/main`)
**Nada instalado.** Sem serviço Windows, sem kernel driver, sem test-signing, sem mudanças de registo.

---

## O que a Fase 10 adicionou

A Fase 10 torna o pool UMC robusto antes de qualquer apresentação WDDM.
Quatro passos, todos aceites:

### Passo 1 — Perfis declarativos com margem de packing
`src/umc_perfis.py` — validação de quotas por tier, margens de packing
configuráveis, `capacidades_do_perfil()` para uso no `plan()`.

### Passo 2 — Endpoints de perfil no serviço
`/validar-perfil`, `/apply-profile`, `/assert-profile` no serviço HTTP
da Fase 9.

### Passo 3 — Cliente aplica perfil do serviço
`src/umc_client.py` — cliente busca e aplica perfil remoto, quotas no
plano local.

### Passo 4 — Journal atómico de migração
`src/umc_journal.py` — journal com recuperação sem mover, escrita atómica,
42 verificações.

### Passo 5 — Tier frozen executável
`src/umc_transport.py` — `migrate_to_frozen()` e `descongelar_frozen()`
com checksum SHA-256 verificado em disco.
`src/umc_executor.py` — `_pre_validar()` recusa frozen sem `UMC_FROZEN_DIR`.
`src/umc_perfis.py` — quota frozen validada contra capacidade real do disco.

---

## Resultado da aceitação

| Suite | Verificações | Resultado |
|---|---|---|
| teste_blocos | — | PASS |
| teste_strata | — | PASS |
| teste_executor | 0 falhas | PASS |
| teste_client | 0 falhas | PASS |
| teste_fases | 0 falhas | PASS |
| teste_coordenador | 22/22 | PASS |
| teste_aceitacao_fase8 | 28/28 | PASS |
| teste_perfis | 32/32 | PASS |
| teste_perfis_servico | 30/30 | PASS |
| teste_aplicar_perfil | 36/36 | PASS |
| teste_journal | 42/42 | PASS |
| teste_frozen | 23/23 | PASS |

**Total: 213 verificações, 0 falhas.**

Porta 8745 fechada no final. CUDA alloc: cuda:0 = 0 MB, cuda:1 = 0 MB.

---

## Formato do ficheiro frozen

```
[8 bytes: comprimento do blob_id em UTF-8, little-endian]
[blob_id em UTF-8]
[64 bytes: SHA-256 dos dados em hex ASCII]
[dados uint8]
```

`migrate_to_frozen()` escreve atómicamente (temp + `os.replace`), verifica
por leitura, e remove o ficheiro se o checksum não bater.
`descongelar_frozen()` valida o id e o checksum interno antes de devolver
o tensor em CPU. O ficheiro não é removido aqui — quem chama decide.

---

## Configuração do tier frozen

Definir `UMC_FROZEN_DIR` para activar o tier frozen:

```bash
export UMC_FROZEN_DIR=/caminho/para/frozen
```

Sem a variável, `frozen_configurado()` devolve `None` e o executor recusa
planos com destino `frozen` com `ValueError` limpo, sem mover nada.

---

## Próximo passo

Apresentação WDDM — só com aprovação explícita do Luis. Nada instalado
antes disso.