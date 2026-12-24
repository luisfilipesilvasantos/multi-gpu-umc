"""UMC Fase 11 passo 1 - tags fase/expert no registo de blocos.

Cenarios:
  A. Registar com e sem tags; snapshot inclui as tags.
  B. blocos_da_fase() e blocos_do_expert() filtram correctamente.
  C. Tags invalidas (nao-texto, nao-None) sao recusadas.
  D. Registo anterior (sem tags) permanece intacto.

Corre UMA vez. Sem commit.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import umc_blocks

_falhas = []
_total = 0


def verifica(nome, condicao, detalhe):
    global _total
    _total += 1
    if condicao:
        print("  [PASS] %-60s %s" % (nome, detalhe))
    else:
        _falhas.append(nome)
        print("  [FAIL] %-60s %s" % (nome, detalhe))


print("=" * 70)
print("FASE 11 PASSO 1 - TAGS FASE/EXPERT NO REGISTRO DE BLOCOS")
print("=" * 70)

# Limpar registo anterior
for id in list(umc_blocks._blocks.keys()):
    umc_blocks.remove(id)

# ---------------------------------------------------------------------------
print("\n[A] Registar com e sem tags; snapshot inclui as tags")

bloco_sem_tags = umc_blocks.register("sem-tags", size_mb=100, tier="gpu0")
verifica("register sem tags: fase e None",
         bloco_sem_tags["fase"] is None,
         "fase=%r" % bloco_sem_tags["fase"])
verifica("register sem tags: expert e None",
         bloco_sem_tags["expert"] is None,
         "expert=%r" % bloco_sem_tags["expert"])

bloco_com_tags = umc_blocks.register(
    "com-tags", size_mb=200, tier="gpu1",
    fase="inference", expert="comfyui")
verifica("register com tags: fase correcta",
         bloco_com_tags["fase"] == "inference",
         "fase=%r" % bloco_com_tags["fase"])
verifica("register com tags: expert correcto",
         bloco_com_tags["expert"] == "comfyui",
         "expert=%r" % bloco_com_tags["expert"])

snap = umc_blocks.snapshot()
ids_snap = {b["id"] for b in snap}
verifica("snapshot contem sem-tags", "sem-tags" in ids_snap, "ids=%s" % sorted(ids_snap))
verifica("snapshot contem com-tags", "com-tags" in ids_snap, "ids=%s" % sorted(ids_snap))

bloco_snap = next((b for b in snap if b["id"] == "com-tags"), None)
verifica("snapshot de com-tags inclui fase",
         bloco_snap is not None and bloco_snap.get("fase") == "inference",
         "fase=%r" % (bloco_snap or {}).get("fase"))
verifica("snapshot de com-tags inclui expert",
         bloco_snap is not None and bloco_snap.get("expert") == "comfyui",
         "expert=%r" % (bloco_snap or {}).get("expert"))

# ---------------------------------------------------------------------------
print("\n[B] blocos_da_fase() e blocos_do_expert() filtram correctamente")

umc_blocks.register("outro-infer", size_mb=150, tier="gpu0",
                    fase="inference", expert="diffusers")
umc_blocks.register("outro-treino", size_mb=300, tier="gpu1",
                    fase="treino", expert="comfyui")

ids_infer = umc_blocks.blocos_da_fase("inference")
verifica("blocos_da_fase('inference') devuelve os dois blocos correctos",
         sorted(ids_infer) == ["com-tags", "outro-infer"],
         "ids=%s" % ids_infer)

ids_treino = umc_blocks.blocos_da_fase("treino")
verifica("blocos_da_fase('treino') devuelve apenas outro-treino",
         ids_treino == ["outro-treino"],
         "ids=%s" % ids_treino)

ids_comfyui = umc_blocks.blocos_do_expert("comfyui")
verifica("blocos_do_expert('comfyui') devuelve com-tags e outro-treino",
         sorted(ids_comfyui) == ["com-tags", "outro-treino"],
         "ids=%s" % ids_comfyui)

ids_diffusers = umc_blocks.blocos_do_expert("diffusers")
verifica("blocos_do_expert('diffusers') devuelve apenas outro-infer",
         ids_diffusers == ["outro-infer"],
         "ids=%s" % ids_diffusers)

ids_vazio = umc_blocks.blocos_da_fase("nao-existe")
verifica("blocos_da_fase() com fase inexistente devolve lista vazia",
         ids_vazio == [],
         "ids=%s" % ids_vazio)

try:
    umc_blocks.blocos_da_fase(None)
    levantou = False
except ValueError:
    levantou = True
verifica("blocos_da_fase(None) levanta ValueError", levantou,
         "levantou=%s" % levantou)

try:
    umc_blocks.blocos_do_expert(None)
    levantou = False
except ValueError:
    levantou = True
verifica("blocos_do_expert(None) levanta ValueError", levantou,
         "levantou=%s" % levantou)

# ---------------------------------------------------------------------------
print("\n[C] Tags invalidas (nao-texto, nao-None) sao recusadas")

for campo, valor in (("fase", 42), ("expert", ["texto"]), ("fase", True)):
    try:
        umc_blocks.register("invalido-%s-%r" % (campo, valor),
                            size_mb=10, tier="gpu0",
                            **{campo: valor})
        levantou = False
    except ValueError:
        levantou = True
    except TypeError:
        levantou = True
    verifica("register com %s=%r recusa" % (campo, valor), levantou,
             "levantou=%s" % levantou)

# ---------------------------------------------------------------------------
print("\n[D] Registo anterior (sem tags) permanece intacto")

bloco_sem_tags_depois = umc_blocks.get("sem-tags")
verifica("sem-tags ainda existe", "sem-tags" in umc_blocks._blocks,
         "presente=%s" % ("sem-tags" in umc_blocks._blocks))
verifica("sem-tags.fase continua None",
         bloco_sem_tags_depois["fase"] is None,
         "fase=%r" % bloco_sem_tags_depois["fase"])
verifica("sem-tags.expert continua None",
         bloco_sem_tags_depois["expert"] is None,
         "expert=%r" % bloco_sem_tags_depois["expert"])
verifica("sem-tags.size_mb intacto",
         bloco_sem_tags_depois["size_mb"] == 100,
         "size_mb=%d" % bloco_sem_tags_depois["size_mb"])

print("\n" + "=" * 70)
print("  verificacoes: %d  PASS: %d  FAIL: %d"
      % (_total, _total - len(_falhas), len(_falhas)))
if _falhas:
    print("  falhas: %s" % _falhas)
print("=" * 70)
print("TAGS PASS" if not _falhas else "TAGS FAIL")
sys.exit(0 if not _falhas else 1)