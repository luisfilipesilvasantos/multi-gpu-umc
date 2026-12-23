"""UMC Fase 9 - teste do executor do plano Strata.

Quatro tensores uint8 de 16 MiB em RAM com padrao conhecido, heats
diferentes e um pinned em ram. Capacidades pequenas de proposito:
gpu0=16, gpu1=16, ram=1024, frozen=1024.

Corre plan_placement e execute_plan, confirma onde cada tensor foi
parar, que os tiers no registo foram atualizados, que o SHA-256 de
cada tensor e igual ao original e que um plano com destino frozen e
recusado sem mover nada. No fim apaga os tensores, faz empty_cache e
imprime memory_allocated das duas placas antes e depois.
"""

import hashlib
import os
import sys

import torch

RAIZ = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(RAIZ, "src")
sys.path.insert(0, SRC)

import umc_blocks
import umc_executor
import umc_strata

SIZE_MIB = 16
SIZE_BYTES = SIZE_MIB * 1024 * 1024
CAPACIDADES = {"gpu0": 16, "gpu1": 16, "ram": 1024, "frozen": 1024}

_falhas = []


def verifica(nome, condicao, detalhe):
    if condicao:
        print("  [PASS] %-54s %s" % (nome, detalhe))
    else:
        _falhas.append(nome)
        print("  [FAIL] %-54s %s" % (nome, detalhe))


def padrao(id):
    """Padrao deterministico por id inteiro: offset = soma dos bytes
    do id (sem hash() do Python, que muda entre corridas), misturado
    com a posicao para dois ids com soma igual nao colidirem."""
    offset = sum(id.encode()) + ids.index(id)
    base = torch.full((4096,), float(offset % 256), dtype=torch.uint8)
    return base.repeat(SIZE_BYTES // 4096)


def sha(t):
    return hashlib.sha256(t.contiguous().view(
        torch.uint8).cpu().numpy().tobytes()).hexdigest()


print("=" * 70)
print("FASE 9 - EXECUTOR DO PLANO STRATA")
print("=" * 70)


def mem(idx):
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(idx) // (1024 * 1024)


print("\n[0] memoria das placas ANTES")
antes0 = mem(0)
antes1 = mem(1)
print("  cuda:0 (gpu0) = %d MB" % antes0)
print("  cuda:1 (gpu1) = %d MB" % antes1)

# ---------------------------------------------------------------------------
print("\n[1] registar blocos e tensores")
ids = ["t-a", "t-b", "t-c", "t-p"]
heats = {"t-a": 10.0, "t-b": 6.0, "t-c": 2.0, "t-p": 0.0}

for id in ids:
    try:
        umc_blocks.remove(id)
    except KeyError:
        pass

tensores = {}
for id in ids:
    t = padrao(id)
    t = t.to("cpu")
    tensores[id] = t
    pinned = id == "t-p"
    umc_blocks.register(id, size_mb=SIZE_MIB, tier="ram",
                        checksum=sha(t), pinned=pinned)
    umc_blocks.touch(id, peso=heats[id])
    print("  %s: %d MB, heat=%.1f, pinned=%s, sha=%s"
          % (id, umc_blocks.get(id)["size_mb"], heats[id], pinned, sha(t)[:16]))

shas_antes = {id: sha(tensores[id]) for id in ids}
distintos = len(set(shas_antes.values()))
verifica("os 4 SHA-256 iniciais sao todos distintos", distintos == 4,
         "distintos=%d de %d" % (distintos, len(shas_antes)))
for id in ids:
    print("  %s sha=%s..." % (id, shas_antes[id][:16]))

# ---------------------------------------------------------------------------
print("\n[2] plan_placement")
plano = umc_strata.plan_placement(umc_blocks.snapshot(), CAPACIDADES)
print("  plano:    %s" % plano["plano"])
print("  overflow: %s" % plano["overflow"])

verifica("plano tem 4 entradas", len(plano["plano"]) == 4,
         "n=%d" % len(plano["plano"]))
verifica("mais quente vai para gpu0", plano["plano"]["t-a"] == "gpu0",
         "t-a -> %r" % plano["plano"]["t-a"])
verifica("seguinte vai para gpu1", plano["plano"]["t-b"] == "gpu1",
         "t-b -> %r" % plano["plano"]["t-b"])
verifica("terceiro fica em ram", plano["plano"]["t-c"] == "ram",
         "t-c -> %r" % plano["plano"]["t-c"])
verifica("pinned nao muda de tier", plano["plano"]["t-p"] == "ram",
         "t-p (pinned) -> %r" % plano["plano"]["t-p"])
verifica("overflow vazio", plano["overflow"] == [],
         "overflow=%s" % plano["overflow"])

# ---------------------------------------------------------------------------
print("\n[3] pre-validacao: destino frozen recusado sem mover nada")
plano_frozen = dict(plano["plano"])
plano_frozen["t-c"] = "frozen"

blocos = {id: umc_blocks.get(id) for id in ids}
tiers_antes = {id: umc_blocks.get(id)["tier"] for id in ids}
tensores_antes = {id: tensores[id].device.type for id in ids}

try:
    umc_executor.execute_plan(blocos, plano_frozen, tensores)
    recusou = False
    msg = "nenhuma excecao"
except ValueError as exc:
    recusou = True
    msg = str(exc)
except Exception as exc:
    recusou = False
    msg = "tipo errado: %r" % type(exc).__name__

verifica("plano com frozen levanta ValueError", recusou, msg)
verifica("a recusa fala mesmo do frozen", "frozen" in msg.lower(),
         "msg=%s" % msg)

tiers_depois = {id: umc_blocks.get(id)["tier"] for id in ids}
devices_depois = {id: tensores[id].device.type for id in ids}
verifica("ningum mudou de tier", tiers_antes == tiers_depois,
         "antes=%s depois=%s" % (tiers_antes, tiers_depois))
verifica("ningum mudou de device", tensores_antes == devices_depois,
         "antes=%s depois=%s" % (tensores_antes, devices_depois))

# ---------------------------------------------------------------------------
print("\n[4] execute_plan no plano real")
rel = umc_executor.execute_plan(blocos, plano, tensores)
print("  movidos:     %s" % [(m["id"], m["de"], m["para"])
                             for m in rel["movidos"]])
print("  falhou:      %s" % rel["falhou"])
print("  nao_tentados: %s" % rel["nao_tentados"])

verifica("sem falhas", rel["falhou"] == [], "falhou=%s" % rel["falhou"])
verifica("sem nao_tentados", rel["nao_tentados"] == [],
         "nao_tentados=%s" % rel["nao_tentados"])
verifica("2 blocos movidos (t-c e t-p saltam, destino==atual)",
         len(rel["movidos"]) == 2, "movidos=%d" % len(rel["movidos"]))
verifica("os movidos sao t-a e t-b",
         sorted(m["id"] for m in rel["movidos"]) == ["t-a", "t-b"],
         "movidos=%s" % [m["id"] for m in rel["movidos"]])

# Regra de ordem do executor: destino mais frio primeiro, para
# libertar VRAM antes de a encher. t-b vai para gpu1 (mais frio que
# gpu0), portanto tem de ser movido antes de t-a.
destinos = [m["para"] for m in rel["movidos"]]
verifica("gpu1 (mais frio) esvaziado antes de gpu0",
         destinos == ["gpu1", "gpu0"],
         "ordem dos destinos=%s (esperado=['gpu1', 'gpu0'])" % destinos)

# ---------------------------------------------------------------------------
print("\n[5] onde cada tensor foi parar")
esperado = {"t-a": "cuda:0", "t-b": "cuda:1", "t-c": "cpu", "t-p": "cpu"}
for id in ids:
    dev = tensores[id].device.type
    if dev == "cuda":
        dev = "cuda:%d" % tensores[id].device.index
    verifica("%s em %s" % (id, esperado[id]), dev == esperado[id],
             "esperado=%r real=%r" % (esperado[id], dev))

# ---------------------------------------------------------------------------
print("\n[6] tiers no registo atualizados")
esperado_tier = {"t-a": "gpu0", "t-b": "gpu1", "t-c": "ram", "t-p": "ram"}
for id in ids:
    tier = umc_blocks.get(id)["tier"]
    verifica("%s tier=%s" % (id, esperado_tier[id]),
             tier == esperado_tier[id], "esperado=%r real=%r"
             % (esperado_tier[id], tier))

# ---------------------------------------------------------------------------
print("\n[7] SHA-256 igual ao original")
for id in ids:
    sha_antes = shas_antes[id]
    sha_depois = sha(tensores[id])
    verifica("%s checksum igual ao original" % id,
              sha_antes == sha_depois,
              "antes=%s... depois=%s..." % (sha_antes[:16], sha_depois[:16]))

# ---------------------------------------------------------------------------
print("\n[8] memoria das placas DEPOIS")
depois0 = mem(0)
depois1 = mem(1)
print("  cuda:0 (gpu0) ANTES=%d MB  DEPOIS=%d MB" % (antes0, depois0))
print("  cuda:1 (gpu1) ANTES=%d MB  DEPOIS=%d MB" % (antes1, depois1))

del tensores
torch.cuda.empty_cache()

fim0 = mem(0)
fim1 = mem(1)
print("  depois de apagar tensores e empty_cache:")
print("  cuda:0 = %d MB   cuda:1 = %d MB" % (fim0, fim1))

verifica("cuda:0 volta ao que estava antes do teste",
         fim0 == antes0, "antes=%d MB fim=%d MB" % (antes0, fim0))
verifica("cuda:1 volta ao que estava antes do teste",
         fim1 == antes1, "antes=%d MB fim=%d MB" % (antes1, fim1))

# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("verificacoes falhadas: %d" % len(_falhas))
if _falhas:
    print("falhas: %s" % _falhas)
print("=" * 70)
print("EXECUTOR PASS" if not _falhas else "EXECUTOR FAIL")
sys.exit(0 if not _falhas else 1)