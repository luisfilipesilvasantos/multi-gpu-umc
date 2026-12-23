"""UMC Fase 9 passo 2 - teste do cliente dentro do processo.

Quatro tensores uint8 de 16 MiB em RAM com padrao dependente do id
inteiro, heats diferentes e um pinned em ram. Capacidades pequenas
de proposito: gpu0=16, gpu1=16, ram=1024, frozen=1024.

Usa UmcClient em vez de chamar os modulos por fora: o executor usa
o set_tier global e o client e a fachada desse estado. No fim
close(), empty_cache e memory_allocated das duas placas.
"""

import hashlib
import os
import sys

import torch

RAIZ = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(RAIZ, "src")
sys.path.insert(0, SRC)

import umc_blocks
import umc_client

SIZE_MIB = 16
SIZE_BYTES = SIZE_MIB * 1024 * 1024
CAPACIDADES = {"gpu0": 16, "gpu1": 16, "ram": 1024, "frozen": 1024}

IDS = ["t-a", "t-b", "t-c", "t-p"]
HEATS = {"t-a": 10.0, "t-b": 6.0, "t-c": 2.0, "t-p": 0.0}

_falhas = []


def verifica(nome, condicao, detalhe):
    if condicao:
        print("  [PASS] %-54s %s" % (nome, detalhe))
    else:
        _falhas.append(nome)
        print("  [FAIL] %-54s %s" % (nome, detalhe))


def padrao(id):
    """Padrao deterministico por id inteiro, sem hash() do Python
    (que muda entre corridas). O indice extra evita colisao entre
    dois ids com soma de bytes igual."""
    offset = sum(id.encode()) + IDS.index(id)
    base = torch.full((4096,), float(offset % 256), dtype=torch.uint8)
    return base.repeat(SIZE_BYTES // 4096)


def sha(t):
    return hashlib.sha256(t.contiguous().view(
        torch.uint8).cpu().numpy().tobytes()).hexdigest()


def dev(t):
    if t.device.type == "cuda":
        return "cuda:%d" % t.device.index
    return t.device.type


def mem(idx):
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(idx) // (1024 * 1024)


print("=" * 70)
print("FASE 9 PASSO 2 - CLIENTE DENTRO DO PROCESSO")
print("=" * 70)

print("\n[0] memoria das placas ANTES")
antes0 = mem(0)
antes1 = mem(1)
print("  cuda:0 (gpu0) = %d MB" % antes0)
print("  cuda:1 (gpu1) = %d MB" % antes1)


# ---------------------------------------------------------------------------
print("\n[1] cliente e registro dos 4 tensores")

for id in IDS:
    try:
        umc_blocks.remove(id)
    except KeyError:
        pass

client = umc_client.UmcClient(CAPACIDADES)
print("  capacidades do cliente: %s" % client.capacidades)

for id in IDS:
    client.register(id, padrao(id).to("cpu"),
                    pinned=(id == "t-p"))
    client.touch(id, peso=HEATS[id])
    bloco = umc_blocks.get(id)
    print("  %s: %d MB, heat=%.1f, tier=%s, pinned=%s"
          % (id, bloco["size_mb"], bloco["heat"], bloco["tier"],
             bloco["pinned"]))

verifica("size_mb de cada tensor e 16",
         all(umc_blocks.get(id)["size_mb"] == SIZE_MIB for id in IDS),
         "esperado=%d real=%s" % (SIZE_MIB, [umc_blocks.get(id)["size_mb"]
                                            for id in IDS]))
verifica("self.tensores tem as 4 chaves",
         len(client.tensores) == 4, "n=%d" % len(client.tensores))


# ---------------------------------------------------------------------------
print("\n[2] SHA-256 iniciais todos distintos")

shas_antes = {id: sha(client.tensores[id]) for id in IDS}
distintos = len(set(shas_antes.values()))
verifica("os 4 SHA-256 iniciais sao todos distintos", distintos == 4,
         "distintos=%d de %d" % (distintos, len(shas_antes)))
for id in IDS:
    print("  %s sha=%s..." % (id, shas_antes[id][:16]))


# ---------------------------------------------------------------------------
print("\n[3] plan() do cliente")

plano = client.plan()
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
print("\n[4] execute() do cliente")

antes_devices = {id: dev(client.tensores[id]) for id in IDS}
print("  devices antes: %s" % antes_devices)

rel = client.execute()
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
verifica("regra frio-primeiro: destinos na ordem dos movidos == ['gpu1','gpu0']",
         [m["para"] for m in rel["movidos"]] == ["gpu1", "gpu0"],
         "destinos=%s" % [m["para"] for m in rel["movidos"]])


# ---------------------------------------------------------------------------
print("\n[5] onde cada tensor foi parar")

esperado_dev = {"t-a": "cuda:0", "t-b": "cuda:1",
                "t-c": "cpu", "t-p": "cpu"}
for id in IDS:
    real = dev(client.tensores[id])
    verifica("%s em %s" % (id, esperado_dev[id]), real == esperado_dev[id],
             "esperado=%r real=%r" % (esperado_dev[id], real))


# ---------------------------------------------------------------------------
print("\n[6] tiers do snapshot iguais aos devices reais")

esperado_tier = {"t-a": "gpu0", "t-b": "gpu1", "t-c": "ram", "t-p": "ram"}
snap = client.snapshot()
tiers_snap = {b["id"]: b["tier"] for b in snap}
print("  tiers do snapshot: %s" % tiers_snap)

for id in IDS:
    tier = tiers_snap.get(id)
    verifica("%s tier=%s" % (id, esperado_tier[id]),
             tier == esperado_tier[id], "esperado=%r real=%r"
             % (esperado_tier[id], tier))

# coerencia entre o registo e onde o tensor realmente esta
esperado_dev_de_tier = {"gpu0": "cuda:0", "gpu1": "cuda:1",
                        "ram": "cpu", "frozen": "cpu"}
pior = None
for id in IDS:
    esperado = esperado_dev_de_tier[tiers_snap[id]]
    real = dev(client.tensores[id])
    if esperado != real:
        pior = "%s: tier=%r -> esperado %r, real %r" % (id, tiers_snap[id],
                                                         esperado, real)
verifica("tier no snapshot corresponde ao device real de cada tensor",
         pior is None, pior if pior else "todos coerentes")


# ---------------------------------------------------------------------------
print("\n[7] SHA-256 final igual ao inicial")

for id in IDS:
    antes = shas_antes[id]
    depois = sha(client.tensores[id])
    verifica("%s checksum igual ao original" % id, antes == depois,
             "antes=%s... depois=%s..." % (antes[:16], depois[:16]))


# ---------------------------------------------------------------------------
print("\n[8] close() e memoria das placas")

antes_close = {id: dev(client.tensores[id]) for id in IDS}
print("  devices antes de close(): %s" % antes_close)

client.close()
verifica("close() esvazia self.tensores", len(client.tensores) == 0,
         "n=%d" % len(client.tensores))

torch.cuda.empty_cache()
fim0 = mem(0)
fim1 = mem(1)
print("  cuda:0 (gpu0) ANTES=%d MB  DEPOIS=%d MB" % (antes0, fim0))
print("  cuda:1 (gpu1) ANTES=%d MB  DEPOIS=%d MB" % (antes1, fim1))

verifica("cuda:0 volta ao que estava antes do teste", fim0 == antes0,
         "antes=%d MB fim=%d MB" % (antes0, fim0))
verifica("cuda:1 volta ao que estava antes do teste", fim1 == antes1,
         "antes=%d MB fim=%d MB" % (antes1, fim1))


# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("verificacoes falhadas: %d" % len(_falhas))
if _falhas:
    print("falhas: %s" % _falhas)
print("=" * 70)
print("CLIENT PASS" if not _falhas else "CLIENT FAIL")
sys.exit(0 if not _falhas else 1)