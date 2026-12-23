"""UMC Fase 9 - teste de duas fases com o UmcClient.

Quatro blocos uint8 de 64 MiB com padrao do id inteiro: encoder,
difusao-a, difusao-b e vae. Capacidades pequenas de proposito:
gpu0=128, gpu1=64, ram=1024, frozen=1024.

Fase 1: encoder e vae quentes (peso 10), difusao-a morna, difusao-b
fria. Esperado: encoder+vae em gpu0, difusao-a em gpu1, difusao-b
em ram.

Fase 2: as duas difusoes ganham peso 20 (30 cada) e depois decay(0.5)
baixa tudo para metade, portanto encoder 5, vae 5, difusao-a 15,
difusao-b 15. As duas difusoes cabem em gpu0 (128 MB com 64+64),
encoder vai para gpu1 e vae para ram. A ordem dos movimentos e
prova da regra destino mais frio primeiro: vae->ram antes de
qualquer ->gpu0, para libertar VRAM antes de a encher.
"""

import hashlib
import os
import sys
import time

import torch

RAIZ = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(RAIZ, "src")
sys.path.insert(0, SRC)

import umc_blocks
import umc_client

SIZE_MIB = 64
SIZE_BYTES = SIZE_MIB * 1024 * 1024
CAPACIDADES = {"gpu0": 128, "gpu1": 64, "ram": 1024, "frozen": 1024}

IDS = ["encoder", "difusao-a", "difusao-b", "vae"]

_falhas = []


def verifica(nome, condicao, detalhe):
    if condicao:
        print("  [PASS] %-54s %s" % (nome, detalhe))
    else:
        _falhas.append(nome)
        print("  [FAIL] %-54s %s" % (nome, detalhe))


def padrao(id):
    """Padrao deterministico do id inteiro, sem hash() do Python
    (que muda entre corridas)."""
    offset = sum(id.encode())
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
print("FASE 9 - TESTE DE DUAS FASES COM UMC CLIENT")
print("=" * 70)

print("\n[0] memoria das placas ANTES")
antes0 = mem(0)
antes1 = mem(1)
print("  cuda:0 (gpu0) = %d MB" % antes0)
print("  cuda:1 (gpu1) = %d MB" % antes1)


# ---------------------------------------------------------------------------
print("\n[1] registar os 4 blocos de %d MB" % SIZE_MIB)

for id in IDS:
    try:
        umc_blocks.remove(id)
    except KeyError:
        pass

client = umc_client.UmcClient(CAPACIDADES)
for id in IDS:
    client.register(id, padrao(id).to("cpu"))
    print("  %s: %d MB, device=%s" % (id, umc_blocks.get(id)["size_mb"],
                                      dev(client.tensores[id])))

verifica("size_mb de cada bloco e %d" % SIZE_MIB,
         all(umc_blocks.get(id)["size_mb"] == SIZE_MIB for id in IDS),
         "real=%s" % [umc_blocks.get(id)["size_mb"] for id in IDS])

shas_antes = {id: sha(client.tensores[id]) for id in IDS}
distintos = len(set(shas_antes.values()))
verifica("os 4 SHA-256 iniciais sao todos distintos", distintos == 4,
         "distintos=%d de %d" % (distintos, len(shas_antes)))


def checar_fase(nome_fase, esperado_tier, esperado_dev):
    """Assertions comuns a qualquer fase."""
    snap = client.snapshot()
    tiers = {b["id"]: b["tier"] for b in snap}
    print("    tiers: %s" % tiers)
    print("    devices: %s" % {id: dev(client.tensores[id]) for id in IDS})

    for id in IDS:
        verifica("%s tier=%s" % (nome_fase, id),
                 tiers.get(id) == esperado_tier[id],
                 "esperado=%r real=%r" % (esperado_tier[id], tiers.get(id)))
        real = dev(client.tensores[id])
        verifica("%s %s em device coerente" % (nome_fase, id),
                 real == esperado_dev[id],
                 "esperado=%r real=%r" % (esperado_dev[id], real))

    for id in IDS:
        verifica("%s %s sha igual ao original" % (nome_fase, id),
                 shas_antes[id] == sha(client.tensores[id]),
                 "antes=%s... depois=%s..."
                 % (shas_antes[id][:16], sha(client.tensores[id])[:16]))

    # nenhum tier acima da capacidade
    usados = {}
    for id in IDS:
        tier = tiers[id]
        usados[tier] = usados.get(tier, 0) + SIZE_MIB
    acima = []
    for tier, mib in usados.items():
        cap = CAPACIDADES.get(tier)
        if cap is not None and mib > cap:
            acima.append("%s: %d MB > %d MB" % (tier, mib, cap))
    verifica("%s nenhum tier acima da capacidade" % nome_fase,
             acima == [], acima if acima else
             " ".join("%s=%d MB / cap %d MB"
                      % (t, usados.get(t, 0), CAPACIDADES.get(t, -1))
                      for t in ("gpu0", "gpu1", "ram", "frozen")))


# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("FASE 1: encoder e vae quentes (peso 10)")
print("-" * 70)

client.touch("encoder", peso=10.0)
client.touch("vae", peso=10.0)
print("  heats: %s" % {b["id"]: b["heat"] for b in client.snapshot()})

t0 = time.perf_counter()
rel1 = client.execute()
t1 = time.perf_counter()
dur1 = t1 - t0

print("    movidos (com mib_s):")
for m in rel1["movidos"]:
    print("      %s: %s -> %s   %s MiB/s" % (m["id"], m["de"], m["para"],
                                              m["mib_s"]))
print("    falhou:      %s" % rel1["falhou"])
print("    tempo total da troca: %.3f s" % dur1)
print("    memory_allocated: cuda:0 = %d MB, cuda:1 = %d MB"
      % (mem(0), mem(1)))

verifica("fase 1 sem falhas", rel1["falhou"] == [],
         "falhou=%s" % rel1["falhou"])
checar_fase("fase1",
            {"encoder": "gpu0", "vae": "gpu0",
             "difusao-a": "gpu1", "difusao-b": "ram"},
            {"encoder": "cuda:0", "vae": "cuda:0",
             "difusao-a": "cuda:1", "difusao-b": "cpu"})


# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("FASE 2: difusoes a peso 20, depois decay(0.5)")
print("-" * 70)

client.touch("difusao-a", peso=20.0)
client.touch("difusao-b", peso=20.0)
client.decay(0.5)
print("  heats depois do decay: %s"
      % {b["id"]: b["heat"] for b in client.snapshot()})

t0 = time.perf_counter()
rel2 = client.execute()
t1 = time.perf_counter()
dur2 = t1 - t0

print("    movidos (com mib_s):")
for m in rel2["movidos"]:
    print("      %s: %s -> %s   %s MiB/s" % (m["id"], m["de"], m["para"],
                                              m["mib_s"]))
print("    falhou:      %s" % rel2["falhou"])
print("    tempo total da troca: %.3f s" % dur2)
print("    memory_allocated: cuda:0 = %d MB, cuda:1 = %d MB"
      % (mem(0), mem(1)))

verifica("fase 2 sem falhas", rel2["falhou"] == [],
         "falhou=%s" % rel2["falhou"])
checar_fase("fase2",
            {"difusao-a": "gpu0", "difusao-b": "gpu0",
             "encoder": "gpu1", "vae": "ram"},
            {"difusao-a": "cuda:0", "difusao-b": "cuda:0",
             "encoder": "cuda:1", "vae": "cpu"})

# ordem dos movimentos: vae->ram antes de qualquer ->gpu0
ids_movidos = [m["id"] for m in rel2["movidos"]]
pares = [(m["id"], m["de"], m["para"]) for m in rel2["movidos"]]
print("    ordem dos movimentos: %s" % pares)

indice_vae = None
indice_gpu0 = None
for i, m in enumerate(rel2["movidos"]):
    if m["id"] == "vae":
        indice_vae = i
    if m["para"] == "gpu0" and indice_gpu0 is None:
        indice_gpu0 = i

verifica("fase 2 o vae foi movido", "vae" in ids_movidos,
         "movidos=%s" % ids_movidos)
verifica("fase 2 vae->ram antes de qualquer ->gpu0",
         indice_vae is not None and indice_gpu0 is not None
         and indice_vae < indice_gpu0,
         "vae em %s, primeiro ->gpu0 em %s" % (indice_vae, indice_gpu0))


# ---------------------------------------------------------------------------
print("\n" + "-" * 70)
print("[FIM] close() e memoria das placas")
print("-" * 70)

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
print("FASES PASS" if not _falhas else "FASES FAIL")
sys.exit(0 if not _falhas else 1)