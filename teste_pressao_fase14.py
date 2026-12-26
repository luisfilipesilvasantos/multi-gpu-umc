"""UMC Fase 14 - manager sob pressao de orcamento GPU.

Orcamento pequeno de proposito: nao enche VRAM fisica.
Fase A: gpu0=32 gpu1=32, 4 blocos 16MiB -> 2+2.
Fase B: gpu0 encolhe para 16 (outra app ocupou), gpu1=96:
        bloco frio sai gpu0 -> gpu1.
Fase C: gpu1 encolhe para 16: blocos frios saem gpu1 -> ram.
Checksum SHA-256 igual em todas fases, devices reais = tiers,
memoria CUDA volta baseline apos close.
"""
import hashlib, os, sys
import torch
RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(RAIZ, "src"))
import umc_blocks
import umc_client

SIZE = 16 * 1024 * 1024
IDS = ["p-a", "p-b", "p-c", "p-d"]
HEATS = {"p-a": 40.0, "p-b": 30.0, "p-c": 20.0, "p-d": 10.0}
falhas = []

def verifica(nome, cond, detalhe=""):
    print((" [PASS] " if cond else " [FAIL] ") + nome + " " + str(detalhe))
    if not cond:
        falhas.append(nome)

def padrao(i):
    base = torch.full((4096,), float(17 + i * 31), dtype=torch.uint8)
    return base.repeat(SIZE // 4096)

def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

def dev(t):
    return "cuda:%d" % t.device.index if t.device.type == "cuda" else t.device.type

def tiers(client):
    return {b["id"]: b["tier"] for b in client.snapshot() if b["id"] in IDS}

def mem(i):
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(i) // (1024 * 1024)

for id in IDS:
    try:
        umc_blocks.remove(id)
    except KeyError:
        pass

antes0, antes1 = mem(0), mem(1)
print("baseline cuda:0=%dMB cuda:1=%dMB" % (antes0, antes1))
client = umc_client.UmcClient({"gpu0": 32, "gpu1": 32, "ram": 1024, "frozen": 0})
for i, id in enumerate(IDS):
    client.register(id, padrao(i), tier="ram", heat=HEATS[id])
shas = {id: sha(client.tensores[id]) for id in IDS}

def fase(nome, caps, esperado):
    client.capacidades = dict(caps)
    plano = client.plan()
    print(nome, "plano=", plano["plano"], "overflow=", plano["overflow"])
    rel = client.execute()
    print(nome, "movidos=", [(m["id"], m["de"], m["para"]) for m in rel["movidos"]],
          "falhou=", rel["falhou"])
    verifica(nome + " tiers", tiers(client) == esperado, tiers(client))
    esp_dev = {"gpu0": "cuda:0", "gpu1": "cuda:1", "ram": "cpu"}
    verifica(nome + " devices", all(dev(client.tensores[i]) == esp_dev[esperado[i]] for i in IDS),
             {i: dev(client.tensores[i]) for i in IDS})
    verifica(nome + " checksum", all(sha(client.tensores[i]) == shas[i] for i in IDS))
    verifica(nome + " sem falhas", rel["falhou"] == [] and rel["nao_tentados"] == [])

fase("A", {"gpu0": 32, "gpu1": 32, "ram": 1024, "frozen": 0},
     {"p-a": "gpu0", "p-b": "gpu0", "p-c": "gpu1", "p-d": "gpu1"})
print("pico cuda:0=%dMB cuda:1=%dMB" % (mem(0), mem(1)))
fase("B gpu0 cheia", {"gpu0": 16, "gpu1": 96, "ram": 1024, "frozen": 0},
     {"p-a": "gpu0", "p-b": "gpu1", "p-c": "gpu1", "p-d": "gpu1"})
fase("C gpu1 cheia", {"gpu0": 16, "gpu1": 16, "ram": 1024, "frozen": 0},
     {"p-a": "gpu0", "p-b": "gpu1", "p-c": "ram", "p-d": "ram"})

client.close()
fim0, fim1 = mem(0), mem(1)
print("depois cuda:0=%dMB cuda:1=%dMB" % (fim0, fim1))
verifica("cuda:0 baseline", fim0 == antes0, "%d->%d" % (antes0, fim0))
verifica("cuda:1 baseline", fim1 == antes1, "%d->%d" % (antes1, fim1))
print("PRESSAO PASS" if not falhas else "PRESSAO FAIL %s" % falhas)
sys.exit(0 if not falhas else 1)
