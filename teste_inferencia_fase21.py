"""UMC Fase 21 - inferencia camadas distribuidas.
8 camadas Linear 4096x4096 float32 (64MiB cada) registadas manager,
distribuidas gpu0/gpu1/ram, forward sequencial activacao segue camada,
resultado comparado referencia CPU. Depois pressao e forward outra vez.
"""
import os, sys, time
import torch
import torch.nn.functional as F
RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(RAIZ, "src"))
import umc_blocks, umc_client

torch.manual_seed(42)
N, D = 8, 4096
IDS = ["L%d" % i for i in range(N)]
falhas = []
def verifica(nome, cond, detalhe=""):
    print((" [PASS] " if cond else " [FAIL] ") + nome + " " + str(detalhe))
    if not cond:
        falhas.append(nome)
def mem(i):
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(i) // (1024 * 1024)

pesos = [(torch.randn(D, D) * 0.01) for _ in range(N)]
x = torch.randn(32, D)
ref = x
for w in pesos:
    ref = F.relu(F.linear(ref, w))
print("referencia CPU soma=%.4f" % ref.sum().item())

for id in IDS:
    try:
        umc_blocks.remove(id)
    except KeyError:
        pass
antes0, antes1 = mem(0), mem(1)
client = umc_client.UmcClient({"gpu0": 128, "gpu1": 128, "ram": 1024, "frozen": 0})
for i, id in enumerate(IDS):
    client.register(id, pesos[i], tier="ram", heat=80.0 - i * 10)

def forward(nome, caps):
    client.capacidades = dict(caps)
    rel = client.execute()
    tiers = {b["id"]: b["tier"] for b in client.snapshot() if b["id"] in IDS}
    inicio = time.perf_counter()
    y = x
    for id in IDS:
        w = client.tensores[id]
        y = F.relu(F.linear(y.to(w.device), w))
    y = y.cpu()
    dt = time.perf_counter() - inicio
    delta = (y - ref).abs().max().item()
    print(nome, "tiers=", tiers)
    print(nome, "tempo=%.3fs soma=%.4f delta_max=%.6f" % (dt, y.sum().item(), delta))
    verifica(nome + " sem falhas", rel["falhou"] == [] and rel["nao_tentados"] == [])
    verifica(nome + " resultado igual CPU", delta < 1e-3, delta)

forward("A", {"gpu0": 128, "gpu1": 128, "ram": 1024, "frozen": 0})
print("pico cuda:0=%dMB cuda:1=%dMB" % (mem(0), mem(1)))
forward("B pressao", {"gpu0": 64, "gpu1": 64, "ram": 1024, "frozen": 0})
client.close()
verifica("cuda baseline", mem(0) == antes0 and mem(1) == antes1,
         "%d/%d -> %d/%d" % (antes0, antes1, mem(0), mem(1)))
print("INFERENCIA PASS" if not falhas else "INFERENCIA FAIL %s" % falhas)
sys.exit(0 if not falhas else 1)
