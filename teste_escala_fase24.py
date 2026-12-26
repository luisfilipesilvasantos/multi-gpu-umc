"""UMC Fase 24 - escala 8GiB modelo real Qwen4.
32 blocos 256MiB, caps gpu0 4GiB gpu1 3GiB ram resto, pressao metade,
hash streaming reconstrucao. Aborta se VRAM livre insuficiente.
"""
import hashlib, os, sys, time
import torch
RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(RAIZ, "src"))
import umc_blocks, umc_client

MODELO = r"E:\modelos-llama\Qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
BLOCO = 256 * 1024 * 1024
N = 32
IDS = ["s%d" % i for i in range(N)]
falhas = []
def verifica(nome, cond, detalhe=""):
    print((" [PASS] " if cond else " [FAIL] ") + nome + " " + str(detalhe), flush=True)
    if not cond:
        falhas.append(nome)
def mem(i):
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(i) // (1024 * 1024)
def livre(i):
    free, total = torch.cuda.mem_get_info(i)
    return free // (1024 * 1024)

print("livre cuda:0=%dMB cuda:1=%dMB" % (livre(0), livre(1)), flush=True)
if livre(0) < 5120 or livre(1) < 4096:
    print("ABORTA: VRAM ocupada, fecha modelo coder primeiro")
    sys.exit(2)

dados, h = [], hashlib.sha256()
with open(MODELO, "rb") as f:
    for i in range(N):
        raw = f.read(BLOCO)
        assert len(raw) == BLOCO
        h.update(raw)
        dados.append(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
hash_original = h.hexdigest()
print("hash 8GiB:", hash_original, flush=True)
for id in IDS:
    try:
        umc_blocks.remove(id)
    except KeyError:
        pass
antes0, antes1 = mem(0), mem(1)
client = umc_client.UmcClient({"gpu0": 4096, "gpu1": 3072, "ram": 16384, "frozen": 0})
for i, id in enumerate(IDS):
    client.register(id, dados[i], tier="ram", heat=100.0 - i * 3)
del dados

def fase(nome, caps):
    client.capacidades = dict(caps)
    inicio = time.perf_counter()
    rel = client.execute()
    dt = time.perf_counter() - inicio
    tiers = {}
    for b in client.snapshot():
        if b["id"] in IDS:
            tiers[b["tier"]] = tiers.get(b["tier"], 0) + 1
    h2 = hashlib.sha256()
    for id in IDS:
        h2.update(client.tensores[id].cpu().numpy().tobytes())
    print(nome, "tiers=", tiers, "movidos=", len(rel["movidos"]),
          "tempo=%.1fs" % dt, flush=True)
    verifica(nome + " sem falhas", rel["falhou"] == [] and rel["nao_tentados"] == [])
    verifica(nome + " reconstrucao 8GiB", h2.hexdigest() == hash_original)

fase("A", {"gpu0": 4096, "gpu1": 3072, "ram": 16384, "frozen": 0})
print("pico cuda:0=%dMB cuda:1=%dMB" % (mem(0), mem(1)), flush=True)
fase("B pressao", {"gpu0": 2048, "gpu1": 1536, "ram": 16384, "frozen": 0})
client.close()
verifica("cuda baseline", mem(0) == antes0 and mem(1) == antes1,
         "%d/%d -> %d/%d" % (antes0, antes1, mem(0), mem(1)))
print("ESCALA PASS" if not falhas else "ESCALA FAIL %s" % falhas)
sys.exit(0 if not falhas else 1)
