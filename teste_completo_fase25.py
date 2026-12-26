"""UMC Fase 25 - modelo Qwen4 completo dois shards ~23GB.
Blocos 256MiB, caps gpu0 12GiB gpu1 8GiB ram 16GiB, pressao reduz,
hash streaming reconstrucao ordem shards. Aborta VRAM ocupada.
"""
import glob, hashlib, os, sys, time
import torch
RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(RAIZ, "src"))
import umc_blocks, umc_client

SHARDS = sorted(glob.glob(r"E:\modelos-llama\Qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-*.gguf"))
BLOCO = 256 * 1024 * 1024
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

print("shards:", SHARDS, flush=True)
print("livre cuda:0=%dMB cuda:1=%dMB" % (livre(0), livre(1)), flush=True)
if len(SHARDS) != 2 or livre(0) < 13312 or livre(1) < 9216:
    print("ABORTA: shards/VRAM")
    sys.exit(2)

dados, h, total = [], hashlib.sha256(), 0
for shard in SHARDS:
    with open(shard, "rb") as f:
        while True:
            raw = f.read(BLOCO)
            if not raw:
                break
            h.update(raw)
            total += len(raw)
            dados.append(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
IDS = ["c%d" % i for i in range(len(dados))]
hash_original = h.hexdigest()
print("total %.2fGB blocos=%d hash=%s" % (total / 1e9, len(IDS), hash_original), flush=True)
for id in IDS:
    try:
        umc_blocks.remove(id)
    except KeyError:
        pass
antes0, antes1 = mem(0), mem(1)
client = umc_client.UmcClient({"gpu0": 12288, "gpu1": 8192, "ram": 16384, "frozen": 0})
for i, id in enumerate(IDS):
    client.register(id, dados[i], tier="ram", heat=100.0 - i)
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
    verifica(nome + " reconstrucao completa", h2.hexdigest() == hash_original)

fase("A", {"gpu0": 12288, "gpu1": 8192, "ram": 16384, "frozen": 0})
print("pico cuda:0=%dMB cuda:1=%dMB" % (mem(0), mem(1)), flush=True)
fase("B pressao", {"gpu0": 8192, "gpu1": 6144, "ram": 32768, "frozen": 0})
client.close()
verifica("cuda baseline", mem(0) == antes0 and mem(1) == antes1,
         "%d/%d -> %d/%d" % (antes0, antes1, mem(0), mem(1)))
print("COMPLETO PASS" if not falhas else "COMPLETO FAIL %s" % falhas)
sys.exit(0 if not falhas else 1)
