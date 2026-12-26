"""UMC Fase 20 - blocos reais do ficheiro modelo Qwen4 GGUF.
Le primeiros 512MiB shard em 8 blocos 64MiB, manager distribui
gpu0/gpu1/ram, pressao migra frios, checksum e reconstrucao ordem.
Nao faz inferencia; prova dados modelo real sem corrupcao.
"""
import hashlib, os, sys
import torch
RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(RAIZ, "src"))
import umc_blocks
import umc_client

MODELO = r"E:\modelos-llama\Qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
BLOCO = 64 * 1024 * 1024
N = 8
IDS = ["m%d" % i for i in range(N)]
falhas = []
def verifica(nome, cond, detalhe=""):
    print((" [PASS] " if cond else " [FAIL] ") + nome + " " + str(detalhe))
    if not cond:
        falhas.append(nome)
def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
def mem(i):
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(i) // (1024 * 1024)

print("modelo:", MODELO)
print("tamanho ficheiro GB: %.2f" % (os.path.getsize(MODELO) / 1e9))
dados = []
with open(MODELO, "rb") as f:
    for i in range(N):
        raw = f.read(BLOCO)
        assert len(raw) == BLOCO, len(raw)
        dados.append(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
hash_original = hashlib.sha256(b"".join(d.numpy().tobytes() for d in dados)).hexdigest()
print("hash 512MiB original:", hash_original)

for id in IDS:
    try:
        umc_blocks.remove(id)
    except KeyError:
        pass
antes0, antes1 = mem(0), mem(1)
client = umc_client.UmcClient({"gpu0": 128, "gpu1": 128, "ram": 1024, "frozen": 0})
for i, id in enumerate(IDS):
    client.register(id, dados[i], tier="ram", heat=80.0 - i * 10)
shas = {id: sha(client.tensores[id]) for id in IDS}

def fase(nome, caps):
    client.capacidades = dict(caps)
    rel = client.execute()
    tiers = {b["id"]: b["tier"] for b in client.snapshot() if b["id"] in IDS}
    print(nome, "tiers=", tiers, "movidos=", [(m["id"], m["de"], m["para"]) for m in rel["movidos"]])
    verifica(nome + " sem falhas", rel["falhou"] == [] and rel["nao_tentados"] == [])
    verifica(nome + " checksum blocos", all(sha(client.tensores[i]) == shas[i] for i in IDS))
    recon = hashlib.sha256(b"".join(client.tensores[i].cpu().numpy().tobytes() for i in IDS)).hexdigest()
    verifica(nome + " reconstrucao 512MiB", recon == hash_original, recon[:16])

fase("A", {"gpu0": 128, "gpu1": 128, "ram": 1024, "frozen": 0})
print("pico cuda:0=%dMB cuda:1=%dMB" % (mem(0), mem(1)))
fase("B pressao", {"gpu0": 64, "gpu1": 64, "ram": 1024, "frozen": 0})
client.close()
verifica("cuda baseline", mem(0) == antes0 and mem(1) == antes1,
         "%d/%d -> %d/%d" % (antes0, antes1, mem(0), mem(1)))
print("MODELO REAL PASS" if not falhas else "MODELO REAL FAIL %s" % falhas)
sys.exit(0 if not falhas else 1)
