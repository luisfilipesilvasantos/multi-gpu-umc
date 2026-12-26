"""UMC Fase 15 - app cliente com API UmcClient.

8 blocos float32 64MiB, heat descendente (40..1).
Capacidades iniciais gpu0=128 gpu1=128 ram=1024 frozen=0.
Regista em RAM, execute, verifica tiers/devices/checksum.
Depois soma de cada tensor no device onde ficou.
Pressao: gpu0=64 gpu1=64, execute outra vez, blocos frios migram RAM.
Baseline/pico/depois CUDA duas placas, close, baseline restaurado.
"""
import hashlib, os, sys
import torch

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(RAIZ, "src"))
import umc_blocks
import umc_client

SIZE_BYTES = 64 * 1024 * 1024
SIZE_MIB = 64
IDS = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"]
HEATS = {id: 40.0 - i for i, id in enumerate(IDS)}
CAPACIDADES_INICIAIS = {"gpu0": 128, "gpu1": 128, "ram": 1024, "frozen": 0}
CAPACIDADES_PRESSAO = {"gpu0": 64, "gpu1": 64, "ram": 1024, "frozen": 0}

falhas = []


def verifica(nome, cond, detalhe=""):
    print((" [PASS] " if cond else " [FAIL] ") + nome + " " + str(detalhe))
    if not cond:
        falhas.append(nome)


def padrao(i):
    base = torch.full((4096,), float(17 + i * 31), dtype=torch.float32)
    return base.repeat(SIZE_BYTES // (4096 * 4))


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def dev(t):
    return "cuda:%d" % t.device.index if t.device.type == "cuda" else t.device.type


def tiers(client):
    return {b["id"]: b["tier"] for b in client.snapshot() if b["id"] in IDS}


def mem(i):
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(i) // (1024 * 1024)


def soma_no_device(client):
    """Calcula soma de cada tensor no device onde ficou."""
    resultado = {}
    for id in IDS:
        t = client.tensores[id]
        resultado[id] = (id, dev(t), float(t.sum().item()))
    return resultado


def soma_esperada(id):
    """Soma esperada do tensor: float(17 + i*31) * (SIZE_MIB * 1024 * 1024 // 4)."""
    i = IDS.index(id)
    num_elems = SIZE_BYTES // 4
    return float(17 + i * 31) * num_elems


# Limpa estado anterior.
for id in IDS:
    try:
        umc_blocks.remove(id)
    except KeyError:
        pass

antes0, antes1 = mem(0), mem(1)
print("baseline cuda:0=%dMB cuda:1=%dMB" % (antes0, antes1))

client = umc_client.UmcClient(CAPACIDADES_INICIAIS)
print("capacidades: %s" % client.capacidades)

# 1. Registar em RAM com heat descendente.
for i, id in enumerate(IDS):
    client.register(id, padrao(i), tier="ram", heat=HEATS[id])
    bloco = umc_blocks.get(id)
    print("  %s: %dMB, heat=%.1f, tier=%s" % (id, bloco["size_mb"], bloco["heat"], bloco["tier"]))

shas = {id: sha(client.tensores[id]) for id in IDS}
print("checksums registados: %s" % {id: shas[id][:16] for id in IDS})

# 2. Plan e execute iniciais.
plano = client.plan()
print("plano inicial: %s" % plano["plano"])
print("overflow inicial: %s" % plano["overflow"])

rel = client.execute()
print("movidos: %s" % [(m["id"], m["de"], m["para"]) for m in rel["movidos"]])
print("falhou: %s" % rel["falhou"])
print("nao_tentados: %s" % rel["nao_tentados"])

print("tiers pos-exec: %s" % tiers(client))
print("devices pos-exec: %s" % {id: dev(client.tensores[id]) for id in IDS})

verifica("execute inicial sem falhas", rel["falhou"] == [], rel["falhou"])
verifica("execute inicial sem nao_tentados", rel["nao_tentados"] == [], rel["nao_tentados"])
verifica("checksums iniciais intactos", all(sha(client.tensores[id]) == shas[id] for id in IDS))

# 3. Verificar soma de cada tensor no device onde ficou.
print("\n[2] soma por tensor no device actual")
for id, d, s in soma_no_device(client).values():
    esp = soma_esperada(id)
    ok = abs(s - esp) < abs(esp) * 1e-4
    print("  %s (%s) soma=%.4f esperada=%.4f delta=%.2e" % (id, d, s, esp, abs(s - esp)))
    verifica("soma %s correcta" % id, ok, "delta=%.2e" % abs(s - esp))

pico0, pico1 = mem(0), mem(1)
print("pico inicial cuda:0=%dMB cuda:1=%dMB" % (pico0, pico1))

# 4. Pressao: gpu0=64 gpu1=64, execute outra vez.
print("\n[3] pressao gpu0=64 gpu1=64")
client.capacidades = dict(CAPACIDADES_PRESSAO)
plano_p = client.plan()
print("plano pressao: %s" % plano_p["plano"])
print("overflow pressao: %s" % plano_p["overflow"])

rel_p = client.execute()
print("movidos pressao: %s" % [(m["id"], m["de"], m["para"]) for m in rel_p["movidos"]])
print("falhou pressao: %s" % rel_p["falhou"])
print("nao_tentados pressao: %s" % rel_p["nao_tentados"])

print("tiers pressao: %s" % tiers(client))
print("devices pressao: %s" % {id: dev(client.tensores[id]) for id in IDS})

verifica("execute pressao sem falhas", rel_p["falhou"] == [], rel_p["falhou"])
verifica("execute pressao sem nao_tentados", rel_p["nao_tentados"] == [], rel_p["nao_tentados"])
verifica("checksums pressao intactos", all(sha(client.tensores[id]) == shas[id] for id in IDS))

# 5. Verificar soma novamente apos pressao.
print("\n[4] soma por tensor apos pressao")
for id, d, s in soma_no_device(client).values():
    esp = soma_esperada(id)
    ok = abs(s - esp) < abs(esp) * 1e-4
    print("  %s (%s) soma=%.4f esperada=%.4f delta=%.2e" % (id, d, s, esp, abs(s - esp)))
    verifica("soma pressao %s correcta" % id, ok, "delta=%.2e" % abs(s - esp))

# 6. Baseline final.
client.close()
fim0, fim1 = mem(0), mem(1)
print("\ndepois cuda:0=%dMB cuda:1=%dMB" % (fim0, fim1))
verifica("cuda:0 baseline restaurado", fim0 == antes0, "%d->%d" % (antes0, fim0))
verifica("cuda:1 baseline restaurado", fim1 == antes1, "%d->%d" % (antes1, fim1))

print("\nPRESSAO FASE15 PASS" if not falhas else "\nPRESSAO FASE15 FAIL %s" % falhas)
sys.exit(0 if not falhas else 1)