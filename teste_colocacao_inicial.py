"""UMC Fase 11 passo 3 - colocacao inicial no registo.

Cenarios:
  A. Bloco quente (heat alto) nasce em gpu0/gpu1, nao em ram.
  B. Bloco frio (heat baixo) nasce em ram.
  C. Overflow: bloco que nao cabe em nenhum tier e marcado.
  D. SHA intacto apos registracao com colocacao inicial.
  E. tier explicito ainda e respeitado (nao e sobreposto).

Corre UMA vez. Sem commit.
"""

import hashlib
import os
import sys

import torch

RAIZ = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(RAIZ, "src")
sys.path.insert(0, SRC)

os.environ.pop("UMC_FROZEN_DIR", None)

import umc_client
import umc_blocks
import umc_strata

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


def padrao(id):
    offset = sum(id.encode())
    base = torch.full((4096,), float(offset % 256), dtype=torch.uint8)
    return base.repeat((16 * 1024 * 1024) // 4096)


def sha(t):
    return hashlib.sha256(
        t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def dev(t):
    if t.device.type == "cuda":
        return "cuda:%d" % t.device.index
    return t.device.type


def mem(idx):
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(idx) // (1024 * 1024)


print("=" * 70)
print("FASE 11 PASSO 3 - COLOCACAO INICIAL NO REGISTO")
print("=" * 70)

print("\n[0] memoria das placas ANTES")
antes0 = mem(0)
antes1 = mem(1)
print("  cuda:0 (RTX 5060 Ti) = %d MB" % antes0)
print("  cuda:1 (RTX 3060)    = %d MB" % antes1)

# Limpar registo anterior
for id in list(umc_blocks._blocks.keys()):
    try:
        umc_blocks.remove(id)
    except Exception:
        pass

# ---------------------------------------------------------------------------
print("\n[A] Bloco quente (heat alto) nasce em gpu0")

# Capacidades pequenas para forcar a escolha: gpu0=32 MB, gpu1=32 MB.
client = umc_client.UmcClient({"gpu0": 32, "gpu1": 32, "ram": 64,
                                "frozen": 0})

tensor_quente = padrao("quente")
sha_quente = sha(tensor_quente)
reg_quente = client.register("quente", tensor_quente, heat=5.0)
print("  tier inicial: %s (heat=5.0)" % reg_quente["tier"])
verifica("bloco quente nasce em gpu0",
         reg_quente["tier"] == "gpu0",
         "tier=%s" % reg_quente["tier"])
verifica("heat inicial correcto",
         reg_quente["heat"] == 5.0,
         "heat=%s" % reg_quente["heat"])
verifica("SHA do bloco quente intacto",
         sha_quente == sha(tensor_quente),
         "sha igual=%s" % (sha_quente == sha(tensor_quente)))

# ---------------------------------------------------------------------------
print("\n[B] Bloco frio (heat baixo) nasce em ram")

tensor_frio = padrao("frio")
sha_frio = sha(tensor_frio)
reg_frio = client.register("frio", tensor_frio, heat=0.1)
print("  tier inicial: %s (heat=0.1)" % reg_frio["tier"])
verifica("bloco frio nasce em ram",
         reg_frio["tier"] == "ram",
         "tier=%s" % reg_frio["tier"])
verifica("heat inicial do bloco frio correcto",
         reg_frio["heat"] == 0.1,
         "heat=%s" % reg_frio["heat"])
verifica("SHA do bloco frio intacto",
         sha_frio == sha(tensor_frio),
         "sha igual=%s" % (sha_frio == sha(tensor_frio)))

# ---------------------------------------------------------------------------
print("\n[C] Overflow: bloco que nao cabe em nenhum tier")

# gpu0 tem 32 MB, usado por "quente" (16 MB) -> 16 MB livre.
# gpu1 tem 32 MB, vazio -> 32 MB livre.
# Bloco de 16 MB com heat alto: cabe em gpu0 (16 MB livre) -> gpu0.
tensor_grande = padrao("grande")  # 16 MiB
sha_grande = sha(tensor_grande)
reg_grande = client.register("grande", tensor_grande, heat=5.0)
print("  tier inicial: %s (16 MB, heat=5.0)" % reg_grande["tier"])
verifica("bloco grande vai para gpu0 (ainda ha espaco)",
         reg_grande["tier"] == "gpu0",
         "tier=%s" % reg_grande["tier"])

# gpu0 agora: 16+16 = 32 MB cheio. gpu1: 16 MB usado -> 16 MB livre.
# Bloco de 16 MB: nao cabe em gpu0, cabe em gpu1 -> gpu1.
tensor_enorme = padrao("enorme")  # 16 MiB
sha_enorme = sha(tensor_enorme)
reg_enorme = client.register("enorme", tensor_enorme, heat=5.0)
print("  tier inicial: %s (16 MB, heat=5.0)" % reg_enorme["tier"])
verifica("bloco enorme vai para gpu1 (gpu0 cheio)",
         reg_enorme["tier"] == "gpu1",
         "tier=%s" % reg_enorme["tier"])

# gpu0: 32 MB cheio. gpu1: 32 MB cheio. ram: 16 MB usado -> 48 MB livre.
# Bloco de 48 MB: cabe em ram -> ram.
tensor_grande_ram = padrao("grande_ram")  # 16 MiB
sha_grande_ram = sha(tensor_grande_ram)
# Precisar de 48 MB: criar tensor de 3x16 = 48 MiB
tensor_48 = torch.cat([padrao("48a"), padrao("48b"), padrao("48c")])
sha_48 = sha(tensor_48)
reg_48 = client.register("bloco_48", tensor_48, heat=5.0)
print("  tier inicial: %s (48 MB, heat=5.0)" % reg_48["tier"])
verifica("bloco 48 MB vai para ram (gpu0/gpu1 cheios)",
         reg_48["tier"] == "ram",
         "tier=%s" % reg_48["tier"])

# gpu0: 32 cheio. gpu1: 16 usado (enorme) -> 16 MB livre.
# ram: 16+48 = 64 MB cheio.
# Bloco de 16 MB: cabe em gpu1 (16 MB livre) -> gpu1.
# Para gerar overflow real, precisamos de um bloco que nao caiba
# em gpu0 (cheio), gpu1 (16 MB livre) nem ram (cheio).
# Criar mais um bloco para encher gpu1 primeiro.
tensor_enche = padrao("enche")  # 16 MiB
sha_enche = sha(tensor_enche)
reg_enche = client.register("enche", tensor_enche, heat=5.0)
print("  tier inicial: %s (16 MB, heat=5.0)" % reg_enche["tier"])
verifica("bloco enche vai para gpu1 (gpu0 cheio, gpu1 tem espaco)",
         reg_enche["tier"] == "gpu1",
         "tier=%s" % reg_enche["tier"])

# gpu0: 32 cheio. gpu1: 32 cheio. ram: 64 cheio.
# Bloco de 16 MB: nao cabe em nenhum tier.
# frozen nao configurado -> vai para ram com overflow.
tensor_excessivo = padrao("excessivo")  # 16 MiB
sha_excessivo = sha(tensor_excessivo)
reg_excessivo = client.register("excessivo", tensor_excessivo, heat=5.0)
print("  tier inicial: %s (16 MB, heat=5.0)" % reg_excessivo["tier"])
verifica("bloco excessivo vai para ram (overflow)",
         reg_excessivo["tier"] == "ram",
         "tier=%s" % reg_excessivo["tier"])

# Verificar que tier_inicial devolve overflow=True para este caso.
uso = {t: 0 for t in umc_blocks.TIERS}
for b in umc_blocks.snapshot():
    uso[b["tier"]] += b["size_mb"]
tier_ovf, overflow = umc_strata.tier_inicial(
    16, 5.0, {"gpu0": 32, "gpu1": 32, "ram": 64, "frozen": 0},
    uso=uso, frozen_disponivel=False)
verifica("tier_inicial devolve overflow=True quando tudo cheio",
         overflow is True,
         "overflow=%s tier=%s" % (overflow, tier_ovf))

# ---------------------------------------------------------------------------
print("\n[D] SHA intacto apos registracao com colocacao inicial")

# Verificar SHA directamente nos tensores do cliente.
verifica("SHA de quente no cliente intacto",
         sha(client.tensores["quente"]) == sha_quente,
         "sha igual=%s" % (sha(client.tensores["quente"]) == sha_quente))
verifica("SHA de frio no cliente intacto",
         sha(client.tensores["frio"]) == sha_frio,
         "sha igual=%s" % (sha(client.tensores["frio"]) == sha_frio))
verifica("SHA de grande no cliente intacto",
         sha(client.tensores["grande"]) == sha_grande,
         "sha igual=%s" % (sha(client.tensores["grande"]) == sha_grande))
verifica("SHA de enorme no cliente intacto",
         sha(client.tensores["enorme"]) == sha_enorme,
         "sha igual=%s" % (sha(client.tensores["enorme"]) == sha_enorme))
verifica("SHA de bloco_48 no cliente intacto",
         sha(client.tensores["bloco_48"]) == sha_48,
         "sha igual=%s" % (sha(client.tensores["bloco_48"]) == sha_48))
verifica("SHA de enche no cliente intacto",
         sha(client.tensores["enche"]) == sha_enche,
         "sha igual=%s" % (sha(client.tensores["enche"]) == sha_enche))
verifica("SHA de excessivo no cliente intacto",
         sha(client.tensores["excessivo"]) == sha_excessivo,
         "sha igual=%s" % (sha(client.tensores["excessivo"]) == sha_excessivo))

# ---------------------------------------------------------------------------
print("\n[E] tier explicito ainda e respeitado")

tensor_explicito = padrao("explicito")
sha_explicito = sha(tensor_explicito)
reg_explicito = client.register("explicito", tensor_explicito,
                                 tier="gpu1", heat=10.0)
print("  tier inicial: %s (explicito=gpu1, heat=10.0)"
      % reg_explicito["tier"])
verifica("tier explicito gpu1 e respeitado",
         reg_explicito["tier"] == "gpu1",
         "tier=%s" % reg_explicito["tier"])
verifica("heat explicito aplicado",
         reg_explicito["heat"] == 10.0,
         "heat=%s" % reg_explicito["heat"])

# ---------------------------------------------------------------------------
print("\n[alloc final]")
for id in list(client.tensores.keys()):
    client.tensores.pop(id, None)
torch.cuda.empty_cache()

fin0 = mem(0)
fin1 = mem(1)
verifica("cuda:0 volta a %d MB" % antes0, fin0 == antes0,
         "antes=%d fim=%d" % (antes0, fin0))
verifica("cuda:1 volta a %d MB" % antes1, fin1 == antes1,
         "antes=%d fim=%d" % (antes1, fin1))

print("\n" + "=" * 70)
print("  verificacoes: %d  PASS: %d  FAIL: %d"
      % (_total, _total - len(_falhas), len(_falhas)))
if _falhas:
    print("  falhas: %s" % _falhas)
print("=" * 70)
print("COLOCACAO INICIAL PASS" if not _falhas else "COLOCACAO INICIAL FAIL")
sys.exit(0 if not _falhas else 1)