"""UMC Fase 11 passo 2 - preparar(fase/expert/ids).

Cenarios:
  A. preparar(fase="A") promove os blocos de A para gpu0, SHA preservado.
  B. preparar(fase="B") troca: B para gpu0, A despromovido, sem OOM.
  C. preparar(ids=[...]) com ids explicitos.
  D. Erros: nenhum argumento, argumentos em conflito, fase inexistente.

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
print("FASE 11 PASSO 2 - PREPARAR FASE/EXPERT/IDS")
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
print("\n[A] preparar(fase='A') promove A para gpu0")

# Registrar blocos de A e B em ram, com tags.
# A: dois blocos de 16 MiB. B: um bloco de 16 MiB.
# Capacidades pequenas para forcar a promocao: gpu0=32 MiB.
client = umc_client.UmcClient({"gpu0": 32, "gpu1": 32, "ram": 64,
                                "frozen": 0})

sha_a1 = None
sha_a2 = None
sha_b1 = None

# Bloco A1 — criar directamente em CPU para evitar memoria em cuda:0.
tensor_a1 = padrao("a1")  # em CPU
sha_a1 = sha(tensor_a1)
umc_blocks.register("a1", size_mb=16, tier="ram",
                    checksum=sha_a1, fase="A")
client.tensores["a1"] = tensor_a1

# Bloco A2
tensor_a2 = padrao("a2")  # em CPU
sha_a2 = sha(tensor_a2)
umc_blocks.register("a2", size_mb=16, tier="ram",
                    checksum=sha_a2, fase="A")
client.tensores["a2"] = tensor_a2

# Bloco B1
tensor_b1 = padrao("b1")  # em CPU
sha_b1 = sha(tensor_b1)
umc_blocks.register("b1", size_mb=16, tier="ram",
                    checksum=sha_b1, fase="B")
client.tensores["b1"] = tensor_b1

torch.cuda.empty_cache()
mem_antes_prep = mem(0)
print("  mem cuda:0 antes de preparar: %d MB" % mem_antes_prep)

# Verificar que A tem dois blocos
ids_a = umc_blocks.blocos_da_fase("A")
verifica("blocos_da_fase('A') devuelve a1 e a2",
         sorted(ids_a) == ["a1", "a2"], "ids=%s" % ids_a)

rel_a = client.preparar(fase="A")
print("  promovidos: %s" % rel_a["promovidos"])
print("  despromovidos: %s" % rel_a["despromovidos"])
print("  movidos: %s" % [(m["id"], m["de"], m["para"])
                          for m in rel_a["movidos"]])

verifica("preparar(fase='A') sem falhas", rel_a["falhou"] == [],
         "falhou=%s" % rel_a["falhou"])
verifica("a1 promovido", "a1" in rel_a["promovidos"],
         "promovidos=%s" % rel_a["promovidos"])
verifica("a2 promovido", "a2" in rel_a["promovidos"],
         "promovidos=%s" % rel_a["promovidos"])
verifica("b1 nao promovido (fase B)", "b1" not in rel_a["promovidos"],
         "promovidos=%s" % rel_a["promovidos"])

# Verificar que a1 e a2 estao em gpu0
bloco_a1 = umc_blocks.get("a1")
bloco_a2 = umc_blocks.get("a2")
verifica("a1 em gpu0 apos preparar", bloco_a1["tier"] == "gpu0",
         "tier=%s" % bloco_a1["tier"])
verifica("a2 em gpu0 apos preparar", bloco_a2["tier"] == "gpu0",
         "tier=%s" % bloco_a2["tier"])

# Verificar SHA preservado
sha_a1_depois = sha(client.tensores["a1"])
sha_a2_depois = sha(client.tensores["a2"])
verifica("SHA de a1 preservado apos preparar",
         sha_a1 == sha_a1_depois,
         "antes=%s... depois=%s..." % (sha_a1[:16], sha_a1_depois[:16]))
verifica("SHA de a2 preservado apos preparar",
         sha_a2 == sha_a2_depois,
         "antes=%s... depois=%s..." % (sha_a2[:16], sha_a2_depois[:16]))

# Verificar device
verifica("a1 em cuda:0", dev(client.tensores["a1"]) == "cuda:0",
         "dev=%s" % dev(client.tensores["a1"]))
verifica("a2 em cuda:0", dev(client.tensores["a2"]) == "cuda:0",
         "dev=%s" % dev(client.tensores["a2"]))

# b1 continua em ram
bloco_b1 = umc_blocks.get("b1")
verifica("b1 continua em ram", bloco_b1["tier"] == "ram",
         "tier=%s" % bloco_b1["tier"])

# ---------------------------------------------------------------------------
print("\n[B] preparar(fase='B') troca A por B sem OOM")

# gpu0 tem 32 MiB; a1+a2 = 32 MiB ja ocupam gpu0.
# B precisa de 16 MiB em gpu0 -> tem de despromover A.
rel_b = client.preparar(fase="B")
print("  promovidos: %s" % rel_b["promovidos"])
print("  despromovidos: %s" % rel_b["despromovidos"])
print("  movidos: %s" % [(m["id"], m["de"], m["para"])
                          for m in rel_b["movidos"]])

verifica("preparar(fase='B') sem falhas", rel_b["falhou"] == [],
         "falhou=%s" % rel_b["falhou"])
verifica("b1 promovido", "b1" in rel_b["promovidos"],
         "promovidos=%s" % rel_b["promovidos"])
verifica("a1 despromovido", "a1" in rel_b["despromovidos"],
         "despromovidos=%s" % rel_b["despromovidos"])
verifica("a2 despromovido", "a2" in rel_b["despromovidos"],
         "despromovidos=%s" % rel_b["despromovidos"])

# Verificar que b1 esta em gpu0
bloco_b1_depois = umc_blocks.get("b1")
verifica("b1 em gpu0 apos preparar B", bloco_b1_depois["tier"] == "gpu0",
         "tier=%s" % bloco_b1_depois["tier"])
verifica("b1 em cuda:0", dev(client.tensores["b1"]) == "cuda:0",
         "dev=%s" % dev(client.tensores["b1"]))

# SHA de b1 preservado
sha_b1_depois = sha(client.tensores["b1"])
verifica("SHA de b1 preservado", sha_b1 == sha_b1_depois,
         "antes=%s... depois=%s..." % (sha_b1[:16], sha_b1_depois[:16]))

# A despromovidos para ram
bloco_a1_depois = umc_blocks.get("a1")
bloco_a2_depois = umc_blocks.get("a2")
verifica("a1 em ram apos preparar B", bloco_a1_depois["tier"] == "ram",
         "tier=%s" % bloco_a1_depois["tier"])
verifica("a2 em ram apos preparar B", bloco_a2_depois["tier"] == "ram",
         "tier=%s" % bloco_a2_depois["tier"])

# SHA de A preservado apos despromover
sha_a1_tres = sha(client.tensores["a1"])
sha_a2_tres = sha(client.tensores["a2"])
verifica("SHA de a1 preservado apos despromover",
         sha_a1 == sha_a1_tres,
         "antes=%s... depois=%s..." % (sha_a1[:16], sha_a1_tres[:16]))
verifica("SHA de a2 preservado apos despromover",
         sha_a2 == sha_a2_tres,
         "antes=%s... depois=%s..." % (sha_a2[:16], sha_a2_tres[:16]))

# Sem OOM: cuda:0 deve ter apenas b1 (16 MiB), a1/a2 foram para ram.
# Nota: as tensores originais criadas em cuda:0 no inicio do teste
# podem ainda estar em cache; o que importa e que nao ha OOM.
mem_0 = mem(0)
print("  mem cuda:0 depois de preparar B: %d MB" % mem_0)
verifica("cuda:0 dentro da capacidade (sem OOM)", mem_0 <= 32,
         "mem=%d MB, capacidade gpu0=32 MB" % mem_0)

# ---------------------------------------------------------------------------
print("\n[C] preparar(ids=[...]) com ids explicitos")

# Despromover b1 e promover b1 de novo via ids.
rel_ids = client.preparar(ids=["b1"])
print("  promovidos: %s" % rel_ids["promovidos"])
print("  despromovidos: %s" % rel_ids["despromovidos"])

verifica("preparar(ids=['b1']) sem falhas", rel_ids["falhou"] == [],
         "falhou=%s" % rel_ids["falhou"])
# b1 ja esta em gpu0 apos B (com o fix), nada a mover.
verifica("b1 ja em gpu0, nada movido", rel_ids["movidos"] == [],
         "movidos=%s" % rel_ids["movidos"])

# ---------------------------------------------------------------------------
print("\n[D] Erros")

# Nenhum argumento
try:
    client.preparar()
    levantou = False
except ValueError:
    levantou = True
verifica("preparar() sem argumentos levanta ValueError", levantou,
         "levantou=%s" % levantou)

# Argumentos em conflito
try:
    client.preparar(ids=["b1"], fase="A")
    levantou = False
except ValueError:
    levantou = True
verifica("preparar(ids, fase) em conflito levanta ValueError", levantou,
         "levantou=%s" % levantou)

# Fase inexistente
try:
    client.preparar(fase="nao-existe")
    levantou = False
except ValueError:
    levantou = True
verifica("preparar(fase='nao-existe') levanta ValueError", levantou,
         "levantou=%s" % levantou)

# ---------------------------------------------------------------------------
print("\n[alloc final]")
# Libertar tudo
for id in list(client.tensores.keys()):
    client.tensores.pop(id, None)
del tensor_a1, tensor_a2, tensor_b1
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
print("PREPARAR PASS" if not _falhas else "PREPARAR FAIL")
sys.exit(0 if not _falhas else 1)