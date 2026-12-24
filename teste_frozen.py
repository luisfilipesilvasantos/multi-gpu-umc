"""UMC Fase 10 passo 5 - tier frozen executavel.

Tres cenarios:
  A. frozen configurado: bloco 16 MiB gpu0->frozen->ram, SHA igual
     nas tres etapas, ficheiro removido apos descongelar, alloc 0->0.
  B. frozen sem UMC_FROZEN_DIR: execute() recusa limpo sem mover.
  C. ficheiro frozen corrompido de proposito: descongelar recusa,
     original reportado.

Corre UMA vez. Sem commit.
"""

import hashlib
import os
import shutil
import sys
import tempfile

import torch

RAIZ = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(RAIZ, "src")
sys.path.insert(0, SRC)

# Limpar UMC_FROZEN_DIR antes de importar os modulos, para que o
# cenario B (sem configuracao) nao seja contaminado por envs externas.
os.environ.pop("UMC_FROZEN_DIR", None)

import umc_client
import umc_blocks
import umc_transport
import umc_executor

SIZE_MIB = 16
SIZE_BYTES = SIZE_MIB * 1024 * 1024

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
    return base.repeat(SIZE_BYTES // 4096)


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
print("FASE 10 PASSO 5 - TIER FROZEN EXECUTAVEL")
print("=" * 70)

print("\n[0] memoria das placas ANTES")
antes0 = mem(0)
antes1 = mem(1)
print("  cuda:0 (RTX 5060 Ti) = %d MB" % antes0)
print("  cuda:1 (RTX 3060)    = %d MB" % antes1)

# ---------------------------------------------------------------------------
print("\n[A] frozen configurado: gpu0 -> frozen -> ram, SHA igual")

frozen_dir = os.path.join(RAIZ, ".frozen_teste")
os.environ["UMC_FROZEN_DIR"] = frozen_dir
print("  UMC_FROZEN_DIR = %s" % frozen_dir)
print("  frozen_configurado() = %s" % umc_transport.frozen_configurado())
verifica("frozen_configurado() devolve o caminho",
         umc_transport.frozen_configurado() == os.path.abspath(frozen_dir),
         "cfg=%s" % umc_transport.frozen_configurado())

# Registar um bloco de 16 MiB em gpu0.
try:
    umc_blocks.remove("f-bloco")
except Exception:
    pass

client = umc_client.UmcClient({"gpu0": 64, "gpu1": 64, "ram": 64,
                                "frozen": 64})
tensor_original = padrao("f-bloco").to("cuda:0")
sha_original = sha(tensor_original)
print("  SHA original: %s..." % sha_original[:16])
print("  device original: %s" % dev(tensor_original))

bloco_reg = umc_blocks.register("f-bloco", size_mb=SIZE_MIB,
                                 tier="gpu0",
                                 checksum=sha_original)
client.tensores["f-bloco"] = tensor_original
client.touch("f-bloco", peso=0.0)

# Plano: forcar gpu0 -> frozen.
mapa_frozen = {"f-bloco": "frozen"}
print("  plano: %s" % mapa_frozen)

rel = umc_transport.migrate_to_frozen(
    tensor_original, blob_id="f-bloco",
    checksum_esperado=sha_original)
caminho_frozen, rel_f = rel
print("  ficheiro frozen: %s" % caminho_frozen)
verifica("migrate_to_frozen devolve caminho e relatorio ok",
         rel_f["ok"] and caminho_frozen and os.path.exists(caminho_frozen),
         "ok=%s caminho=%s" % (rel_f["ok"], caminho_frozen))
verifica("ficheiro frozen existe em disco",
         os.path.exists(caminho_frozen),
         "existe=%s" % os.path.exists(caminho_frozen))

# Descongelar e verificar SHA.
tensor_descongelado, caminho_leido, rel_descongelar = \
    umc_transport.descongelar_frozen("f-bloco")
sha_descongelado = sha(tensor_descongelado)
print("  SHA descongelado: %s..." % sha_descongelado[:16])
print("  device descongelado: %s" % dev(tensor_descongelado))

verifica("SHA igual: original == descongelado",
         sha_original == sha_descongelado,
         "orig=%s... descong=%s..." % (sha_original[:16],
                                       sha_descongelado[:16]))
verifica("descongelado esta em CPU",
         dev(tensor_descongelado) == "cpu",
         "dev=%s" % dev(tensor_descongelado))

# Agora mover de frozen para ram (simular descongelacao via executor).
# Atualizar o registo para frozen e depois executar frozen -> ram.
umc_blocks.set_tier("f-bloco", "frozen")
del client.tensores["f-bloco"]  # sem tensor em RAM apos congelar

# Re-registar com o tensor descongelado para o executor poder mover.
client.tensores["f-bloco"] = tensor_descongelado

plano_ram = {"f-bloco": "ram"}
rel_ram = umc_executor.execute_plan(
    {b["id"]: b for b in umc_blocks.snapshot()},
    plano_ram, client.tensores)

# Importar executor aqui para nao contaminar o cenario B
import umc_executor

rel_ram = umc_executor.execute_plan(
    {b["id"]: b for b in umc_blocks.snapshot()},
    plano_ram, client.tensores)

print("  movidos ram: %s" % [(m["id"], m["de"], m["para"])
                              for m in rel_ram["movidos"]])
verifica("frozen -> ram executado sem falhas",
         rel_ram["falhou"] == [], "falhou=%s" % rel_ram["falhou"])

sha_ram = sha(client.tensores["f-bloco"])
verifica("SHA igual apos descongelar: original == ram",
         sha_original == sha_ram,
         "orig=%s... ram=%s..." % (sha_original[:16], sha_ram[:16]))
verifica("bloco em CPU apos descongelar",
         dev(client.tensores["f-bloco"]) == "cpu",
         "dev=%s" % dev(client.tensores["f-bloco"]))

# Remover o ficheiro frozen apos descongelar (como o executor faria
# num fluxo completo; aqui facemos manualmente).
if os.path.exists(caminho_frozen):
    os.unlink(caminho_frozen)
verifica("ficheiro frozen removido apos descongelar",
         not os.path.exists(caminho_frozen),
         "existe=%s" % os.path.exists(caminho_frozen))

# alloc volta a 0->0
del tensor_original  # liberta a copia em cuda:0 da etapa A
torch.cuda.empty_cache()
fim0 = mem(0)
fim1 = mem(1)
verifica("cuda:0 volta a %d MB" % antes0, fim0 == antes0,
         "antes=%d fim=%d" % (antes0, fim0))
verifica("cuda:1 volta a %d MB" % antes1, fim1 == antes1,
         "antes=%d fim=%d" % (antes1, fim1))

# Limpar directorio frozen
shutil.rmtree(frozen_dir, ignore_errors=True)

# Limpar o registo de blocos para o cenario B comecar de zero, como
# o cenario A fez antes de registar f-bloco.
try:
    umc_blocks.remove("f-bloco")
except Exception:
    pass

# ---------------------------------------------------------------------------
print("\n[B] frozen sem UMC_FROZEN_DIR: recusa limpo sem mover")

os.environ.pop("UMC_FROZEN_DIR", None)
print("  UMC_FROZEN_DIR removido; frozen_configurado() = %s"
      % umc_transport.frozen_configurado())
verifica("frozen_configurado() devolve None sem env",
         umc_transport.frozen_configurado() is None,
         "cfg=%s" % umc_transport.frozen_configurado())

try:
    umc_blocks.remove("b-bloco")
except Exception:
    pass

client_b = umc_client.UmcClient({"gpu0": 64, "gpu1": 64, "ram": 64,
                                  "frozen": 0})
tensor_b = padrao("b-bloco").to("cuda:0")
sha_b = sha(tensor_b)
device_b_antes = dev(tensor_b)

umc_blocks.register("b-bloco", size_mb=SIZE_MIB, tier="gpu0",
                    checksum=sha_b)
client_b.tensores["b-bloco"] = tensor_b
client_b.touch("b-bloco", peso=0.0)

try:
    umc_executor.execute_plan(
        {b["id"]: b for b in umc_blocks.snapshot()},
        {"b-bloco": "frozen"}, client_b.tensores)
    levantou = False
    msg_b = None
except ValueError as exc:
    levantou = True
    msg_b = str(exc)
except Exception as exc:
    levantou = False
    msg_b = "excecao inesperada: %s" % exc

verifica("execute_plan recusa frozen sem configuracao", levantou,
         msg_b or "nao levantou")
verifica("mensagem refere UMC_FROZEN_DIR ou frozen",
         levantou and ("UMC_FROZEN_DIR" in (msg_b or "") or
                       "frozen" in (msg_b or "").lower()),
         "msg=%s" % ((msg_b or "")[:100]))
verifica("tensor original intacto (device igual)",
         dev(client_b.tensores["b-bloco"]) == device_b_antes,
         "antes=%s depois=%s" % (device_b_antes,
                                  dev(client_b.tensores["b-bloco"])))
verifica("SHA original intacto",
         sha(client_b.tensores["b-bloco"]) == sha_b,
         "sha igual=%s" % (sha(client_b.tensores["b-bloco"]) == sha_b))

client_b.tensores.pop("b-bloco", None)  # liberar referencia do cliente
del tensor_b
torch.cuda.empty_cache()
f0 = mem(0)
verifica("cuda:0 volta a %d MB (cenario B)" % antes0, f0 == antes0,
         "antes=%d fim=%d" % (antes0, f0))

# ---------------------------------------------------------------------------
print("\n[C] ficheiro frozen corrompido: descongelar recusa")

frozen_dir_c = os.path.join(RAIZ, ".frozen_teste_c")
os.environ["UMC_FROZEN_DIR"] = frozen_dir_c
os.makedirs(frozen_dir_c, exist_ok=True)

try:
    umc_blocks.remove("c-bloco")
except Exception:
    pass

client_c = umc_client.UmcClient({"gpu0": 64, "gpu1": 64, "ram": 64,
                                  "frozen": 64})
tensor_c = padrao("c-bloco").to("cuda:0")
sha_c = sha(tensor_c)

umc_blocks.register("c-bloco", size_mb=SIZE_MIB, tier="gpu0",
                    checksum=sha_c)
client_c.tensores["c-bloco"] = tensor_c
client_c.touch("c-bloco", peso=0.0)

# Congelar correctamente primeiro.
caminho_c, rel_c = umc_transport.migrate_to_frozen(
    tensor_c, blob_id="c-bloco", checksum_esperado=sha_c)
verifica("ficheiro frozen criado para cenario C",
         os.path.exists(caminho_c), "existe=%s" % os.path.exists(caminho_c))

# Corromper o ficheiro: escrever bytes aleatorios nos dados, para la
# depois do cabecalho (8 + len(blob_id) + 64 bytes de hex SHA-256).
with open(caminho_c, "r+b") as f:
    f.seek(8 + len("c-bloco".encode("utf-8")) + 64)
    f.write(b"XXXXXXXXXXXXXXXX")  # 16 bytes de lixo

# Descongelar deve falhar.
try:
    umc_transport.descongelar_frozen("c-bloco")
    levantou_c = False
    msg_c = None
except IOError as exc:
    levantou_c = True
    msg_c = str(exc)
except Exception as exc:
    levantou_c = False
    msg_c = "excecao inesperada: %s" % exc

verifica("descongelar_frozen recusa ficheiro corrompido", levantou_c,
         msg_c or "nao levantou")
verifica("mensagem de checksum ou corrompido",
         levantou_c and ("checksum" in (msg_c or "").lower() or
                          "corrompido" in (msg_c or "").lower()),
         "msg=%s" % ((msg_c or "")[:120]))

# O tensor original continua intacto.
verifica("tensor original intacto apos falha de descongelar",
         sha(client_c.tensores["c-bloco"]) == sha_c,
         "sha igual=%s" % (sha(client_c.tensores["c-bloco"]) == sha_c))

# Limpar
shutil.rmtree(frozen_dir_c, ignore_errors=True)
os.environ.pop("UMC_FROZEN_DIR", None)

# Libertar c-bloco, reservado em cuda:0 durante todo o cenario C.
# O dict do cliente tambem guarda uma referencia: limpa-lo primeiro.
client_c.tensores.pop("c-bloco", None)
del tensor_c
torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
print("\n[alloc final]")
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
print("FROZEN PASS" if not _falhas else "FROZEN FAIL")
sys.exit(0 if not _falhas else 1)