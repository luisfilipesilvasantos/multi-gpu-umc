"""UMC Fase 19 - corrupcao injectada no destino.
Monkeypatch checksum destino errado uma vez: migrate deve levantar
IOError, fonte intacta. Retry sem patch deve passar checksum igual.
"""
import os, sys
import torch
RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(RAIZ, "src"))
import umc_transport

falhas = []
def verifica(nome, cond, detalhe=""):
    print((" [PASS] " if cond else " [FAIL] ") + nome + " " + str(detalhe))
    if not cond:
        falhas.append(nome)

orig = torch.arange(1024 * 1024, dtype=torch.uint8).repeat(16)  # 16 MiB
sha_antes = umc_transport.checksum_tensor(orig)
real_checksum = umc_transport.checksum_tensor
chamadas = {"n": 0}
def checksum_corrompido(t):
    chamadas["n"] += 1
    if chamadas["n"] == 2:  # destino
        return "0" * 64
    return real_checksum(t)

umc_transport.checksum_tensor = checksum_corrompido
try:
    novo, rel = umc_transport.migrate_tensor(orig, "gpu0")
    verifica("corrupcao detectada IOError", False, "migrou sem erro")
except IOError as exc:
    verifica("corrupcao detectada IOError", "checksum mismatch" in str(exc), exc)
finally:
    umc_transport.checksum_tensor = real_checksum

verifica("fonte intacta device", orig.device.type == "cpu", orig.device)
verifica("fonte intacta checksum", real_checksum(orig) == sha_antes)

novo, rel = umc_transport.migrate_tensor(orig, "gpu0")
verifica("retry ok", rel["ok"] and novo.device.type == "cuda" and novo.device.index == 0,
         "%s %s" % (novo.device, rel))
verifica("retry checksum igual", real_checksum(novo) == sha_antes)
del novo
torch.cuda.empty_cache()
print("CORRUPCAO PASS" if not falhas else "CORRUPCAO FAIL %s" % falhas)
sys.exit(0 if not falhas else 1)
