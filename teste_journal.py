"""UMC Fase 10 passo 4 - teste do journal de migracao.

Quatro cenarios, todos com blocos reais pequenos (2 MiB, SHA
distintos):
  A. execute() com sucesso: journal limpo (apagado)
  B. execute() com falha a meio (mock): journal mantido com
     movidos/falhados/nao_tentados e estado=falhou
  C. arranque com journal pendente: reportar sem mover nada
  D. journal corrompido: reportado sem crash

Verifica tambem que os SHAs dos blocos estao preservados e que
o alloc CUDA volta a 0->0. Corre UMA vez. Sem commit.
"""

import hashlib
import os
import sys
import torch

RAIZ = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(RAIZ, "src")
sys.path.insert(0, SRC)

import umc_client
import umc_blocks
import umc_journal

# Journal em ficheiro temporario dedicado: nao toca no default
# nem interfere com outras corridas.
JOURNAL_TMP = os.path.join(RAIZ, ".journal_teste.json")

SIZE_MIB = 2
SIZE_BYTES = SIZE_MIB * 1024 * 1024

IDS = ["j-a", "j-b", "j-c", "j-d"]
HEATS = {"j-a": 10.0, "j-b": 6.0, "j-c": 2.0, "j-d": 0.0}

_falhas = []
_total = 0


def verifica(nome, condicao, detalhe):
    global _total
    _total += 1
    if condicao:
        print("  [PASS] %-58s %s" % (nome, detalhe))
    else:
        _falhas.append(nome)
        print("  [FAIL] %-58s %s" % (nome, detalhe))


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


def limpa_journal():
    if os.path.exists(JOURNAL_TMP):
        os.unlink(JOURNAL_TMP)


def registos_limpos():
    for id in IDS:
        try:
            umc_blocks.remove(id)
        except Exception:
            pass


def novo_client():
    registos_limpos()
    limpa_journal()
    c = umc_client.UmcClient({"gpu0": 64, "gpu1": 64, "ram": 64,
                               "frozen": 0})
    for id in IDS:
        c.register(id, padrao(id).to("cpu"), tier="ram")
        c.touch(id, peso=HEATS[id])
    return c


print("=" * 70)
print("FASE 10 PASSO 4 - JOURNAL DE MIGRACAO")
print("=" * 70)

limpa_journal()
antes0 = mem(0)
antes1 = mem(1)
print("\n[0] memoria das placas ANTES")
print("  cuda:0 (RTX 5060 Ti) = %d MB" % antes0)
print("  cuda:1 (RTX 3060)    = %d MB" % antes1)

# --------------------------------------------------------------------------
print("\n[A] execute() com sucesso: journal limpo")

client = novo_client()
shas_antes = {id: sha(client.tensores[id]) for id in IDS}

rel = client.execute(journal_path=JOURNAL_TMP)
print("  movidos: %s" % [(m["id"], m["de"], m["para"])
                          for m in rel["movidos"]])
print("  falhou:  %s" % rel["falhou"])
print("  nao_tentados: %s" % rel["nao_tentados"])

verifica("sem falhas", rel["falhou"] == [], "falhou=%s" % rel["falhou"])
verifica("sem nao_tentados", rel["nao_tentados"] == [],
         "nao_tentados=%s" % rel["nao_tentados"])
verifica("journal apagado apos sucesso",
         not os.path.exists(JOURNAL_TMP),
         "existe=%s" % os.path.exists(JOURNAL_TMP))

for id in IDS:
    verifica("%s SHA preservado" % id,
             sha(client.tensores[id]) == shas_antes[id],
             "sha=%s..." % sha(client.tensores[id])[:16])

devices_depois = {id: dev(client.tensores[id]) for id in IDS}
print("  devices depois: %s" % devices_depois)

client.close()
torch.cuda.empty_cache()
fim0 = mem(0)
fim1 = mem(1)
verifica("cuda:0 volta a %d MB" % antes0, fim0 == antes0,
         "antes=%d fim=%d" % (antes0, fim0))
verifica("cuda:1 volta a %d MB" % antes1, fim1 == antes1,
         "antes=%d fim=%d" % (antes1, fim1))

# --------------------------------------------------------------------------
print("\n[B] execute() com falha a meio: journal mantido")

limpa_journal()
client = novo_client()
shas_b = {id: sha(client.tensores[id]) for id in IDS}

# Forca o primeiro bloco a falhar no migrate_tensor.
# Com quotas de 64 MB e 4 blocos de 2 MB o plan manda todos para
# gpu0; o executor ordena por ORDEM_DESTINO (todos gpu0=3) e depois
# por -heat, logo j-a (heat 10) e executado primeiro. Ao falhar na
# primeira chamada: 0 movidos, 1 falhado, 3 nao_tentados.
import umc_transport as _transport_orig

chamadas = [0]


def _migrate_falha_primeiro(tensor, destino):
    chamadas[0] += 1
    if chamadas[0] == 1:
        raise IOError("simulacao: checksum mismatch forcado")
    return _transport_orig.migrate_tensor(tensor, destino)


_migrate_orig = _transport_orig.migrate_tensor
_transport_orig.migrate_tensor = _migrate_falha_primeiro

try:
    rel = client.execute(journal_path=JOURNAL_TMP)
except Exception as exc:
    rel = None
    print("  excecao inesperada: %s" % exc)
finally:
    _transport_orig.migrate_tensor = _migrate_orig

print("  chamadas ao transport: %d" % chamadas[0])
print("  movidos: %s" % [(m["id"], m["de"], m["para"])
                          for m in (rel or {}).get("movidos", [])])
print("  falhou:  %s" % (rel or {}).get("falhou"))
print("  nao_tentados: %s" % (rel or {}).get("nao_tentados"))

verifica("journal existe apos falha", os.path.exists(JOURNAL_TMP),
         "existe=%s" % os.path.exists(JOURNAL_TMP))

if os.path.exists(JOURNAL_TMP):
    import json
    with open(JOURNAL_TMP, "r", encoding="utf-8") as f:
        j = json.load(f)
    print("  estado do journal: %r" % j.get("estado"))
    verifica("estado = falhou", j.get("estado") == "falhou",
             "estado=%r" % j.get("estado"))
    verifica("0 blocos movidos", len(j.get("movidos", [])) == 0,
             "movidos=%d" % len(j.get("movidos", [])))
    verifica("1 bloco falhado", len(j.get("falhados", [])) == 1,
             "falhados=%d" % len(j.get("falhados", [])))
    verifica("3 blocos nao_tentados",
             len(j.get("nao_tentados", [])) == 3,
             "nao_tentados=%s" % j.get("nao_tentados"))
    verifica("plano tem 4 entradas", len(j.get("plano", {})) == 4,
             "plano=%d" % len(j.get("plano", {})))
    verifica("tiers_anteriores tem 4 entradas",
             len(j.get("tiers_anteriores", {})) == 4,
             "tiers=%d" % len(j.get("tiers_anteriores", {})))
    verifica("checksums tem 4 entradas",
             len(j.get("checksums", {})) == 4,
             "sha=%d" % len(j.get("checksums", {})))
else:
    verifica("journal existe apos falha", False, "nao existe")
    verifica("estado = falhou", False, "sem ficheiro")
    verifica("0 blocos movidos", False, "sem ficheiro")
    verifica("1 bloco falhado", False, "sem ficheiro")
    verifica("3 blocos nao_tentados", False, "sem ficheiro")
    verifica("plano tem 4 entradas", False, "sem ficheiro")
    verifica("tiers_anteriores tem 4 entradas", False, "sem ficheiro")
    verifica("checksums tem 4 entradas", False, "sem ficheiro")

# SHAs preservados mesmo com falha
for id in IDS:
    verifica("%s SHA preservado (cenario B)" % id,
             sha(client.tensores[id]) == shas_b[id],
             "sha=%s..." % sha(client.tensores[id])[:16])

client.close()
torch.cuda.empty_cache()

# --------------------------------------------------------------------------
print("\n[C] arranque com journal pendente: reporta sem mover")

limpa_journal()
client = novo_client()
shas_c = {id: sha(client.tensores[id]) for id in IDS}

# Escreve um journal pendente manualmente (como se o processo
# anterior tivesse sido interrompido).
import json
import time
dados_pendentes = {
    "estado": "pendente",
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "plano": {"j-a": "gpu0", "j-b": "gpu0", "j-c": "gpu0", "j-d": "gpu0"},
    "tiers_anteriores": {id: "ram" for id in IDS},
    "checksums": {id: shas_c[id] for id in IDS},
    "movidos": [],
    "falhados": [],
    "nao_tentados": [],
}
with open(JOURNAL_TMP, "w", encoding="utf-8") as f:
    json.dump(dados_pendentes, f, indent=2)

report = client.reportar_journal(caminho=JOURNAL_TMP)
print("  report: %s" % report)

verifica("reportar_journal devolve dict", isinstance(report, dict),
         "tipo=%s" % type(report).__name__)
verifica("estado = pendente", report and report.get("estado") == "pendente",
         "estado=%r" % (report or {}).get("estado"))
verifica("n_blocos = 4", report and report.get("n_blocos") == 4,
         "n_blocos=%r" % (report or {}).get("n_blocos"))
verifica("timestamp_utc presente",
         report and report.get("timestamp_utc"),
         "ts=%r" % (report or {}).get("timestamp_utc"))

# Nada foi movido: todos ainda em cpu.
for id in IDS:
    verifica("%s ainda em cpu (arranque nao move)" % id,
             dev(client.tensores[id]) == "cpu",
             "device=%s" % dev(client.tensores[id]))

# pendente() confirma
verifica("umc_journal.pendente() = True",
         umc_journal.pendente(caminho=JOURNAL_TMP),
         "pendente=%r" % umc_journal.pendente(caminho=JOURNAL_TMP))

# limpar() apaga
umc_journal.limpar(caminho=JOURNAL_TMP)
verifica("limpar() apaga o ficheiro",
         not os.path.exists(JOURNAL_TMP),
         "existe=%s" % os.path.exists(JOURNAL_TMP))

for id in IDS:
    verifica("%s SHA preservado (cenario C)" % id,
             sha(client.tensores[id]) == shas_c[id],
             "sha=%s..." % sha(client.tensores[id])[:16])

client.close()
torch.cuda.empty_cache()

# --------------------------------------------------------------------------
print("\n[D] journal corrompido: reportado sem crash")

limpa_journal()
with open(JOURNAL_TMP, "w", encoding="utf-8") as f:
    f.write("{ esto_nao_e_json_valido <<<>>> }")

report = client.reportar_journal(caminho=JOURNAL_TMP)
print("  report: %s" % report)

verifica("reportar_journal nao crashed com ficheiro corrompido",
         report is not None,
         "report=%r" % report)
verifica("estado = corrompido",
         report and report.get("estado") == "corrompido",
         "estado=%r" % (report or {}).get("estado"))
verifica("campo erro presente",
         report and "erro" in report,
         "report=%r" % report)

verifica("umc_journal.pendente() = False (corrompido nao e pendente)",
         not umc_journal.pendente(caminho=JOURNAL_TMP),
         "pendente=%r" % umc_journal.pendente(caminho=JOURNAL_TMP))

limpa_journal()
verifica("journal limpo no final", not os.path.exists(JOURNAL_TMP),
         "existe=%s" % os.path.exists(JOURNAL_TMP))

# --------------------------------------------------------------------------
print("\n[alloc final]")
torch.cuda.empty_cache()
f0 = mem(0)
f1 = mem(1)
verifica("cuda:0 volta a %d MB" % antes0, f0 == antes0,
         "antes=%d fim=%d" % (antes0, f0))
verifica("cuda:1 volta a %d MB" % antes1, f1 == antes1,
         "antes=%d fim=%d" % (antes1, f1))

print("\n" + "=" * 70)
print("  verificacoes: %d  PASS: %d  FAIL: %d"
      % (_total, _total - len(_falhas), len(_falhas)))
if _falhas:
    print("  falhas: %s" % _falhas)
print("=" * 70)
print("JOURNAL PASS" if not _falhas else "JOURNAL FAIL")
sys.exit(0 if not _falhas else 1)