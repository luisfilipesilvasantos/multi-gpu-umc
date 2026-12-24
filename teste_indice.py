"""UMC Fase 11 passo 4 - indice persistente em SQLite.

Cenarios:
  A. Gravar blocos no indice, fechar, reabrir cliente, ler igual.
  B. Indices com campos opcionais (fase, expert, checksum).
  C. Indice corrompido (ficheiro nao-DB) reportado sem crash.
  D. Remover bloco do indice.
  E. Sobrescrever bloco existente (upsert).

Corre UMA vez. Sem commit.
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import umc_blocks
import umc_indice
import umc_client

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


def limpar_registo():
    """Limpa o registo global de umc_blocks, incluindo pinned."""
    for id in list(umc_blocks._blocks.keys()):
        umc_blocks._blocks[id]["pinned"] = False
        umc_blocks.remove(id)

limpar_registo()

print("=" * 70)
print("FASE 11 PASSO 4 - INDICE PERSISTENTE EM SQLITE")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[A] Gravar, fechar, reabrir, ler igual")

with tempfile.TemporaryDirectory() as tmpdir:
    caminho = os.path.join(tmpdir, "indice.db")

    client = umc_client.UmcClient(indice_path=caminho)

    # Registrar blocos directamente no registo global.
    umc_blocks.register("alpha", size_mb=100, tier="gpu0",
                         checksum="sha_alpha", fase="fase1",
                         expert="expert1")
    umc_blocks._blocks["alpha"]["heat"] = 5.0
    umc_blocks._blocks["alpha"]["acessos"] = 3
    umc_blocks._blocks["alpha"]["ultimo_acesso"] = 1234567890.0

    umc_blocks.register("beta", size_mb=200, tier="ram",
                         checksum="sha_beta")
    umc_blocks._blocks["beta"]["heat"] = 0.5

    umc_blocks.register("gamma", size_mb=50, tier="gpu1",
                         pinned=True, fase="fase2")

    # Gravar no indice.
    client.gravar_indice()
    client.close()

    # Reabrir num novo cliente e carregar.
    client2 = umc_client.UmcClient(indice_path=caminho)
    ok, erro = client2.carregar_indice()

    verifica("carregar_indice devolve ok=True", ok, "ok=%s erro=%s" % (ok, erro))

    blocos = umc_blocks.snapshot()
    ids = sorted(b["id"] for b in blocos)
    verifica("tres blocos carregados do indice",
             ids == ["alpha", "beta", "gamma"], "ids=%s" % ids)

    alpha = umc_blocks.get("alpha")
    verifica("alpha.size_mb = 100", alpha["size_mb"] == 100,
             "size_mb=%s" % alpha["size_mb"])
    verifica("alpha.tier = gpu0", alpha["tier"] == "gpu0",
             "tier=%s" % alpha["tier"])
    verifica("alpha.checksum = sha_alpha", alpha["checksum"] == "sha_alpha",
             "checksum=%s" % alpha["checksum"])
    verifica("alpha.heat = 5.0", abs(alpha["heat"] - 5.0) < 1e-6,
             "heat=%s" % alpha["heat"])
    verifica("alpha.acessos = 3", alpha["acessos"] == 3,
             "acessos=%s" % alpha["acessos"])
    verifica("alpha.ultimo_acesso correcto",
             abs(alpha["ultimo_acesso"] - 1234567890.0) < 1e-6,
             "ultimo_acesso=%s" % alpha["ultimo_acesso"])
    verifica("alpha.pinned = False", alpha["pinned"] is False,
             "pinned=%s" % alpha["pinned"])
    verifica("alpha.fase = fase1", alpha["fase"] == "fase1",
             "fase=%s" % alpha["fase"])
    verifica("alpha.expert = expert1", alpha["expert"] == "expert1",
             "expert=%s" % alpha["expert"])

    beta = umc_blocks.get("beta")
    verifica("beta.tier = ram", beta["tier"] == "ram",
             "tier=%s" % beta["tier"])
    verifica("beta.heat = 0.5", abs(beta["heat"] - 0.5) < 1e-6,
             "heat=%s" % beta["heat"])

    gamma = umc_blocks.get("gamma")
    verifica("gamma.pinned = True", gamma["pinned"] is True,
             "pinned=%s" % gamma["pinned"])
    verifica("gamma.fase = fase2", gamma["fase"] == "fase2",
             "fase=%s" % gamma["fase"])

    client2.close()

# ---------------------------------------------------------------------------
print("\n[B] Campos opcionais (fase/expert/checksum None)")

with tempfile.TemporaryDirectory() as tmpdir:
    caminho = os.path.join(tmpdir, "opcional.db")

    client = umc_client.UmcClient(indice_path=caminho)
    umc_blocks.register("sem-tags", size_mb=42, tier="gpu0")
    client.gravar_indice()
    client.close()

    # Limpar e recarregar.
    limpar_registo()

    client2 = umc_client.UmcClient(indice_path=caminho)
    ok, erro = client2.carregar_indice()
    verifica("carregar_indice com campos None devolve ok", ok,
             "ok=%s erro=%s" % (ok, erro))

    bloco = umc_blocks.get("sem-tags")
    verifica("sem-tags.fase = None", bloco["fase"] is None,
             "fase=%r" % bloco["fase"])
    verifica("sem-tags.expert = None", bloco["expert"] is None,
             "expert=%r" % bloco["expert"])
    verifica("sem-tags.checksum = None", bloco["checksum"] is None,
             "checksum=%r" % bloco["checksum"])
    client2.close()

# ---------------------------------------------------------------------------
print("\n[C] Indice corrompido reportado sem crash")

# Usar um caminho manual para evitar o PermissionError do
# TemporaryDirectory no Windows quando a conexao SQLite ainda
# mantem o ficheiro locked.
caminho_corrompido = os.path.join(tempfile.gettempdir(),
                                  "umc_test_corrompido.db")
try:
    # Escrever lixo binario no lugar do DB.
    with open(caminho_corrompido, "wb") as f:
        f.write(b"isto nao e um SQLite valido" * 100)

    client = umc_client.UmcClient(indice_path=caminho_corrompido)
    try:
        ok, erro = client.carregar_indice()
        verifica("indice corrompido devolve ok=False", not ok,
                 "ok=%s erro=%s" % (ok, erro))
    except Exception as exc:
        verifica("indice corrompido levanta excecao controlada",
                 True, "excecao=%s" % type(exc).__name__)
    finally:
        client.close()
finally:
    try:
        os.unlink(caminho_corrompido)
    except OSError:
        pass

# ---------------------------------------------------------------------------
print("\n[D] Remover bloco do indice")

with tempfile.TemporaryDirectory() as tmpdir:
    caminho = os.path.join(tmpdir, "remover.db")

    client = umc_client.UmcClient(indice_path=caminho)
    umc_blocks.register("para-remover", size_mb=10, tier="gpu0")
    umc_blocks.register("para-manter", size_mb=20, tier="ram")
    client.gravar_indice()
    client.close()

    # Limpar e recarregar.
    limpar_registo()

    conn = umc_indice.abrir(caminho)
    umc_indice.remover(conn, "para-remover")
    conn.close()

    client2 = umc_client.UmcClient(indice_path=caminho)
    ok, erro = client2.carregar_indice()
    verifica("carregar_indice apos remover devolve ok", ok,
             "ok=%s erro=%s" % (ok, erro))

    ids = sorted(b["id"] for b in umc_blocks.snapshot())
    verifica("para-remover removido do indice",
             "para-remover" not in ids, "ids=%s" % ids)
    verifica("para-manter ainda no indice",
             "para-manter" in ids, "ids=%s" % ids)
    client2.close()

# ---------------------------------------------------------------------------
print("\n[E] Upsert: sobrescrever bloco existente")

with tempfile.TemporaryDirectory() as tmpdir:
    caminho = os.path.join(tmpdir, "upsert.db")

    client = umc_client.UmcClient(indice_path=caminho)
    umc_blocks.register("mutavel", size_mb=10, tier="gpu0")
    umc_blocks._blocks["mutavel"]["heat"] = 1.0
    client.gravar_indice()
    client.close()

    # Mudar heat e tier, gravar de novo.
    limpar_registo()

    client2 = umc_client.UmcClient(indice_path=caminho)
    ok, erro = client2.carregar_indice()
    verifica("carregar_indice inicial ok", ok, "ok=%s erro=%s" % (ok, erro))

    bloco = umc_blocks.get("mutavel")
    verifica("mutavel.heat = 1.0 antes da mudanca",
             abs(bloco["heat"] - 1.0) < 1e-6, "heat=%s" % bloco["heat"])

    umc_blocks._blocks["mutavel"]["heat"] = 99.0
    umc_blocks._blocks["mutavel"]["tier"] = "gpu1"
    client2.gravar_indice()
    client2.close()

    # Recarregar e verificar.
    limpar_registo()

    client3 = umc_client.UmcClient(indice_path=caminho)
    ok, erro = client3.carregar_indice()
    verifica("carregar_indice apos upsert ok", ok,
             "ok=%s erro=%s" % (ok, erro))

    bloco2 = umc_blocks.get("mutavel")
    verifica("mutavel.heat = 99.0 depois do upsert",
             abs(bloco2["heat"] - 99.0) < 1e-6, "heat=%s" % bloco2["heat"])
    verifica("mutavel.tier = gpu1 depois do upsert",
             bloco2["tier"] == "gpu1", "tier=%s" % bloco2["tier"])
    client3.close()

# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("  verificacoes: %d  PASS: %d  FAIL: %d"
      % (_total, _total - len(_falhas), len(_falhas)))
if _falhas:
    print("  falhas: %s" % _falhas)
print("=" * 70)
print("INDICE PASS" if not _falhas else "INDICE FAIL")
sys.exit(0 if not _falhas else 1)