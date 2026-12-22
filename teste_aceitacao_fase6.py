# Teste de aceitacao UMC Fase 6 - read-only, nada instalado.
# Arranca o servico uns segundos, prova pool/API/nvidia-smi/integridade,
# faz POST /shutdown e apaga o ficheiro temporario do teste.
# Correr de %USERPROFILE%\driver-umc:  python teste_aceitacao_fase6.py
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

BASE = "http://127.0.0.1:8745"
RAIZ = os.path.dirname(os.path.abspath(__file__))
falhas = []


def verificar(nome, condicao, detalhe=""):
    print(("PASS " if condicao else "FAIL ") + nome +
          ((" | " + detalhe) if detalhe else ""))
    if not condicao:
        falhas.append(nome)


def pedir(caminho, metodo="GET"):
    req = urllib.request.Request(BASE + caminho, method=metodo)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def servico_ja_corre():
    try:
        pedir("/health")
        return True
    except Exception:
        return False


if servico_ja_corre():
    print("ABORT: ja ha um servico em 127.0.0.1:8745. "
          "Nao lhe mexo; fecha-o tu e corre outra vez.")
    sys.exit(2)

proc = subprocess.Popen(
    [sys.executable, os.path.join(RAIZ, "src", "umc_service.py")],
    cwd=RAIZ)
try:
    saude = None
    for _ in range(50):
        if proc.poll() is not None:
            break
        try:
            saude = pedir("/health")
            break
        except Exception:
            time.sleep(0.2)
    verificar("health responde", saude is not None, str(saude))

    dados = pedir("/pools")
    pools = dados["pools"]
    esperado = {"gpu0": 16384, "gpu1": 12288, "ram": 32768}
    for nome, capacidade in esperado.items():
        p = pools[nome]
        verificar(
            "pool " + nome,
            p["capacity_mb"] == capacidade and p["available"]
            and 0 <= p["used_mb"] <= capacidade
            and p["free_mb"] == capacidade - p["used_mb"],
            "%s capacity=%s used=%s free=%s" % (
                p["label"], p["capacity_mb"], p["used_mb"], p["free_mb"]))
    verificar("total 60 GB", dados["total_capacity_mb"] == 61440,
              "total_capacity_mb=%s" % dados["total_capacity_mb"])
    usados = [pools[n]["used_mb"] for n in esperado]
    verificar("usados dos 3 pools diferentes", len(set(usados)) == 3,
              str(usados))

    saida = subprocess.check_output(
        ["nvidia-smi",
         "--query-gpu=index,name,memory.used,memory.total",
         "--format=csv,noheader,nounits"],
        text=True, timeout=30)
    smi = {}
    for linha in saida.strip().splitlines():
        partes = [x.strip() for x in linha.split(",")]
        smi[partes[1]] = (int(partes[2]), int(partes[3]))
        print("nvidia-smi " + linha.strip())
    for nome_pool, marca in (("gpu0", "5060"), ("gpu1", "3060")):
        nome_smi = [n for n in smi if marca in n]
        if not nome_smi:
            verificar("nvidia-smi tem " + marca, False)
            continue
        usado_smi = smi[nome_smi[0]][0]
        usado_pool = pools[nome_pool]["used_mb"]
        verificar(
            "used " + marca + " bate com nvidia-smi (tol. 2500 MB)",
            abs(usado_pool - usado_smi) <= 2500,
            "pool=%s nvidia-smi=%s" % (usado_pool, usado_smi))
finally:
    try:
        resposta = pedir("/shutdown", metodo="POST")
        print("POST /shutdown ->", resposta)
    except Exception as exc:
        print("POST /shutdown falhou:", exc)
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
        proc.wait(timeout=10)
    verificar("servico terminou", proc.poll() is not None,
              "exit=%s" % proc.poll())

sys.path.insert(0, os.path.join(RAIZ, "src"))
from umc_migration import migrate_and_report  # noqa: E402

bloco = os.urandom(4096)
destino = os.path.join(tempfile.mkdtemp(), "bloco_aceitacao.bin")
try:
    resultado = migrate_and_report(bloco, destino)
    with open(destino, "rb") as f:
        gravado = f.read()
    verificar(
        "migrate_and_report integridade",
        resultado["ok"] and resultado["erro"] is None
        and len(gravado) == 4096
        and hashlib.sha256(gravado).hexdigest() == resultado["checksum"]
        == hashlib.sha256(bloco).hexdigest(),
        "checksum=%s" % resultado["checksum"])
finally:
    if os.path.exists(destino):
        os.remove(destino)

print()
if falhas:
    print("ACEITACAO FASE 6: FAIL ->", ", ".join(falhas))
    sys.exit(1)
print("ACEITACAO FASE 6: PASS (pool 61440 MB, API, nvidia-smi, "
      "integridade). Nada instalado.")
