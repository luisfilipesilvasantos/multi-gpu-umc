"""UMC - teste do coordenador de pool (camada 2 do servico).

Sobe o servico em 127.0.0.1:8745 (se ja houver um a correr, aborta
sem lhe tocar) e verifica, com os numeros reais:

  POST /plan com um modelo sintetico de 40960 MB e blocos com heats
    distintos devolve gpu0=16384 e gpu1=12288 cheios, os restantes
    12288 MB em ram e overflow vazio;
  POST /plan invalido (size_mb=-1 e tier desconhecido) devolve 400
    nas duas, sem matar o servico;
  POST /report-placement + GET /placements faz round-trip exato do
    plano reportado;
  POST /execute-plan devolve 404 (proibido: o servico nunca move
    tensores de outra app);
  GET /health ainda responde no fim;
  POST /shutdown limpo e a porta 8745 deixa de responder.

Nada e instalado nem persistido em disco. Corre UMA vez.
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

RAIZ = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(RAIZ, "src")
PORTA = 8745
URL = "http://127.0.0.1:%d" % PORTA

_falhas = []
_passos = 0
_falhas_passos = 0


def verifica(nome, condicao, detalhe):
    global _passos, _falhas_passos
    _passos += 1
    if condicao:
        print("  [PASS] %-52s %s" % (nome, detalhe))
    else:
        _falhas.append(nome)
        _falhas_passos += 1
        print("  [FAIL] %-52s %s" % (nome, detalhe))


def http_json(caminho, metodo="GET", corpo=None, timeout=30):
    """Devolve (status, texto)."""
    dados = None
    if corpo is not None:
        dados = corpo.encode("utf-8")
    req = urllib.request.Request(URL + caminho, data=dados, method=metodo,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


def porta_aberta(timeout=3):
    try:
        s = socket.create_connection(("127.0.0.1", PORTA), timeout=timeout)
        s.close()
        return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Modelo sintetico: 40960 MB repartidos por blocos com heats distintos.
# Capacidades por tier: gpu0=16384, gpu1=12288, ram=32768, frozen=0.
#
# O algoritmo e first-fit por heat: o bloco mais quente vai para o tier
# mais quente com espaco livre suficiente. A ordem e:
#   t-01 8192 MB heat 9.5   -> gpu0 (livre 16384)
#   t-02 8192 MB heat 9.0   -> gpu0 (livre 16384-8192=8192 >= 8192)
#   t-03 8192 MB heat 8.5   -> gpu1 (livre 12288)
#   t-04 4096 MB heat 8.0   -> gpu1 (livre 12288-8192=4096 >= 4096)
#   t-05 6144 MB heat 7.5   -> ram  (gpu0 e gpu1 ja cheios)
#   t-06 3072 MB heat 7.0   -> ram
#   t-07 2048 MB heat 6.5   -> ram
#   t-08 1024 MB heat 0.5   -> ram
#
# Total: 40960 MB. gpu0 fica com 16384 MB (cheio), gpu1 com 12288 MB
# (cheio), ram com 12288 MB (resto), overflow vazio.
SIZE_TOTAL = 40960
CAPACIDADES = {"gpu0": 16384, "gpu1": 12288, "ram": 32768, "frozen": 0}

BLOCOS = [
    {"id": "t-01", "size_mb": 8192, "tier": "ram", "heat": 9.5},
    {"id": "t-02", "size_mb": 8192, "tier": "ram", "heat": 9.0},
    {"id": "t-03", "size_mb": 8192, "tier": "ram", "heat": 8.5},
    {"id": "t-04", "size_mb": 4096, "tier": "ram", "heat": 8.0},
    {"id": "t-05", "size_mb": 6144, "tier": "ram", "heat": 7.5},
    {"id": "t-06", "size_mb": 3072, "tier": "ram", "heat": 7.0},
    {"id": "t-07", "size_mb": 2048, "tier": "ram", "heat": 6.5},
    {"id": "t-08", "size_mb": 1024, "tier": "ram", "heat": 0.5},
]


# ---------------------------------------------------------------------------
print("=" * 70)
print("TESTE DO COORDENADOR - PLANO, REGISTRO E 404 EM /execute-plan")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[0] verificar se a porta 8745 ja esta ocupada")
if porta_aberta(timeout=3):
    print("  ERRO: ja existe um servico a correr em 127.0.0.1:%d." % PORTA)
    print("  Este teste aborta sem lhe tocar.")
    sys.exit(2)
print("  porta %d livre, a avancar" % PORTA)

proc = subprocess.Popen(
    [sys.executable, os.path.join(SRC, "umc_service.py")],
    cwd=RAIZ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    text=True, encoding="utf-8", errors="replace", bufsize=1)

pronto = False
deadline = time.time() + 120
while time.time() < deadline:
    try:
        http_json("/health", timeout=5)
        pronto = True
        break
    except Exception:
        time.sleep(2)

if not pronto:
    print("  ERRO: servico nao respondeu em 120s")
    proc.terminate()
    proc.wait(timeout=10)
    sys.exit(2)
print("  servico pronto")


try:
    # ---------------------------------------------------------------------------
    print("\n[1] POST /plan com o modelo sintetico de %d MB" % SIZE_TOTAL)
    corpo = json.dumps({"blocos": BLOCOS, "capacidades": CAPACIDADES})
    status, texto = http_json("/plan", "POST", corpo)
    print("  HTTP %d" % status)
    verifica("POST /plan devolve 200", status == 200, "HTTP %d" % status)

    dados = json.loads(texto)
    plano = dados.get("plano", {})
    overflow = dados.get("overflow", [])
    totais = dados.get("totais", {})
    print("  plano:    %s" % plano)
    print("  overflow: %s" % overflow)

    esperado_plano = {
        "t-01": "gpu0",
        "t-02": "gpu0",
        "t-03": "gpu1",
        "t-04": "gpu1",
        "t-05": "ram",
        "t-06": "ram",
        "t-07": "ram",
        "t-08": "ram",
    }
    verifica("plano igual ao esperado", plano == esperado_plano,
             "esperado=%s real=%s" % (esperado_plano, plano))
    verifica("overflow vazio", overflow == [], "overflow=%s" % overflow)

    usado_gpu0 = totais.get("gpu0", {}).get("usado_mb", -1)
    usado_gpu1 = totais.get("gpu1", {}).get("usado_mb", -1)
    usado_ram = totais.get("ram", {}).get("usado_mb", -1)
    verifica("gpu0 usado = 16384 MB (cheio)", usado_gpu0 == 16384,
             "usado=%r MB (esperado 16384)" % usado_gpu0)
    verifica("gpu1 usado = 12288 MB (cheio)", usado_gpu1 == 12288,
             "usado=%r MB (esperado 12288)" % usado_gpu1)
    verifica("ram usado = 12288 MB (resto)", usado_ram == 12288,
             "usado=%r MB (esperado 12288)" % usado_ram)
    soma = usado_gpu0 + usado_gpu1 + usado_ram
    verifica("soma dos tiers usada = %d MB" % SIZE_TOTAL,
             soma == SIZE_TOTAL, "soma=%r MB" % soma)
    verifica("n_blocos = 8", dados.get("n_blocos") == 8,
             "n_blocos=%r" % dados.get("n_blocos"))

    # ---------------------------------------------------------------------------
    print("\n[2] POST /plan invalido: size_mb=-1 e tier desconhecido")

    status, texto = http_json("/plan", "POST", json.dumps(
        {"blocos": [{"id": "x", "size_mb": -1, "tier": "ram",
                     "heat": 1.0}], "capacidades": CAPACIDADES}))
    verifica("/plan size_mb=-1 devolve 400", status == 400,
             "HTTP %d corpo=%s" % (status, texto[:80]))

    status, texto = http_json("/plan", "POST", json.dumps(
        {"blocos": [{"id": "x", "size_mb": 100, "tier": "desconhecido",
                     "heat": 1.0}], "capacidades": CAPACIDADES}))
    verifica("/plan tier desconhecido devolve 400", status == 400,
             "HTTP %d corpo=%s" % (status, texto[:80]))

    status, texto = http_json("/health")
    verifica("/health a seguir ainda responde 200 (servico intacto)",
             status == 200, "HTTP %d" % status)

    # ---------------------------------------------------------------------------
    print("\n[3] POST /report-placement + GET /placements: round-trip exato")
    app = "app-teste"
    plano_report = {"t-01": "gpu0", "t-02": "gpu1", "t-03": "ram"}

    status, texto = http_json("/report-placement", "POST", json.dumps(
        {"app": app, "plano": plano_report}))
    verifica("/report-placement devolve 200", status == 200,
             "HTTP %d corpo=%s" % (status, texto[:80]))

    status, texto = http_json("/placements")
    verifica("GET /placements devolve 200", status == 200,
             "HTTP %d corpo=%s" % (status, texto[:80]))
    dados = json.loads(texto)
    placements = dados.get("placements", {})
    registo = placements.get(app)
    print("  registo de %s: %s" % (app, registo))

    verifica("GET /placements traz a app reportada", registo is not None,
             "placements=%s" % list(placements.keys()))
    if registo is not None:
        verifica("round-trip exato: plano igual ao enviado",
                 registo.get("plano") == plano_report,
                 "esperado=%s real=%s" % (plano_report, registo.get("plano")))
        verifica("round-trip exato: n_blocos igual",
                 registo.get("n_blocos") == len(plano_report),
                 "esperado=%d real=%r" % (len(plano_report),
                                           registo.get("n_blocos")))
        ts = registo.get("reportado_utc", "")
        verifica("timestamp UTC presente com formato ISO 8601",
                 isinstance(ts, str) and len(ts) == 20 and ts.endswith("Z"),
                 "reportado_utc=%r" % ts)

    # ---------------------------------------------------------------------------
    print("\n[4] POST /execute-plan devolve 404 (proibido)")
    status, texto = http_json("/execute-plan", "POST",
                              '{"plano": {"t-01": "gpu0"}}')
    verifica("/execute-plan devolve 404", status == 404,
             "HTTP %d corpo=%s" % (status, texto[:80]))

    # ---------------------------------------------------------------------------
    print("\n[5] POST /shutdown e porta fechada")
    status, texto = http_json("/health")
    verifica("/health ainda responde 200 antes do shutdown", status == 200,
             "HTTP %d" % status)

    status, texto = http_json("/shutdown", "POST", "{}")
    verifica("POST /shutdown devolve 200", status == 200,
             "HTTP %d corpo=%s" % (status, texto[:60]))

    try:
        codigo = proc.wait(timeout=30)
        proc_saiu = True
    except subprocess.TimeoutExpired:
        proc_saiu = False
        proc.kill()
        proc.wait(timeout=10)
    print("  codigo de saida do processo: %s" % codigo)
    verifica("processo do servico terminou sozinho",
             proc_saiu and codigo == 0,
             "terminou=%s codigo=%s" % (proc_saiu, codigo))

    porta_livre = True
    for _ in range(5):
        if not porta_aberta(timeout=3):
            break
        time.sleep(1)
        porta_livre = False
    verifica("porta 8745 deixou de responder", porta_livre,
             "aberta=%s" % porta_livre)

finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

print("\n" + "=" * 70)
print("verificacoes: %d  PASS: %d  FAIL: %d"
      % (_passos, _passos - _falhas_passos, _falhas_passos))
if _falhas:
    print("falhas: %s" % _falhas)
print("=" * 70)
print("COORDENADOR PASS" if not _falhas else "COORDENADOR FAIL")
sys.exit(0 if not _falhas else 1)