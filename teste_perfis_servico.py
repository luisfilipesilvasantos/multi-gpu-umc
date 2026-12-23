"""UMC Fase 10 passo 2 - teste dos endpoints de perfil no servico.

So stdlib. Levanta src/umc_service.py como subprocesso na porta
8745 e fala HTTP por urllib. Verifica apply, assert certo/errado,
validar sem aplicar nao mudar o ativo, invalido com 400 e o
servico intacto ate ao fim. Fecha a porta antes de sair.

Sem GPU e sem commit. Corre UMA vez.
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
HOST = "127.0.0.1"
PORT = 8745
BASE = "http://%s:%d" % (HOST, PORT)
WAIT_S = 120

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


def http(metodo, caminho, corpo=None):
    """Devolve (status, dict). Erros HTTP nao propagam: o status
    vem do propio servidor."""
    url = BASE + caminho
    dados = None
    if corpo is not None:
        dados = json.dumps(corpo).encode("utf-8")
    pedido = urllib.request.Request(url, data=dados, method=metodo)
    pedido.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(pedido, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        bruto = exc.read().decode("utf-8")
        try:
            return exc.code, json.loads(bruto)
        except ValueError:
            return exc.code, {"bruto": bruto}


def porta_livre():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    try:
        s.connect((HOST, PORT))
        return False
    except OSError:
        return True
    finally:
        s.close()


def espera_health():
    fim = time.time() + WAIT_S
    while time.time() < fim:
        try:
            status, corpo = http("GET", "/health")
            if status == 200:
                return corpo
        except Exception:
            pass
        time.sleep(0.5)
    return None


print("=" * 70)
print("FASE 10 PASSO 2 - SERVICO APPLY/ASSERT DE PERFIL")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[0] porta %d antes de comecar" % PORT)
if not porta_livre():
    print("  porta ocupada por outro processo: abortar")
    sys.exit(2)
print("  porta 8745 livre")

proc = subprocess.Popen(
    [sys.executable, os.path.join(SRC, "umc_service.py")],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    encoding="utf-8", errors="replace")

try:
    saude = espera_health()
    verifica("/health responde antes do teste", saude is not None,
             "saude=%s" % (saude.get("status") if saude else None))
    if saude is None:
        print("  servico nao subiu em %d s: abortar" % WAIT_S)
        sys.exit(2)
    print("  servico online, status=%r" % saude["status"])

    # -----------------------------------------------------------------
    print("\n[1] sem perfil aplicado no arranque")

    status, corpo = http("GET", "/perfil-ativo")
    verifica("GET /perfil-ativo devolve 200", status == 200,
             "status=%d" % status)
    verifica("perfil_ativo e None", corpo.get("perfil_ativo") is None,
             "perfil_ativo=%r" % corpo.get("perfil_ativo"))
    status, corpo = http("GET", "/assert-profile?nome=comfyui-video")
    verifica("assert sem ativo devolve 409", status == 409,
             "status=%d perfil_ativo=%r" % (status, corpo.get("perfil_ativo")))

    # -----------------------------------------------------------------
    print("\n[2] POST /validar-perfil valida sem aplicar")

    perfil = {
        "quotas_mb": {"gpu0": 14336, "gpu1": 8192, "ram": 16384},
        "prioridade": "alta",
        "scheduler": "fixed",
    }
    status, corpo = http("POST", "/validar-perfil",
                         {"nome": "comfyui-video", "perfil": perfil})
    verifica("validar-perfil devolve 200", status == 200, "status=%d" % status)
    verifica("aplicado=False na resposta", corpo.get("aplicado") is False,
             "aplicado=%r" % corpo.get("aplicado"))
    verifica("orcamento_total_mb = 38912",
             corpo.get("orcamento_total_mb") == 38912,
             "orcamento=%r (14336+8192+16384)" % corpo.get("orcamento_total_mb"))
    status, corpo2 = http("GET", "/perfil-ativo")
    verifica("validar nao mudou o perfil ativo",
             corpo2.get("perfil_ativo") is None,
             "perfil_ativo=%r" % corpo2.get("perfil_ativo"))
    status, corpo = http("GET", "/assert-profile?nome=comfyui-video")
    verifica("assert continua 409 depois de so validar", status == 409,
             "status=%d (validar deve ser inofensivo)" % status)

    # -----------------------------------------------------------------
    print("\n[3] POST /apply-profile aplica e devolve orcamento")

    status, corpo = http("POST", "/apply-profile",
                         {"nome": "comfyui-video", "perfil": perfil})
    verifica("apply-profile devolve 200", status == 200, "status=%d" % status)
    verifica("aplicado=True na resposta", corpo.get("aplicado") is True,
             "aplicado=%r" % corpo.get("aplicado"))
    verifica("capacidades devolvidas com os 4 tiers",
             sorted(corpo.get("capacidades", {})) == ["frozen", "gpu0",
                                                      "gpu1", "ram"],
             "tiers=%s" % sorted(corpo.get("capacidades", {})))
    verifica("frozen = 0 (so overflow declarado)",
             corpo.get("capacidades", {}).get("frozen") == 0,
             "frozen=%r" % corpo.get("capacidades", {}).get("frozen"))
    print("  orcamento: %s (total %d MB)"
          % (corpo.get("capacidades"), corpo.get("orcamento_total_mb")))
    # A resposta nunca deve dizer que alocou memoria. A palavra
    # "alocada" aparece mesmo, dentro da nota que a nega: por isso
    # a condicao e a negacao explicita, nao a ausencia da palavra.
    verifica("resposta nega alocacao de memoria",
             "nenhuma memoria foi alocada ou movida"
             in corpo.get("nota", ""),
             "nota=%r" % corpo.get("nota"))
    verifica("nota diz que nada foi movido",
             "movida" in corpo.get("nota", ""),
             "nota=%r" % corpo.get("nota"))

    status, corpo = http("GET", "/perfil-ativo")
    verifica("GET /perfil-ativo devolve o perfil aplicado",
             status == 200 and corpo.get("perfil_ativo", {}).get("nome")
             == "comfyui-video",
             "nome=%r" % (corpo.get("perfil_ativo") or {}).get("nome"))

    # -----------------------------------------------------------------
    print("\n[4] GET /assert-profile certo e errado")

    status, corpo = http("GET", "/assert-profile?nome=comfyui-video")
    verifica("assert com nome certo devolve 200", status == 200,
             "status=%d assert=%r" % (status, corpo.get("assert")))
    verifica("assert True na resposta", corpo.get("assert") is True,
             "assert=%r" % corpo.get("assert"))
    status, corpo = http("GET", "/assert-profile?nome=llm-35b")
    verifica("assert com nome errado devolve 409", status == 409,
             "status=%d perfil_ativo=%r"
             % (status, corpo.get("perfil_ativo")))
    status, corpo = http("GET", "/assert-profile")
    verifica("assert sem ?nome devolve 400", status == 400,
             "status=%d erro=%r" % (status, corpo.get("erro")))

    # -----------------------------------------------------------------
    print("\n[5] perfil invalido devolve 400 e o servico segue")

    status, corpo = http("POST", "/apply-profile",
                         {"nome": "mau", "perfil":
                          {"quotas_mb": {"gpu0": -1024},
                           "prioridade": "alta", "scheduler": "fixed"}})
    verifica("quota negativa devolve 400", status == 400,
             "status=%d erro=%r" % (status, corpo.get("erro")))
    status, corpo = http("POST", "/apply-profile",
                         {"nome": "mau", "perfil":
                          {"quotas_mb": {"tpu": 1024},
                           "prioridade": "normal", "scheduler": "fixed"}})
    verifica("tier desconhecido devolve 400", status == 400,
             "status=%d erro=%r" % (status, corpo.get("erro")))
    status, corpo = http("POST", "/apply-profile",
                         {"nome": "mau", "perfil":
                          {"quotas_mb": {"gpu0": 15361},
                           "prioridade": "normal", "scheduler": "best-effort"}})
    verifica("quota acima da util devolve 400", status == 400,
             "status=%d erro=%r" % (status, corpo.get("erro")))

    # O ativo sobrevive a tres pedidos invalidos.
    status, corpo = http("GET", "/assert-profile?nome=comfyui-video")
    verifica("ativo intocado apos 3 pedidos invalidos", status == 200,
             "status=%d perfil_ativo=%r" % (status, corpo.get("perfil_ativo")))
    status, corpo = http("GET", "/health")
    verifica("/health continua 200 depois dos invalidos", status == 200,
             "status=%d" % status)

    # -----------------------------------------------------------------
    print("\n[6] os endpoints antigos continuam a responder")

    status, corpo = http("GET", "/pools")
    verifica("GET /pools continua 200", status == 200,
             "pools=%s" % sorted(corpo.get("pools", {})))
    status, corpo = http("GET", "/placements")
    verifica("GET /placements continua 200", status == 200,
             "count=%r" % corpo.get("count"))
    status, corpo = http("POST", "/transport-test",
                         {"size_mib": 1, "destino": "gpu1"})
    print("  transport-test: status=%d %s" % (status, corpo.get("erro")
                                              or "ok"))
    status, corpo = http("GET", "/nao-existe")
    verifica("caminho desconhecido continua 404", status == 404,
             "status=%d" % status)

    # -----------------------------------------------------------------
    print("\n[7] shutdown e porta fechada")

    http("POST", "/shutdown")
    for _ in range(60):
        if porta_livre():
            break
        time.sleep(0.5)
    verifica("porta %d fecha depois do shutdown" % PORT, porta_livre(),
             "livre=%s" % porta_livre())
    try:
        http("GET", "/health")
        verifica("health ja nao responde", False, "ainda responde")
    except Exception:
        verifica("health ja nao responde", True, "ligacao recusada")

finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

print("\n" + "=" * 70)
print("  verificacoes: %d  PASS: %d  FAIL: %d"
      % (_total, _total - len(_falhas), len(_falhas)))
if _falhas:
    print("  falhas: %s" % _falhas)
print("=" * 70)
print("SERVICO PERFIS PASS" if not _falhas else "SERVICO PERFIS FAIL")
sys.exit(0 if not _falhas else 1)