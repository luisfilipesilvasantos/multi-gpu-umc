"""UMC Fase 10 passo 3 - o cliente aplica um perfil declarativo.

Arranca src/umc_service.py na porta 8745 e fala com o UmcClient de
verdade, com quatro tensores uint8 reais de 16 MiB e SHA distintos.

Quotas apertadas de proposito: gpu0=16 MB, gpu1=16 MB, ram=16 MB.
Com quatro blocos de 16 MB e first-fit, o plan() so cabe com um
bloco por tier; os mais frios vao para ram e o restante para
frozen. Isso prova que as quotas do perfil, e nao as nominais, e o
que decide a colocacao.

Depois verifica frio-primeiro, SHA preservados, alloc 0->0 e o
caminho de falha limpo com o servico parado. Corre UMA vez.
"""

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import torch

RAIZ = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(RAIZ, "src")
sys.path.insert(0, SRC)

import umc_client
import umc_blocks

HOST = "127.0.0.1"
PORT = 8745
URL = "http://%s:%d" % (HOST, PORT)
WAIT_S = 120

SIZE_MIB = 16
SIZE_BYTES = SIZE_MIB * 1024 * 1024

IDS = ["b-quente", "b-morno", "b-frio", "b-frio2"]
HEATS = {"b-quente": 10.0, "b-morno": 6.0, "b-frio": 2.0, "b-frio2": 0.0}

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
    url = URL + caminho
    dados = json.dumps(corpo).encode("utf-8") if corpo is not None else None
    pedido = urllib.request.Request(url, data=dados, method=metodo)
    pedido.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(pedido, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")[:80]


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


def padrao(id):
    """Padrao deterministico por id inteiro, sem hash() do Python
    (que muda entre corridas)."""
    offset = sum(id.encode())
    base = torch.full((4096,), float(offset % 256), dtype=torch.uint8)
    return base.repeat(SIZE_BYTES // 4096)


def sha(t):
    return hashlib.sha256(t.contiguous().view(
        torch.uint8).cpu().numpy().tobytes()).hexdigest()


def dev(t):
    if t.device.type == "cuda":
        return "cuda:%d" % t.device.index
    return t.device.type


def mem(idx):
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(idx) // (1024 * 1024)


print("=" * 70)
print("FASE 10 PASSO 3 - CLIENTE APLICA PERFIL DO SERVICO")
print("=" * 70)

print("\n[0] porta %d e memoria das placas ANTES" % PORT)
if not porta_livre():
    print("  porta ocupada: abortar")
    sys.exit(2)
print("  porta 8745 livre")

antes0 = mem(0)
antes1 = mem(1)
print("  cuda:0 (RTX 5060 Ti) = %d MB" % antes0)
print("  cuda:1 (RTX 3060)    = %d MB" % antes1)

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

    # -----------------------------------------------------------------
    print("\n[1] cliente e registos dos 4 tensores de 16 MiB")

    for id in IDS:
        try:
            umc_blocks.remove(id)
        except KeyError:
            pass

    client = umc_client.UmcClient()
    print("  capacidades por omissao: %s" % client.capacidades)
    verifica("perfil_ativo comeca None", client.perfil_ativo is None,
             "perfil_ativo=%r" % client.perfil_ativo)

    for id in IDS:
        client.register(id, padrao(id).to("cpu"), tier="ram")
        client.touch(id, peso=HEATS[id])

    for id in IDS:
        b = umc_blocks.get(id)
        print("  %-12s %d MB heat=%.1f tier=%s"
              % (id, b["size_mb"], b["heat"], b["tier"]))
    verifica("4 blocos registados de 16 MB",
             all(umc_blocks.get(id)["size_mb"] == SIZE_MIB for id in IDS),
             "sizes=%s" % [umc_blocks.get(id)["size_mb"] for id in IDS])

    shas_antes = {id: sha(client.tensores[id]) for id in IDS}
    verifica("4 SHA-256 iniciais todos distintos",
             len(set(shas_antes.values())) == 4,
             "distintos=%d de %d" % (len(set(shas_antes.values())),
                                     len(shas_antes)))

    devices_antes = {id: dev(client.tensores[id]) for id in IDS}
    print("  devices antes: %s" % devices_antes)

    # -----------------------------------------------------------------
    print("\n[2] aplicar_perfil() com quotas apertadas")

    perfil = {
        "quotas_mb": {"gpu0": 16, "gpu1": 16, "ram": 16},
        "prioridade": "normal",
        "scheduler": "best-effort",
    }
    cap_anteriores = dict(client.capacidades)

    try:
        r = client.aplicar_perfil("apertado", perfil, url=URL)
        ok = True
        erro = None
    except ValueError as exc:
        ok = False
        erro = str(exc)
        r = None
    verifica("aplicar_perfil() nao levantou excecao", ok,
             erro or "ok")
    if r:
        print("  devolvido: %s" % r)
        print("  orcamento_mb: %r" % r["orcamento_mb"])
    verifica("orcamento = 48 MB (16+16+16)",
             r and r["orcamento_mb"] == 48,
             "orcamento=%r" % (r or {}).get("orcamento_mb"))
    verifica("capacidades do client trocaram para as quotas do perfil",
             client.capacidades == {"gpu0": 16, "gpu1": 16, "ram": 16,
                                    "frozen": 0},
             "capacidades=%s" % client.capacidades)
    verifica("capacidades actuais nao incluem os nominais 16384/12288",
             16384 not in client.capacidades.values()
             and 12288 not in client.capacidades.values(),
             "capacidades=%s" % client.capacidades)
    verifica("capacidades anteriores (antes de aplicar) eram as nominais",
             cap_anteriores.get("ram") == 32768 and
             cap_anteriores.get("gpu0") == 16384,
             "antes=%s" % cap_anteriores)

    # -----------------------------------------------------------------
    print("\n[3] plan() respeita as quotas do perfil")

    plano = client.plan()
    print("  plano:     %s" % plano["plano"])
    print("  overflow:  %s" % plano["overflow"])

    usos = {}
    for id, tier in plano["plano"].items():
        usos[tier] = usos.get(tier, 0) + SIZE_MIB
    viola = {t: v for t, v in usos.items()
            if t != "frozen" and v > client.capacidades.get(t, 0)}
    verifica("nenhum tier excede a quota do perfil (frozen excluido)",
             not viola, "usos=%s quotas=%s" % (usos, client.capacidades))
    verifica("1 bloco para frozen por falta de lugar",
             plano["overflow"] != [], "overflow=%s" % plano["overflow"])
    print("  gpu0=%d MB de 16, gpu1=%d MB de 16, ram=%d MB de 16"
          % (usos.get("gpu0", 0), usos.get("gpu1", 0), usos.get("ram", 0)))

    # -----------------------------------------------------------------
    print("\n[4] execute() com frozen no plano: recusa limpo")

    # Com quotas de 16 MB e 4 blocos de 16 MB o plan() manda o mais
    # frio para frozen. O executor recusa frozen antes de mover
    # qualquer coisa e levanta ValueError.
    try:
        client.execute()
        levantou = False
        erro_exec = None
    except ValueError as exc:
        levantou = True
        erro_exec = str(exc)
    verifica("execute() levantou ValueError por frozen", levantou,
             erro_exec or "nao levantou")
    if levantou:
        print("  mensagem: %s" % erro_exec[:100])
    verifica("a mensagem refere frozen",
             levantou and "frozen" in (erro_exec or ""),
             "msg=%r" % ((erro_exec or "")[:80]))
    for id in IDS:
        verifica("%s ainda em cpu (execute nao moveu nada)" % id,
                 dev(client.tensores[id]) == "cpu",
                 "device=%s" % dev(client.tensores[id]))

    # -----------------------------------------------------------------
    print("\n[4b] execute() com quotas generosas: frio-primeiro real")

    perfil_amplo = {"quotas_mb": {"gpu0": 512, "gpu1": 512, "ram": 512},
                    "prioridade": "normal", "scheduler": "best-effort"}
    r2 = client.aplicar_perfil("amplo", perfil_amplo, url=URL)
    verifica("aplicar_perfil(amplo) ok", r2 is not None,
             "orcamento_mb=%r" % (r2 or {}).get("orcamento_mb"))

    plano2 = client.plan()
    print("  plano amplo: %s" % plano2["plano"])
    print("  overflow:    %s" % plano2["overflow"])
    verifica("plano amplo sem overflow", plano2["overflow"] == [],
             "overflow=%s" % plano2["overflow"])

    rel = client.execute()
    print("  movidos:      %s" % [(m["id"], m["de"], m["para"])
                                   for m in rel["movidos"]])
    print("  falhou:       %s" % rel["falhou"])
    print("  nao_tentados: %s" % rel["nao_tentados"])

    verifica("sem falhas", rel["falhou"] == [], "falhou=%s" % rel["falhou"])
    verifica("sem nao_tentados", rel["nao_tentados"] == [],
             "nao_tentados=%s" % rel["nao_tentados"])

    ORDEM = ["frozen", "ram", "gpu1", "gpu0"]
    destinos = [m["para"] for m in rel["movidos"]]
    verifica("movidos vem primeiro do mais frio para o mais quente",
             destinos == sorted(destinos, key=lambda p: ORDEM.index(p)),
             "destinos=%s ordem_esperada=%s" % (destinos, ORDEM))

    devices_depois = {id: dev(client.tensores[id]) for id in IDS}
    print("  devices depois: %s" % devices_depois)

    # -----------------------------------------------------------------
    print("\n[5] SHA preservados em todos os blocos")

    for id in IDS:
        antes = shas_antes[id]
        depois = sha(client.tensores[id])
        verifica("%s checksum igual ao original" % id, antes == depois,
                 "antes=%s... depois=%s..." % (antes[:16], depois[:16]))

    # -----------------------------------------------------------------
    print("\n[6] close() e alloc 0->0")

    client.close()
    verifica("close() esvazia self.tensores", len(client.tensores) == 0,
             "n=%d" % len(client.tensores))
    torch.cuda.empty_cache()
    fim0 = mem(0)
    fim1 = mem(1)
    print("  cuda:0 ANTES=%d MB DEPOIS=%d MB" % (antes0, fim0))
    print("  cuda:1 ANTES=%d MB DEPOIS=%d MB" % (antes1, fim1))
    verifica("cuda:0 volta ao que estava", fim0 == antes0,
             "antes=%d MB fim=%d MB" % (antes0, fim0))
    verifica("cuda:1 volta ao que estava", fim1 == antes1,
             "antes=%d MB fim=%d MB" % (antes1, fim1))

    # -----------------------------------------------------------------
    print("\n[7] com o servico parado o aplicar falha limpo")

    http("POST", "/shutdown")
    for _ in range(60):
        if porta_livre():
            break
        time.sleep(0.5)
    verifica("porta %d fechou depois do shutdown" % PORT, porta_livre(),
             "livre=%s" % porta_livre())

    client2 = umc_client.UmcClient()
    cap_antes = dict(client2.capacidades)
    try:
        client2.aplicar_perfil("apertado", perfil, url=URL)
        levantou = False
    except ValueError as exc:
        levantou = True
        msg = str(exc)
    verifica("com servico parado levantou ValueError", levantou,
             msg if levantou else "nao levantou")
    if levantou:
        print("  mensagem: %s" % msg[:120])
    verifica("a mensagem diz que o servico esta indisponivel",
            levantou and "indisponivel" in (msg or ""),
            "msg=%r" % ((msg or "")[:80]))
    verifica("capacidades ficaram as de omissao",
             client2.capacidades == cap_antes,
             "antes=%s depois=%s" % (cap_antes, client2.capacidades))
    verifica("perfil_ativo continua None", client2.perfil_ativo is None,
             "perfil_ativo=%r" % client2.perfil_ativo)

    # Servico parado: verificar que nada foi movido
    client3 = umc_client.UmcClient({"gpu0": 16, "gpu1": 16, "ram": 16,
                                    "frozen": 0})
    client3.register("z-bloco", padrao("z-bloco").to("cpu"), tier="ram")
    dev_antes = dev(client3.tensores["z-bloco"])
    sha_antes = sha(client3.tensores["z-bloco"])
    try:
        client3.aplicar_perfil("apertado", perfil, url=URL)
    except ValueError:
        pass
    verifica("aplicar falhado nao moveu o tensor",
             dev(client3.tensores["z-bloco"]) == dev_antes,
             "antes=%s depois=%s" % (dev_antes, dev(
                 client3.tensores["z-bloco"])))
    verifica("aplicar falhado nao alterou o tensor",
             sha(client3.tensores["z-bloco"]) == sha_antes,
             "sha preservado")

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
print("APLICAR PERFIL PASS" if not _falhas else "APLICAR PERFIL FAIL")
sys.exit(0 if not _falhas else 1)