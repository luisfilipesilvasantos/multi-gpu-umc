#!/usr/bin/env python3
"""UMC Fase 8 - aceitacao. Corre o mini-cenario de blocos/strata, arranca
o servico e verifica pools, /transport-test, recusas, o ramo 409 e a
paragem limpa. Imprime PASS/FAIL por verificacao com os numeros reais."""

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

RAIZ = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(RAIZ, "src")
PORTA = 8745
URL = "http://127.0.0.1:%d" % PORTA

CAPACIDADES = {"gpu0": 16384, "gpu1": 12288, "ram": 32768}
TOTAL_ESPERADO = 61440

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


def http_json(caminho, metodo="GET", corpo=None, timeout=90):
    """Devolve (status, corpo ou texto de erro)."""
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
print("=" * 70)
print("FASE 8 - ACEITACAO")
print("=" * 70)

print("\n[1] blocos e strata (import direto do modulo)")
sys.path.insert(0, SRC)
try:
    import umc_blocks
    import umc_strata
    import_ok = True
except Exception as exc:
    import_ok = False
    print("  ERRO de import: %s" % exc)
verifica("umc_blocks e umc_strata importam", import_ok,
         "import ok" if import_ok else "ver linha acima")

if import_ok:
    for _id in ("blk-a", "blk-b", "blk-c", "blk-d"):
        try:
            umc_blocks.remove(_id)
        except KeyError:
            pass

    b1 = umc_blocks.register("blk-a", size_mb=8, tier="gpu0")
    verifica("register devolve dict com id/size_mb/tier",
              b1["id"] == "blk-a" and b1["size_mb"] == 8 and b1["tier"] == "gpu0",
              "id=%r size_mb=%r tier=%r" % (b1["id"], b1["size_mb"], b1["tier"]))
    umc_blocks.register("blk-b", size_mb=16, tier="ram")
    umc_blocks.register("blk-c", size_mb=4, tier="gpu1")
    umc_blocks.register("blk-d", size_mb=4096, tier="ram", pinned=True)

    umc_blocks.touch("blk-a", peso=2.0)
    bloco_a = umc_blocks.get("blk-a")
    verifica("touch acumula acessos e heat",
              bloco_a["acessos"] == 1 and abs(bloco_a["heat"] - 2.0) < 1e-9,
              "acessos=%d heat=%.4f" % (bloco_a["acessos"], bloco_a["heat"]))

    umc_blocks.touch("blk-b", peso=1.0)
    antes = umc_blocks.get("blk-b")["heat"]
    umc_blocks.decay(0.5)
    depois = umc_blocks.get("blk-b")["heat"]
    verifica("decay multiplica heat por fator",
              abs(antes - 1.0) < 1e-9 and abs(depois - 0.5) < 1e-9,
              "heat antes=%.4f depois=%.4f (fator 0.5)" % (antes, depois))

    snap = umc_blocks.snapshot()
    verifica("snapshot lista todos os blocos ordenados",
              len(snap) == 4 and [b["id"] for b in snap] == ["blk-a", "blk-b", "blk-c", "blk-d"],
              "n=%d ordem=%s" % (len(snap), [b["id"] for b in snap]))

    plano = umc_strata.plan_placement(snap, CAPACIDADES)
    verifica("plan_placement devolve plano/overflow/totais",
              isinstance(plano, dict) and set(plano) == {"plano", "overflow", "totais"},
              "chaves=%s" % sorted(plano))
    verifica("plan_placement preenche totais por tier",
              plano["totais"]["gpu0"]["capacidade_mb"] == 16384
              and plano["totais"]["ram"]["capacidade_mb"] == 32768,
              "gpu0 cap=%dMB ram cap=%dMB"
              % (plano["totais"]["gpu0"]["capacidade_mb"],
                 plano["totais"]["ram"]["capacidade_mb"]))
    print("  plano real: %s" % plano["plano"])
    print("  overflow:  %s" % plano["overflow"])

# ---------------------------------------------------------------------------
print("\n[2] servico + /pools")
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
print("  servico pronto em %s" % sys.executable)

try:
    status, corpo = http_json("/pools")
    verifica("GET /pools devolve 200", status == 200, "HTTP %d" % status)
    try:
        dados = json.loads(corpo)
    except Exception as exc:
        verifica("GET /pools devolve 200", False, "corpo nao e JSON: %s" % exc)
        dados = {}
    pools = dados.get("pools", {})
    total = dados.get("total_capacity_mb", -1)
except Exception as exc:
    pools = {}
    total = -1
    verifica("GET /pools devolve 200", False, "GET falhou: %s" % exc)

def cap(nome):
    try:
        return pools[nome]["capacity_mb"]
    except (KeyError, TypeError):
        return -1

verifica("capacidade gpu0 = 16384 MB", cap("gpu0") == 16384, "recebido %r MB" % cap("gpu0"))
verifica("capacidade gpu1 = 12288 MB", cap("gpu1") == 12288, "recebido %r MB" % cap("gpu1"))
verifica("capacidade ram = 32768 MB", cap("ram") == 32768, "recebido %r MB" % cap("ram"))

verifica("total_capacity_mb = 61440 MB", total == TOTAL_ESPERADO,
         "recebido %r MB (esperado %d)" % (total, TOTAL_ESPERADO))

livres = {n: pools.get(n, {}).get("free_mb", -9999) for n in ("gpu0", "gpu1", "ram")}
n_negativos = sum(1 for v in livres.values() if v < 0)
verifica("nenhum free_mb negativo", n_negativos == 0,
         "gpu0=%d gpu1=%d ram=%d (negativos=%d)" % (livres["gpu0"], livres["gpu1"], livres["ram"], n_negativos))

# ---------------------------------------------------------------------------
print("\n[3] /transport-test 16 MiB em gpu0 e gpu1")
print("  a medir o baseline de VRAM de cada gpu antes do primeiro transporte")


def alloc_gpu(idx):
    import torch
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(idx) // (1024 * 1024)


baseline_gpu0 = alloc_gpu(0)
baseline_gpu1 = alloc_gpu(1)
print("  baseline: gpu0(cuda:0)=%d MB  gpu1(cuda:1)=%d MB" % (baseline_gpu0, baseline_gpu1))

for destino, idx in (("gpu0", 0), ("gpu1", 1)):
    status, corpo = http_json("/transport-test", "POST",
                              '{"size_mib": 16, "destino": "%s"}' % destino)
    verifica("/transport-test %s devolve 200" % destino, status == 200,
              "HTTP %d corpo=%s" % (status, corpo[:120]))
    try:
        r = json.loads(corpo)
    except Exception:
        r = {}
    verifica("/transport-test %s checksum_ok=true" % destino,
              r.get("checksum_ok") is True, "checksum_ok=%r" % r.get("checksum_ok"))
    print("  %s: mib_s_ida=%s mib_s_volta=%s alloc_apos=%r"
          % (destino, r.get("mib_s_ida"), r.get("mib_s_volta"), r.get("alloc_apos")))

alloc_gpu(0)
alloc_gpu(1)
alloc0 = alloc_gpu(0)
alloc1 = alloc_gpu(1)
verifica("VRAM gpu0 de volta ao baseline",
         alloc0 == baseline_gpu0, "baseline=%d MB depois=%d MB" % (baseline_gpu0, alloc0))
verifica("VRAM gpu1 de volta ao baseline",
         alloc1 == baseline_gpu1, "baseline=%d MB depois=%d MB" % (baseline_gpu1, alloc1))

# ---------------------------------------------------------------------------
print("\n[4] recusa: size_mib 999")
status, corpo = http_json("/transport-test", "POST",
                          '{"size_mib": 999, "destino": "gpu0"}')
verifica("/transport-test size_mib=999 devolve 400", status == 400,
         "HTTP %d corpo=%s" % (status, corpo[:120]))

status_h, corpo_h = http_json("/health")
verifica("GET /health a seguir ainda responde 200",
         status_h == 200 and "running" in corpo_h, "HTTP %d %s" % (status_h, corpo_h[:80]))

# ---------------------------------------------------------------------------
print("\n[5] ramo 409 - duas POST /transport-test em paralelo")
print("  arranque sincronizado por threading.Barrier(2), size_mib=64")


def faz_post(rotulo, payload, caixa, barreira):
    barreira.wait()  # ambas as threads saem deste ponto ao mesmo tempo
    t0 = time.time()
    try:
        s, c = http_json("/transport-test", "POST", payload, timeout=90)
        caixa[rotulo] = (s, c, time.time() - t0)
    except Exception as exc:
        caixa[rotulo] = ("EXC", str(exc), time.time() - t0)


barreira = threading.Barrier(2)
caixa_a, caixa_b = {}, {}
t0 = time.time()
ta = threading.Thread(target=faz_post, args=("A", '{"size_mib": 64, "destino": "gpu0"}', caixa_a, barreira))
tb = threading.Thread(target=faz_post, args=("B", '{"size_mib": 64, "destino": "gpu1"}', caixa_b, barreira))
ta.start(); tb.start()
ta.join(timeout=100); tb.join(timeout=100)
duracao = time.time() - t0
print("  ambas as threads terminaram em %.2fs" % duracao)

for rotulo, caixa in (("A(64MiB->gpu0)", caixa_a), ("B(64MiB->gpu1)", caixa_b)):
    if rotulo[0] in caixa:
        s, c, dt = caixa[rotulo[0]]
        print("  %s -> HTTP %s em %.3fs  %s" % (rotulo[0], s, dt, c[:140]))
    else:
        print("  %s -> SEM RESPOSTA" % rotulo[0])

sa = caixa_a.get("A", (None, ""))[0]
sb = caixa_b.get("B", (None, ""))[0]
n200 = sum(1 for s in (sa, sb) if s == 200)
n409 = sum(1 for s in (sa, sb) if s == 409)
verifica("exactamente 1 das duas devolve 200", n200 == 1,
         "200=%d (A=%s B=%s)" % (n200, sa, sb))
verifica("exactamente 1 das duas devolve 409", n409 == 1,
         "409=%d (A=%s B=%s)" % (n409, sa, sb))

if n409:
    s, c, _ = [x for x in (caixa_a.get("A"), caixa_b.get("B")) if x and x[0] == 409][0]
    try:
        r = json.loads(c)
        verifica("o 409 traz ok=false e mensagem de transporte",
                  r.get("ok") is False and "transporte" in str(r.get("erro", "")).lower(),
                  "ok=%r erro=%r" % (r.get("ok"), r.get("erro")))
    except Exception:
        verifica("o 409 traz ok=false e mensagem de transporte", False, "corpo=%s" % c[:100])

if n200:
    s, c, _ = [x for x in (caixa_a.get("A"), caixa_b.get("B")) if x and x[0] == 200][0]
    try:
        r = json.loads(c)
    except Exception:
        r = {}
    verifica("a que passou traz checksum_ok=true",
              r.get("checksum_ok") is True, "checksum_ok=%r" % r.get("checksum_ok"))
else:
    print("  (nenhuma das duas passou, sem checksum para verificar)")

# ---------------------------------------------------------------------------
print("\n[6] paragem limpa")
status, corpo = http_json("/shutdown", "POST", "{}")
verifica("POST /shutdown devolve 200", status == 200, "HTTP %d %s" % (status, corpo[:60]))

try:
    codigo = proc.wait(timeout=30)
    proc_saiu = True
except subprocess.TimeoutExpired:
    proc_saiu = False
    proc.kill()
    proc.wait(timeout=10)
print("  codigo de saida do processo: %s" % codigo)
verifica("processo do servico terminou sozinho", proc_saiu and codigo == 0,
         "terminou=%s codigo=%s" % (proc_saiu, codigo))

porta_livre = True
for _ in range(5):
    if not porta_aberta(timeout=3):
        break
    time.sleep(1)
    porta_livre = False
verifica("porta 8745 deixou de responder", porta_livre,
         "aberta=%s" % porta_livre)

# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("verificacoes: %d  PASS: %d  FAIL: %d" % (_passos, _passos - _falhas_passos, _falhas_passos))
if _falhas:
    print("falhas: %s" % _falhas)
print("=" * 70)
print("FASE8 PASS" if not _falhas else "FASE8 FAIL")
sys.exit(0 if not _falhas else 1)