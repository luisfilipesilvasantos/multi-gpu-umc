#!/usr/bin/env python3
"""UMC Windows Service (user-mode).

GPU pools are matched to NVML device names and real VRAM capacity,
never to the position in the device list:
  RTX 5060 Ti → pool gpu0 (16 GB)
  RTX 3060    → pool gpu1 (12 GB)
RAM tier:     32 GB (system memory)

Exposes a localhost API for memory pool status and management.
Logs to umc_service.log in the directory set by UMC_LOG_DIR env var.
"""

import hashlib
import json
import logging
import os
import shutil
import sys
import threading
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

try:
    import torch
except ImportError:
    torch = None

try:
    import umc_transport
except ImportError:
    umc_transport = None

import umc_strata
import umc_perfis
from umc_blocks import TIERS

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
_raw_log = os.environ.get("UMC_LOG_DIR") or r"C:\ProgramData\UMC Virtual GPU\logs"
LOG_DIR = Path(_raw_log)
try:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    LOG_DIR = BASE_DIR / "logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "umc_service.log"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("umc_service")

# ---------------------------------------------------------------------------
# GPU pools — static configuration
# ---------------------------------------------------------------------------
POOLS = {
    "gpu0": {"device": None, "gpu_name": "RTX 5060 Ti", "capacity_mb": 16384, "label": "GPU0 VRAM (RTX 5060 Ti)"},
    "gpu1": {"device": None, "gpu_name": "RTX 3060", "capacity_mb": 12288, "label": "GPU1 VRAM (RTX 3060)"},
    "ram":  {"device": None, "capacity_mb": 32768, "label": "System RAM"},
}
TOTAL_CAPACITY_MB = sum(p["capacity_mb"] for p in POOLS.values())  # 61440 MB ≈ 60 GB


# ---------------------------------------------------------------------------
# NVML accounting
# ---------------------------------------------------------------------------
class NVMLMonitor:
    """Tracks GPU memory usage via pynvml. Falls back to zeros if unavailable."""

    def __init__(self):
        self._nvml = None
        self._handles = {}
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            log.info("NVML initialised — querying GPU info")
            count = pynvml.nvmlDeviceGetCount()
            for i in range(count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                gpu_name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(gpu_name, bytes):
                    gpu_name = gpu_name.decode("utf-8", "replace")
                for name, cfg in POOLS.items():
                    wanted = cfg.get("gpu_name")
                    if wanted and wanted in gpu_name:
                        if name in self._handles:
                            log.warning(
                                "  %s already bound; ignoring duplicate GPU: %s", name, gpu_name
                            )
                            continue
                        self._handles[name] = handle
                        log.info("  %s: %s", cfg["label"], gpu_name)
                        break
        except Exception as exc:
            log.warning("NVML not available: %s", exc)

    def snapshot(self) -> dict:
        """Return per-pool memory usage in MB."""
        result = {}
        if self._nvml is None:
            for name, cfg in POOLS.items():
                result[name] = {
                    "label": cfg["label"],
                    "capacity_mb": cfg["capacity_mb"],
                    "used_mb": 0,
                    "free_mb": cfg["capacity_mb"],
                    "available": False,
                }
            return result

        for name, cfg in POOLS.items():
            handle = self._handles.get(name)
            if handle is None:
                # RAM tier — read from psutil or os module
                used = self._read_ram_used()
                result[name] = {
                    "label": cfg["label"],
                    "capacity_mb": cfg["capacity_mb"],
                    "used_mb": used,
                    "free_mb": cfg["capacity_mb"] - used,
                    "available": True,
                }
            else:
                try:
                    mem = self._nvml.nvmlDeviceGetMemoryInfo(handle)
                    used = mem.used // (1024 * 1024)
                    result[name] = {
                        "label": cfg["label"],
                        "capacity_mb": cfg["capacity_mb"],
                        "used_mb": used,
                        "free_mb": cfg["capacity_mb"] - used,
                        "available": True,
                    }
                except Exception as exc:
                    result[name] = {
                        "label": cfg["label"],
                        "capacity_mb": cfg["capacity_mb"],
                        "used_mb": 0,
                        "free_mb": cfg["capacity_mb"],
                        "available": False,
                        "error": str(exc),
                    }
        return result

    def _read_ram_used(self) -> int:
        """Estimate host RAM usage in MB using psutil if available."""
        try:
            import psutil
            vm = psutil.virtual_memory()
            return int(vm.used // (1024 * 1024))
        except Exception:
            return 0


# ---------------------------------------------------------------------------
# HTTP API  (localhost only)
# ---------------------------------------------------------------------------
HOST = "127.0.0.1"
PORT = 8745  # UMC service port

_monitor = NVMLMonitor()
_state = {"status": "running", "started_at": time.time()}

# /transport-test: um transporte de cada vez.
_transport_lock = threading.Lock()
SIZE_MIB_MAX = 64
DESTINOS_TRANSPORTE = ("gpu0", "gpu1")

# ---------------------------------------------------------------------------
# Coordinator state (layers 2 and 3)
# ---------------------------------------------------------------------------
# This service coordinates the 60 GB pool across applications: it
# computes placement plans and keeps each app's last reported
# placement. It never moves another app's tensors — migration runs in
# the owning process through src/umc_client.py. That is why there is
# deliberately no POST /execute-plan here.
PLANS_MAX_BLOCOS = 10000
APP_MAX_LEN = 128

# Last report per app, guarded by _placements_lock because this is a
# ThreadingHTTPServer: several apps report at once. In memory only.
_placements = {}
_placements_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Declarative profiles (Fase 10 step 2)
# ---------------------------------------------------------------------------
# A profile is a per-tier budget the caller asks for, validated by
# src/umc_perfis.py against util capacity (nominal minus packing
# margin). Applying one only stores it in memory and echoes the budget
# back: no tensor, no migration, no allocation happens here. The
# numbers are an ORCAMENTO, never VRAM that was handed out.
perfil_ativo = None
_perfil_lock = threading.Lock()


def _alloc_apos(destino):
    """MB alocados no device CUDA de `destino`, depois de libertar
    referencias e empty_cache(). Serve para provar que nao ficou lixo."""
    idx = {"gpu0": 0, "gpu1": 1}.get(destino)
    if idx is None:
        return None
    if torch is None:
        return None
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(idx) // (1024 * 1024)


def _run_transport(size_mib, destino):
    """Gera tensor uint8 de size_mib MiB em cpu, leva a destino e
    volta a ram. Devolve o corpo JSON da resposta (sem 'ok')."""
    if torch is None or umc_transport is None:
        raise RuntimeError("transporte indisponivel sem torch no manager; usa cliente/executor")
    tensor = torch.zeros(size_mib * 1024 * 1024, dtype=torch.uint8)
    baseline = _alloc_apos(destino)

    tensor_destino, rel_ida = umc_transport.migrate_tensor(tensor, destino)
    del tensor

    tensor_volta, rel_volta = umc_transport.migrate_tensor(
        tensor_destino, "ram")
    del tensor_destino, tensor_volta

    return {
        "size_mib": size_mib,
        "destino": destino,
        "mib_s_ida": rel_ida["mib_s"],
        "mib_s_volta": rel_volta["mib_s"],
        "checksum_ok": bool(rel_ida["ok"] and rel_volta["ok"]),
        "alloc_apos": _alloc_apos(destino),
        "alloc_apos_baseline": baseline,
    }


def _validar_bloco(item, indice):
    """Valida um bloco de /plan. Devolve (bloco_limpo, None) ou
    (None, mensagem)."""
    if not isinstance(item, dict):
        return None, "bloco[%d] tem de ser objeto" % indice

    id_ = item.get("id")
    if not isinstance(id_, str) or not 1 <= len(id_) <= APP_MAX_LEN:
        return None, ("bloco[%d].id tem de ser texto de 1 a %d caracteres, "
                      "recebido %r" % (indice, APP_MAX_LEN, id_))

    size = item.get("size_mb")
    if isinstance(size, bool) or not isinstance(size, (int, float)):
        return None, "bloco[%d].size_mb tem de ser numero, recebido %r" % (
            indice, size)
    if size <= 0:
        return None, "bloco[%d].size_mb tem de ser > 0, recebido %r" % (
            indice, size)

    tier = item.get("tier")
    if tier not in TIERS:
        return None, "bloco[%d].tier tem de ser %s, recebido %r" % (
            indice, TIERS, tier)

    heat = item.get("heat", 0)
    if isinstance(heat, bool) or not isinstance(heat, (int, float)):
        return None, "bloco[%d].heat tem de ser numero, recebido %r" % (
            indice, heat)
    if heat < 0:
        return None, "bloco[%d].heat tem de ser >= 0, recebido %r" % (
            indice, heat)

    pinned = item.get("pinned", False)
    if not isinstance(pinned, bool):
        return None, "bloco[%d].pinned tem de ser booleano, recebido %r" % (
            indice, pinned)

    return {"id": id_, "size_mb": int(size), "tier": tier,
            "heat": float(heat), "pinned": pinned}, None


def _validar_capacidades(cap):
    """Valida o dict opcional de capacidades. Devolve (dict ou None,
    None) ou (None, mensagem)."""
    if cap is None:
        return None, None
    if not isinstance(cap, dict):
        return None, "capacidades tem de ser objeto ou ausente"
    limpo = {}
    for tier, valor in cap.items():
        if tier not in TIERS:
            return None, ("capacidades tem chave de tier desconhecida: %r "
                          "(validos: %s)" % (tier, TIERS))
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            return None, "capacidades[%r] tem de ser numero, recebido %r" % (
                tier, valor)
        if valor < 0:
            return None, "capacidades[%r] tem de ser >= 0, recebido %r" % (
                tier, valor)
        limpo[tier] = valor
    return limpo, None


def _ler_corpo(handler):
    """Le e decodifica o corpo de um POST. Devolve (objeto, None) ou
    (None, mensagem) se for JSON invalido ou nao for objeto."""
    n = int(handler.headers.get("Content-Length") or 0)
    bruto = handler.rfile.read(n) if n > 0 else b""
    try:
        corpo = json.loads(bruto.decode("utf-8"))
    except Exception as exc:
        return None, "JSON invalido: %s" % exc
    if not isinstance(corpo, dict):
        return None, "corpo tem de ser objeto"
    return corpo, None


class APIHandler(BaseHTTPRequestHandler):
    """Minimal localhost REST API."""

    def log_message(self, fmt, *args):
        log.debug("HTTP  " + fmt, *args)

    def _send(self, code: int, body: dict):
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        path = urlparse(self.path).path

        if path == "/health":
            self._send(200, {"status": _state["status"], "uptime_s": round(time.time() - _state["started_at"], 1)})

        elif path == "/pools":
            snap = _monitor.snapshot()
            self._send(200, {
                "pools": snap,
                "total_capacity_mb": TOTAL_CAPACITY_MB,
            })

        elif path == "/placements":
            with _placements_lock:
                copia = {app: dict(r) for app, r in _placements.items()}
            self._send(200, {"ok": True, "count": len(copia),
                             "placements": copia})

        elif path == "/perfil-ativo":
            self._perfil_ativo()

        elif path == "/assert-profile":
            self._assert_profile(parse_qs(urlparse(self.path).query))

        elif path == "/status":
            snap = _monitor.snapshot()
            free_total = sum(p["free_mb"] for p in snap.values())
            self._send(200, {
                "status": _state["status"],
                "uptime_s": round(time.time() - _state["started_at"], 1),
                "free_mb_total": free_total,
                "capacity_mb_total": TOTAL_CAPACITY_MB,
                "pools": snap,
            })

        else:
            self._send(404, {"error": "not found", "path": path})

    def do_POST(self):
        path = urlparse(self.path).path

        if path == "/shutdown":
            threading.Thread(target=self.server.shutdown).start()
            self._send(200, {"status": "shutting_down"})

        elif path == "/transport-test":
            self._transport_test()

        elif path == "/plan":
            self._plan()

        elif path == "/report-placement":
            self._report_placement()

        elif path == "/apply-profile":
            self._apply_profile()

        elif path == "/validar-perfil":
            self._validar_perfil()

        else:
            self._send(404, {"error": "not found", "path": path})

    def _transport_test(self):
        """Valida o corpo, corre um ida-e-volta pelo transport e devolve
        os numeros. Recusa entrada invalida com 400 sem matar o servidor."""
        n = int(self.headers.get("Content-Length") or 0)
        bruto = self.rfile.read(n) if n > 0 else b""
        try:
            corpo = json.loads(bruto.decode("utf-8"))
        except Exception as exc:
            log.error("/transport-test: JSON invalido: %s", exc)
            self._send(400, {"ok": False, "erro": "JSON invalido: %s" % exc})
            return

        if not isinstance(corpo, dict):
            log.error("/transport-test: corpo nao e objeto JSON")
            self._send(400, {"ok": False, "erro": "corpo tem de ser objeto"})
            return

        size_mib = corpo.get("size_mib")
        if not isinstance(size_mib, int) or isinstance(size_mib, bool):
            log.error("/transport-test: size_mib invalido: %r", size_mib)
            self._send(400, {"ok": False, "erro":
                             "size_mib tem de ser inteiro de 1 a %d" % SIZE_MIB_MAX})
            return
        if not 1 <= size_mib <= SIZE_MIB_MAX:
            log.error("/transport-test: size_mib fora do intervalo: %d", size_mib)
            self._send(400, {"ok": False, "erro":
                             "size_mib tem de ser 1 a %d, recebido %d" % (SIZE_MIB_MAX, size_mib)})
            return

        destino = corpo.get("destino")
        if destino not in DESTINOS_TRANSPORTE:
            log.error("/transport-test: destino invalido: %r", destino)
            self._send(400, {"ok": False, "erro":
                             "destino tem de ser %s, recebido %r"
                             % (DESTINOS_TRANSPORTE, destino)})
            return

        if not _transport_lock.acquire(blocking=False):
            log.error("/transport-test: transporte em curso")
            self._send(409, {"ok": False, "erro": "transporte em curso"})
            return

        try:
            resposta = _run_transport(size_mib, destino)
            resposta["ok"] = True
            self._send(200, resposta)
        except Exception as exc:
            log.error("/transport-test: falha %s->%s size=%dMB: %s",
                      destino, destino, size_mib, exc)
            self._send(400, {"ok": False, "erro": str(exc)})
        finally:
            _transport_lock.release()

    def _plan(self):
        """POST /plan: plano Strata sem executar migracao nenhuma.

        So o coordenador (camada 2): recebe a lista de blocos e as
        capacidades, valida tudo e devolve o plano de
        umc_strata.plan_placement. Nao aceita tensores nem caminhos
        de ficheiros: quem move e o processo dono dos tensores,
        atraves de src/umc_client.py, nunca este servico."""
        corpo, erro = _ler_corpo(self)
        if corpo is None:
            log.error("/plan: %s", erro)
            self._send(400, {"ok": False, "erro": erro})
            return

        blocos_brutos = corpo.get("blocos")
        if not isinstance(blocos_brutos, list) or not blocos_brutos:
            msg = ("bloco 'blocos' tem de ser lista nao vazia, recebido %r"
                   % (blocos_brutos,))
            log.error("/plan: %s", msg)
            self._send(400, {"ok": False, "erro": msg})
            return
        if len(blocos_brutos) > PLANS_MAX_BLOCOS:
            msg = ("blocos acima do maximo de %d, recebido %d"
                   % (PLANS_MAX_BLOCOS, len(blocos_brutos)))
            log.error("/plan: %s", msg)
            self._send(400, {"ok": False, "erro": msg})
            return

        blocos = []
        vistos = set()
        for i, item in enumerate(blocos_brutos):
            limpo, erro = _validar_bloco(item, i)
            if limpo is None:
                log.error("/plan: %s", erro)
                self._send(400, {"ok": False, "erro": erro})
                return
            if limpo["id"] in vistos:
                msg = "bloco[%d].id duplicado: %r" % (i, limpo["id"])
                log.error("/plan: %s", msg)
                self._send(400, {"ok": False, "erro": msg})
                return
            vistos.add(limpo["id"])
            blocos.append(limpo)

        capacidades, erro = _validar_capacidades(corpo.get("capacidades"))
        if capacidades is None and "capacidades" in corpo:
            log.error("/plan: %s", erro)
            self._send(400, {"ok": False, "erro": erro})
            return

        plano = umc_strata.plan_placement(blocos, capacidades)
        plano["ok"] = True
        plano["n_blocos"] = len(blocos)
        self._send(200, plano)

    def _report_placement(self):
        """POST /report-placement: guarda em memoria o ultimo plano
        reportado de cada app, com timestamp UTC. Sem persistencia
        em disco e sem executar nada: e apenas registo, protegido
        por lock porque o servidor e ThreadingHTTPServer."""
        corpo, erro = _ler_corpo(self)
        if corpo is None:
            log.error("/report-placement: %s", erro)
            self._send(400, {"ok": False, "erro": erro})
            return

        app = corpo.get("app")
        if not isinstance(app, str) or not 1 <= len(app) <= APP_MAX_LEN:
            msg = ("app tem de ser texto de 1 a %d caracteres, recebido %r"
                   % (APP_MAX_LEN, app))
            log.error("/report-placement: %s", msg)
            self._send(400, {"ok": False, "erro": msg})
            return

        plano = corpo.get("plano")
        if not isinstance(plano, dict):
            msg = "plano tem de ser objeto {id: tier}, recebido %r" % (plano,)
            log.error("/report-placement: %s", msg)
            self._send(400, {"ok": False, "erro": msg})
            return

        for id_, tier in plano.items():
            if tier not in TIERS:
                msg = ("plano[%r] tem tier desconhecido: %r (validos: %s)"
                       % (id_, tier, TIERS))
                log.error("/report-placement: %s", msg)
                self._send(400, {"ok": False, "erro": msg})
                return

        agora = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with _placements_lock:
            _placements[app] = {
                "app": app,
                "plano": dict(plano),
                "n_blocos": len(plano),
                "reportado_utc": agora,
            }
        log.info("/report-placement: %s registou %d blocos", app,
                 len(plano))
        self._send(200, {"ok": True, "app": app, "n_blocos": len(plano),
                         "reportado_utc": agora})

    def _validar_perfil(self):
        """POST /validar-perfil: valida {nome, perfil} com umc_perfis
        e devolve as quotas. NAO guarda nada em memoria: o perfil
        ativo nao muda com esta chamada."""
        corpo, erro = _ler_corpo(self)
        if corpo is None:
            log.error("/validar-perfil: %s", erro)
            self._send(400, {"ok": False, "erro": erro})
            return

        nome, perfil = corpo.get("nome"), corpo.get("perfil")
        if not isinstance(nome, str) or not nome:
            msg = ("nome tem de ser texto nao vazio, recebido %r" % (nome,))
            log.error("/validar-perfil: %s", msg)
            self._send(400, {"ok": False, "erro": msg})
            return

        documento = {"version": 1, "perfis": {nome: perfil}}
        try:
            dados = umc_perfis.carregar(documento)
        except umc_perfis.PerfilInvalido as exc:
            log.error("/validar-perfil: perfil %r invalido: %s", nome, exc)
            self._send(400, {"ok": False, "erro": str(exc)})
            return

        validado = dados["perfis"][nome]
        log.info("/validar-perfil: perfil %r valido (nao aplicado)", nome)
        self._send(200, {"ok": True, "validado": True, "aplicado": False,
                         "nome": nome, "perfil": validado,
                         "capacidades": _capacidades(validado),
                         "orcamento_total_mb": _orcamento(validado),
                         "capacidade_util": dados["capacidade_util"]})

    def _apply_profile(self):
        """POST /apply-profile: valida, guarda o perfil ativo em
        memoria e devolve orcamento/quotas. NAO executa migracao
        nenhuma: o plano e so o que o cliente deve usar no plan()."""
        corpo, erro = _ler_corpo(self)
        if corpo is None:
            log.error("/apply-profile: %s", erro)
            self._send(400, {"ok": False, "erro": erro})
            return

        nome, perfil = corpo.get("nome"), corpo.get("perfil")
        if not isinstance(nome, str) or not nome:
            msg = ("nome tem de ser texto nao vazio, recebido %r" % (nome,))
            log.error("/apply-profile: %s", msg)
            self._send(400, {"ok": False, "erro": msg})
            return

        documento = {"version": 1, "perfis": {nome: perfil}}
        try:
            dados = umc_perfis.carregar(documento)
        except umc_perfis.PerfilInvalido as exc:
            log.error("/apply-profile: perfil %r invalido: %s", nome, exc)
            self._send(400, {"ok": False, "erro": str(exc)})
            return

        validado = dados["perfis"][nome]
        agora = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with _perfil_lock:
            global perfil_ativo
            perfil_ativo = validado

        log.info("/apply-profile: perfil %r aplicado em memoria, "
                 "orcamento %d MB", nome, _orcamento(validado))
        self._send(200, {"ok": True, "aplicado": True, "nome": nome,
                         "perfil": validado,
                         "capacidades": _capacidades(validado),
                         "orcamento_total_mb": _orcamento(validado),
                         "aplicado_utc": agora,
                         "nota": ("orcamento por tier; nenhuma memoria "
                                  "foi alocada ou movida")})

    def _perfil_ativo(self):
        """GET /perfil-ativo: o perfil guardado, ou null se nenhum."""
        with _perfil_lock:
            copia = dict(perfil_ativo) if perfil_ativo else None
        if copia is None:
            self._send(200, {"ok": True, "perfil_ativo": None,
                             "nota": "nenhum perfil aplicado"})
            return
        self._send(200, {"ok": True, "perfil_ativo": copia,
                         "capacidades": _capacidades(copia),
                         "orcamento_total_mb": _orcamento(copia)})

    def _assert_profile(self, query):
        """GET /assert-profile?nome=X: 200 se X e o perfil ativo,
        409 se nao e. 400 se o query vem sem nome."""
        valores = query.get("nome") or []
        nome = valores[0] if valores else None
        if not isinstance(nome, str) or not nome:
            log.error("/assert-profile: nome ausente na query %r", query)
            self._send(400, {"ok": False, "erro": "query precisa de ?nome=X"})
            return

        with _perfil_lock:
            atual = perfil_ativo["nome"] if perfil_ativo else None
        if atual == nome:
            self._send(200, {"ok": True, "assert": True, "nome": nome,
                             "perfil_ativo": atual})
        else:
            log.info("/assert-profile: nome %r != ativo %r", nome, atual)
            self._send(409, {"ok": False, "assert": False, "nome": nome,
                             "perfil_ativo": atual})


def _orcamento(perfil_validado):
    """Soma das quotas do perfil, em MB. Chamado so depois de
    umc_perfis.carregar() ter validado o perfil."""
    return sum(perfil_validado["quotas_mb"].values())


def _capacidades(perfil_validado):
    """Capacidades a usar no plan() local, com frozen=0."""
    return umc_perfis.capacidades_do_perfil(perfil_validado)


def run_server():
    server = ThreadingHTTPServer((HOST, PORT), APIHandler)
    log.info("UMC service listening on http://%s:%d", HOST, PORT)
    log.info("Pools: GPU0=%d MB | GPU1=%d MB | RAM=%d MB | total=%d MB",
             POOLS["gpu0"]["capacity_mb"],
             POOLS["gpu1"]["capacity_mb"],
             POOLS["ram"]["capacity_mb"],
             TOTAL_CAPACITY_MB)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Interrupted — shutting down")
        server.shutdown()


if __name__ == "__main__":
    run_server()