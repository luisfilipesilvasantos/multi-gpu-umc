#!/usr/bin/env python3
"""UMC Windows Service (user-mode).

GPU pools are matched to NVML device names and real VRAM capacity,
never to the position in the device list:
  RTX 5060 Ti → pool gpu0 (16 GB)
  RTX 3060    → pool gpu1 (12 GB)
RAM tier:     32 GB (system memory)

Exposes a localhost API for memory pool status and management.
Logs to logs/umc_service.log.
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

import torch

import umc_transport

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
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


def _alloc_apos(destino):
    """MB alocados no device CUDA de `destino`, depois de libertar
    referencias e empty_cache(). Serve para provar que nao ficou lixo."""
    idx = {"gpu0": 0, "gpu1": 1}.get(destino)
    if idx is None:
        return None
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(idx) // (1024 * 1024)


def _run_transport(size_mib, destino):
    """Gera tensor uint8 de size_mib MiB em cpu, leva a destino e
    volta a ram. Devolve o corpo JSON da resposta (sem 'ok')."""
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