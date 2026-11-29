"""UMC v4 - utilitários comuns (directórios de log e logging unificado).

Decisão: os logs vivem fora do ComfyUI/ (repo git com regras próprias) para
nunca poluir o repositório upstream e para sobreviverem a updates do ComfyUI.
"""
import os
import sys
import time

LOG_NAME = "umc_v4.log"


def package_dir():
    """Directório base do pacote UMC v4.

    Em modo congelado (PyInstaller) __file__ aponta para o directório temporário
    (_MEIPASS), por isso usamos a directoria do executável -- senão os logs e a
    procura de scripts ficariam presos numa cache temporária que morre no fim.
    """
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def log_dir():
    """Return log directory.

    Priority:
    1. UMC_V4_LOG_DIR env var (set by exe_main.py for frozen mode, or user)
    2. Frozen mode: exe directory + UMC_v4_logs
    3. Normal mode: falls back to package-relative path (may recurse in edge cases)
    """
    # 1. Check env var first — this is safe as it's set before LogInterceptor active
    if "UMC_V4_LOG_DIR" in os.environ:
        d = os.environ["UMC_V4_LOG_DIR"]
    # 2. Frozen mode (PyInstaller) — use exe directory
    elif getattr(sys, "frozen", False):
        d = os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "UMC_v4_logs")
    # 3. Normal mode — use __file__ but only if safe
    else:
        base = os.path.dirname(os.path.abspath(__file__))
        parent = os.path.dirname(base) if os.path.basename(base).lower() == "src" else base
        d = os.path.join(parent, "logs")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
    return d


def log(tag, msg, also_print=True):
    line = "[UMC v4][{}][{}] {}".format(tag, time.strftime("%H:%M:%S"), msg)
    if also_print:
        # Use __stdout__ to bypass LogInterceptor and avoid recursion with comfyui_manager
        sys.__stdout__.write(line + "\n")  # noqa: T201 - código local, fora do lint do repo ComfyUI/
    try:
        with open(os.path.join(log_dir(), LOG_NAME), "a", encoding="utf-8", errors="replace") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def fmt_gb(n_bytes):
    if n_bytes is None:
        return "n/d"
    return "{:.2f}GB".format(n_bytes / 1024 ** 3)
