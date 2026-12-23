"""UMC Fase 10 passo 4 - journal atomico de migracao.

Escreve um ficheiro JSON atomico (temporario + rename) antes de
qualquer plano executar, e mantem o resultado depois de terminar.
Nunca move nada: e so registo.

Estados do ficheiro:
  pendente  - plano escrito, execucao ainda nao acabou
  concluido - todos os blocos movidos com sucesso
  falhou    - um bloco falhou; movidos/falhados/nao_tentados
              guardados para diagnostico

Deteccao no arranque: se existir um ficheiro com estado pendente,
reporta-se (sem mover nada automaticamente) e o chamador decide.

Caminho configuravel via UMC_JOURNAL_PATH; por default na pasta
do projeto (driver-umc/journal_umc.json).
"""

import json
import os
import tempfile
import time
import threading

# Caminho default: mesma pasta do modulo, um nivel acima.
_BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(os.path.dirname(_BASE), "journal_umc.json")

ESTADOS = ("pendente", "concluido", "falhou")

_lock = threading.Lock()


def _caminho(caminho=None):
    """Caminho efectivo: argumento ou env ou default."""
    if caminho is not None:
        return caminho
    return os.environ.get("UMC_JOURNAL_PATH", DEFAULT_PATH)


def _escrever_atomico(caminho, dados):
    """Escreve dados JSON atomicamente: ficheiro temporario no mesmo
    directorio + os.replace (rename atomico no Windows e Linux)."""
    directorio = os.path.dirname(caminho) or "."
    os.makedirs(directorio, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".journal_", suffix=".tmp",
                               dir=directorio)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(dados, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, caminho)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def abrir(caminho=None):
    """Le o journal existente. Devolve None se nao existe.
    Levanta ValueError se o JSON esta corrupto (o chamador reporta
    sem crash)."""
    cam = _caminho(caminho)
    if not os.path.exists(cam):
        return None
    try:
        with open(cam, "r", encoding="utf-8") as f:
            dados = json.load(f)
        if not isinstance(dados, dict) or "estado" not in dados:
            raise ValueError("journal sem campo 'estado': %r" % (dados,))
        return dados
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("journal ilegivel em %r: %s" % (cam, exc))


def pendente(caminho=None):
    """True se existe um journal com estado 'pendente' (execucao
    interrompida antes de terminar). O chamador reporta; nada e
    movido automaticamente."""
    try:
        dados = abrir(caminho)
    except ValueError:
        return False
    return dados is not None and dados.get("estado") == "pendente"


def registrar_antes(plano, tiers_anteriores, checksums, caminho=None):
    """Escreve o journal ANTES de qualquer movimento.

    Args:
        plano: dict {id: tier_destino} (o mapa puro, sem a chave
            'plano' do resultado de plan_placement).
        tiers_anteriores: dict {id: tier_actual} dos blocos que vao
            ser movidos.
        checksums: dict {id: sha256_hex} dos blocos.
        caminho: override do caminho do ficheiro.
    """
    dados = {
        "estado": "pendente",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plano": dict(plano),
        "tiers_anteriores": dict(tiers_anteriores),
        "checksums": dict(checksums),
        "movidos": [],
        "falhados": [],
        "nao_tentados": [],
    }
    with _lock:
        _escrever_atomico(_caminho(caminho), dados)


def registar_sucesso(caminho=None):
    """Marca o journal como concluido e guarda o relatorio final."""
    with _lock:
        cam = _caminho(caminho)
        try:
            dados = abrir(caminho)
        except ValueError:
            dados = None
        if dados is None:
            return
        dados["estado"] = "concluido"
        dados["timestamp_utc"] = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _escrever_atomico(cam, dados)


def registar_falha(movidos, falhados, nao_tentados, caminho=None):
    """Guarda o estado de falha com os blocos movidos/falhados/
    nao_tentados para diagnostico."""
    with _lock:
        cam = _caminho(caminho)
        try:
            dados = abrir(caminho)
        except ValueError:
            dados = None
        if dados is None:
            return
        dados["estado"] = "falhou"
        dados["timestamp_utc"] = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        dados["movidos"] = movidos
        dados["falhados"] = falhados
        dados["nao_tentados"] = nao_tentados
        _escrever_atomico(cam, dados)


def limpar(caminho=None):
    """Apaga o ficheiro do journal (sucesso). Sem erro se nao
    existe."""
    with _lock:
        cam = _caminho(caminho)
        try:
            os.unlink(cam)
        except FileNotFoundError:
            pass


def reportar_pendente(caminho=None):
    """Le o journal e devolve um dict com o que aconteceu, ou None
    se nao ha nada. Usado no arranque do cliente para reportar sem
    mover nada.

    Devolve:
        {"estado": "pendente"|"concluido"|"falhou",
         "timestamp_utc": ...,
         "plano": ..., "n_blocos": N}
    ou None se nao existe ficheiro.
    Levanta ValueError se o ficheiro existe mas esta corrompido.
    """
    try:
        dados = abrir(caminho)
    except ValueError:
        return {"estado": "corrompido", "erro": "journal corrompido"}
    if dados is None:
        return None
    return {
        "estado": dados.get("estado"),
        "timestamp_utc": dados.get("timestamp_utc"),
        "plano": dados.get("plano"),
        "n_blocos": len(dados.get("plano") or {}),
    }