# UMC Fase 7 - transporte real entre pools com integridade.
# Guardar em src/umc_transport.py. Requer torch CUDA; o servico
# Fase 6 ainda NAO importa este modulo (fica para o endpoint).
#
# Regra obrigatoria: checksum da origem, copiar, verificar o
# destino, e so depois quem chama pode libertar a fonte. Esta
# funcao nunca apaga a fonte; se a verificacao falhar levanta
# IOError e a fonte fica intacta.
import hashlib
import os
import time
from datetime import datetime, timezone

import torch

POOLS = {
    "gpu0": "cuda:0",   # RTX 5060 Ti, 16 GB, PCIe x8
    "gpu1": "cuda:1",   # RTX 3060, 12 GB, PCIe x4
    "ram": "cpu",       # metade dos 64 GB
}
LOG_CAMINHO = os.path.join("logs", "umc_service.log")


def _registrar(mensagem):
    os.makedirs(os.path.dirname(LOG_CAMINHO), exist_ok=True)
    linha = "%s %s\n" % (
        datetime.now(timezone.utc).isoformat(), mensagem)
    with open(LOG_CAMINHO, "a", encoding="utf-8") as f:
        f.write(linha)


def checksum_tensor(tensor):
    """SHA-256 dos bytes do tensor. Para tensor CUDA isto copia
    para RAM: e o custo da verificacao nesta fase, registado a
    parte do tempo de transporte."""
    dados = tensor.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(dados).hexdigest()


def _pool_de(tensor):
    if tensor.device.type == "cpu":
        return "ram"
    return "gpu%d" % tensor.device.index


def migrate_tensor(tensor, destino):
    """Copia tensor para o pool destino ('gpu0', 'gpu1' ou 'ram'),
    verifica o checksum no destino e devolve (novo_tensor, relatorio).

    Nao liberta a fonte: quem chama apaga-a so depois de ok=True.
    Em falha de checksum levanta IOError e a fonte fica intacta.
    """
    if destino not in POOLS:
        raise ValueError("pool destino invalido: %r (usa %s)"
                         % (destino, sorted(POOLS)))
    origem = _pool_de(tensor)
    nbytes = tensor.numel() * tensor.element_size()
    checksum = checksum_tensor(tensor)
    try:
        inicio = time.perf_counter()
        novo = tensor.to(POOLS[destino])
        if novo.device.type == "cuda":
            torch.cuda.synchronize(novo.device.index)
        segundos = time.perf_counter() - inicio
        checksum_destino = checksum_tensor(novo)
        if checksum_destino != checksum:
            raise IOError(
                "checksum mismatch %s->%s: origem %s destino %s"
                % (origem, destino, checksum, checksum_destino))
    except Exception as exc:
        _registrar("ERRO transporte %s->%s bytes=%d checksum=%s erro=%s"
                   % (origem, destino, nbytes, checksum, exc))
        raise
    mib_s = (nbytes / (1024 * 1024)) / segundos if segundos > 0 else 0
    relatorio = {
        "ok": True,
        "origem": origem,
        "destino": destino,
        "bytes": nbytes,
        "checksum": checksum,
        "segundos": round(segundos, 4),
        "mib_s": round(mib_s),
        "erro": None,
    }
    _registrar("OK transporte %s->%s bytes=%d %.0fMiB/s checksum %s"
               % (origem, destino, nbytes, mib_s, checksum))
    return novo, relatorio
