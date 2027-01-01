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
import tempfile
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


def checksum_bytes(data):
    """SHA-256 de bytes raw (para dados lidos do disco)."""
    return hashlib.sha256(data).hexdigest()


def verify_checksum(src_checksum, dst_checksum, context=""):
    """Compara dois checksums; levanta IOError se diferentes.

    Args:
        src_checksum: SHA-256 esperado (origem).
        dst_checksum: SHA-256 obtido (destino).
        context: string descritiva para a mensagem de erro.

    Levanta:
        IOError se os checksums diferem.
    """
    if src_checksum != dst_checksum:
        raise IOError(
            "checksum mismatch %s: origem %s destino %s"
            % (context, src_checksum[:16], dst_checksum[:16]))


def create_tier_manifest(tier_name, entries):
    """Cria manifest SHA-256 agregado para um tier.

    Args:
        tier_name: nome do tier (ex: 'gpu0', 'gpu1', 'ram').
        entries: lista de dicts com {name, bytes, checksum, shape, dtype}.

    Devolve:
        dict com {tier, tensor_count, total_bytes, manifest_sha256, entries}.
    """
    import json
    manifest_data = {
        "tier": tier_name,
        "entries": sorted(entries, key=lambda e: e["name"]),
    }
    manifest_json = json.dumps(manifest_data, sort_keys=True)
    manifest_sha = hashlib.sha256(manifest_json.encode()).hexdigest()
    return {
        "tier": tier_name,
        "tensor_count": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "manifest_sha256": manifest_sha,
        "entries": entries,
    }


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


# ---------------------------------------------------------------------------
# Fase 10 passo 5 - tier frozen: ficheiro mapeado em disco do projeto.
#
# frozen_configurado() devolve o caminho da pasta frozen ou None se
# UMC_FROZEN_DIR nao esta definido. Sem caminho, o executor continua a
# recusar frozen como antes. Com caminho, frozen torna-se executavel:
# migrate_to_frozen() escreve o tensor num ficheiro binario com
# checksum verificado; descongelar_frozen() le e verifica o ficheiro e
# devolve o tensor em CPU (ram), sem libertar o ficheiro ate o chamador
# confirmar que a verificacao passou.
# ---------------------------------------------------------------------------

def frozen_configurado():
    """Caminho da pasta frozen, ou None se UMC_FROZEN_DIR nao esta
    definido ou e vazio. Sem caminho o tier frozen nao e executavel."""
    caminho = os.environ.get("UMC_FROZEN_DIR", "")
    if not caminho or not caminho.strip():
        return None
    return os.path.abspath(caminho.strip())


def _caminho_frozen(blob_id):
    """Caminho do ficheiro que guarda um blob no tier frozen."""
    dir_frozen = frozen_configurado()
    if dir_frozen is None:
        raise ValueError("frozen nao configurado: UMC_FROZEN_DIR nao "
                         "esta definido")
    os.makedirs(dir_frozen, exist_ok=True)
    return os.path.join(dir_frozen, "%s.umc" % blob_id)


def migrate_to_frozen(tensor, blob_id, checksum_esperado=None):
    """Escreve tensor no ficheiro frozen com checksum verificado.

    Sequencia: checksum da origem -> escrever ficheiro binario ->
    releitura -> checksum da leitura -> comparar. So depois o
    chamador pode libertar a fonte. Falha de checksum levanta IOError
    e o ficheiro e removido; a fonte nunca e tocada.

    Args:
        tensor: tensor CUDA ou CPU (qualquer device).
        blob_id: identificador unico do blob (usado como nome de ficheiro).
        checksum_esperado: SHA-256 esperado (opcional, para verificacao
            cruzada com o registo de umc_blocks).

    Devolve (caminho, relatorio) onde relatorio e o dict standard do
    transporte. Levanta IOError se o checksum nao bater.

    Formato do ficheiro: [8 bytes: comprimento do blob_id em UTF-8]
    [blob_id em UTF-8] [64 bytes: SHA-256 dos dados em hex ASCII]
    [dados uint8]. """
    if frozen_configurado() is None:
        raise ValueError("frozen nao configurado: UMC_FROZEN_DIR "
                         "nao esta definido")
    caminho = _caminho_frozen(blob_id)
    checksum = checksum_tensor(tensor)
    if checksum_esperado and checksum != checksum_esperado:
        raise IOError(
            "checksum_esperado != checksum do tensor: esperado %s "
            "obtido %s" % (checksum_esperado, checksum))

    dados = tensor.detach().cpu().contiguous().view(
        torch.uint8).numpy().tobytes()
    id_bytes = blob_id.encode("utf-8")
    sha_dados = hashlib.sha256(dados).hexdigest()
    cabecalho = len(id_bytes).to_bytes(8, "little", signed=False) \
        + id_bytes + sha_dados.encode("ascii")

    # Escreve atomicamente: ficheiro temporario + os.replace.
    dir_frozen = os.path.dirname(caminho)
    fd, tmp = tempfile.mkstemp(prefix=".frozen_tmp_", suffix=".bin",
                                dir=dir_frozen)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(cabecalho)
            f.write(dados)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, caminho)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise IOError("escrita do ficheiro frozen falhou: %s" % caminho)

    # Verificar por leitura.
    TAM_SHA = 64  # hexdigest() da SHA-256 e sempre 64 caracteres ASCII
    try:
        with open(caminho, "rb") as f:
            lido = f.read()
    except Exception as exc:
        raise IOError("releitura do ficheiro frozen falhou: %s: %s"
                      % (caminho, exc))
    nbytes = len(lido)
    dados_file = lido[8 + len(blob_id.encode("utf-8")) + TAM_SHA:]
    checksum_lido = hashlib.sha256(dados_file).hexdigest()
    if checksum_lido != checksum:
        try:
            os.unlink(caminho)
        except OSError:
            pass
        raise IOError(
            "checksum mismatch frozen: escrito %s lido %s"
            % (checksum, checksum_lido))
    relatorio = {
        "ok": True,
        "origem": _pool_de(tensor),
        "destino": "frozen",
        "bytes": nbytes,
        "checksum": checksum,
        "segundos": 0.0,
        "mib_s": 0,
        "caminho": caminho,
        "erro": None,
    }
    return caminho, relatorio


def descongelar_frozen(blob_id):
    """Le o ficheiro frozen, verifica o checksum interno e devolve
    (tensor_cpu, caminho, relatorio).

    O ficheiro NAO e removido aqui: quem chama decide quando apagar.
    Levanta IOError se o ficheiro nao existe, se o cabecalho esta
    incompleto, se o blob_id lido nao corresponde ao pedido, ou se o
    checksum interno (gravado nos primeiros bytes) nao bate com o
    conteudo.

    Formato do ficheiro: [8 bytes: comprimento do blob_id em UTF-8]
    [blob_id em UTF-8] [64 bytes: SHA-256 dos dados em hex ASCII]
    [dados uint8]
    """
    caminho = _caminho_frozen(blob_id)
    if not os.path.exists(caminho):
        raise IOError("ficheiro frozen nao existe: %s" % caminho)

    with open(caminho, "rb") as f:
        bruto = f.read()

    TAM_SHA = 64  # hexdigest() da SHA-256 e sempre 64 caracteres ASCII
    if len(bruto) < 8 + TAM_SHA:
        raise IOError("ficheiro frozen corrompido (muito curto): %s"
                      % caminho)
    len_id = int.from_bytes(bruto[:8], "little", signed=False)
    if len(bruto) < 8 + len_id + TAM_SHA:
        raise IOError("ficheiro frozen corrompido (cabecalho incompleto)"
                      ": %s" % caminho)
    id_lido = bruto[8:8 + len_id].decode("utf-8", errors="replace")
    sha_lido = bruto[8 + len_id:8 + len_id + TAM_SHA].decode("ascii",
                                                               errors="replace")
    dados = bruto[8 + len_id + TAM_SHA:]

    if id_lido != blob_id:
        raise IOError(
            "ficheiro frozen com id errado: esperado %r lido %r"
            % (blob_id, id_lido))

    sha_dados = hashlib.sha256(dados).hexdigest()
    if sha_dados != sha_lido:
        raise IOError(
            "checksum mismatch ao descongelar %r: gravado %s lido %s"
            % (blob_id, sha_lido, sha_dados))

    tensor = torch.frombuffer(dados, dtype=torch.uint8).clone()
    # reconstruir como uint8 e devolver em CPU; o chamador faz .to(device)
    tensor = tensor.cpu()
    nbytes = len(dados)
    relatorio = {
        "ok": True,
        "origem": "frozen",
        "destino": "ram",
        "bytes": nbytes,
        "checksum": sha_lido,
        "segundos": 0.0,
        "mib_s": 0,
        "caminho": caminho,
        "erro": None,
    }
    return tensor, caminho, relatorio
