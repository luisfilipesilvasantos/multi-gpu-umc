import hashlib
import os
import shutil


def _sha256_bytes(dados):
    return hashlib.sha256(dados).hexdigest()


def migrate_block(dados, destino, fonte=None):
    """
    Migrate block with checksum verification.

    Writes data to destino, verifies checksum, then optionally removes fonte.
    Raises IOError on checksum mismatch, preserving the original.
    """
    checksum = _sha256_bytes(dados)

    destino_tmp = destino + ".tmp"
    with open(destino_tmp, "wb") as f:
        f.write(dados)
        f.flush()
        os.fsync(f.fileno())

    with open(destino_tmp, "rb") as f:
        verificado = _sha256_bytes(f.read())

    if verificado != checksum:
        os.remove(destino_tmp)
        raise IOError(f"checksum mismatch: esperado {checksum}, obtido {verificado}")

    shutil.move(destino_tmp, destino)

    if fonte is not None and os.path.exists(fonte):
        os.remove(fonte)

    return checksum

def verify_block(caminho, checksum_esperado):
    """
    Verify a file's sha256 against the expected checksum.

    Recalculates the sha256 of the file at caminho and raises IOError
    if it does not match checksum_esperado.
    """
    with open(caminho, "rb") as f:
        obtido = _sha256_bytes(f.read())

    if obtido != checksum_esperado:
        raise IOError(f"checksum mismatch: esperado {checksum_esperado}, obtido {obtido}")

    return obtido
