import os
import shutil
import tempfile

from src.umc_integrity import migrate_block

print("teste_integridade.py - inicio")
# --- Teste 1: migracao basica e checksum igual ---
print("\nTeste 1: migracao basica")
with tempfile.TemporaryDirectory() as tmp:
    dados = os.urandom(4096)
    destino = os.path.join(tmp, "bloco_dest.dat")
    fonte = os.path.join(tmp, "bloco_orig.dat")
    with open(fonte, "wb") as f:
        f.write(dados)

    checksum = migrate_block(dados, destino, fonte=fonte)
    print("checksum retornado:", checksum)
    print("fonte removida:", not os.path.exists(fonte))
    with open(destino, "rb") as f:
        lido = f.read()

    checksum_destino = __import__("hashlib").sha256(lido).hexdigest()
    print("bytes lidos == dados enviados:", lido == dados)
    print("checksum do destino igual:", checksum_destino == checksum)
    assert lido == dados, "destino diverge dos dados enviados"
    assert checksum_destino == checksum, "checksum do destino diverge"
    assert not os.path.exists(destino + ".tmp"), "tmp nao foi limpo"
    print("Teste 1 OK")

# --- Teste 2: 1 byte corrompido no destino levanta erro e preserva o original ---
print("\nTeste 2: destino corrompido (1 byte alterado)")
with tempfile.TemporaryDirectory() as tmp:
    dados = b"A" * 512
    destino = os.path.join(tmp, "bloco_dest.dat")
    fonte = os.path.join(tmp, "bloco_orig.dat")
    with open(fonte, "wb") as f:
        f.write(dados)

    # escreve um destino com 1 byte corrompido por fora do fluxo normal
    with open(destino, "wb") as f:
        f.write(b"B" + dados[1:])

    try:
        migrate_block(dados, destino, fonte=fonte)
        raise RuntimeError("esperava IOError, mas nada aconteceu")
    except IOError as e:
        print("IOError lancada:", e)

    with open(destino, "rb") as f:
        lido = f.read()
    print("original intacto (bytes inalterados):", lido == (b"B" + dados[1:]))
    assert lido == b"B" + dados[1:], "destino corrompido foi alterado!"
    assert os.path.exists(fonte), "fonte foi removida apos falha!"
    assert not os.path.exists(destino + ".tmp"), "tmp residual apos falha"
    print("Teste 2 OK")

# --- Teste 3: checksum mismatch via dados corrompidos em memoria ---
# Simula o caminho em que os dados em memoria chegam corrompidos: o destino
# final nunca e escrito e o original permanece intacto.
print("\nTeste 3: dados corrompidos -> destino final nao criado, fonte intacta")
with tempfile.TemporaryDirectory() as tmp:
    dados = os.urandom(1024)
    destino = os.path.join(tmp, "bloco_dest.dat")
    fonte = os.path.join(tmp, "bloco_orig.dat")
    with open(fonte, "wb") as f:
        f.write(dados)

    dados_corrompidos = bytearray(dados)
    dados_corrompidos[10] ^= 0xFF
    dados_corrompidos = bytes(dados_corrompidos)

    try:
        migrate_block(dados_corrompidos, destino, fonte=fonte)
        raise RuntimeError("esperava IOError, mas nada aconteceu")
    except IOError as e:
        print("IOError lancada:", e)

    print("destino final existe:", os.path.exists(destino))
    with open(fonte, "rb") as f:
        lido = f.read()
    print("fonte intacta:", lido == dados)
    assert not os.path.exists(destino), "destino final foi criado apos falha!"
    assert lido == dados, "fonte foi alterada!"
    print("Teste 3 OK")

print("\nTodos os testes passaram")
