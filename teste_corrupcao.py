import os
import tempfile

from src.umc_integrity import migrate_block, verify_block


def main():
    with tempfile.TemporaryDirectory() as tmp:
        dados = b"bloco de dados de exemplo para teste de integridade"
        origem = os.path.join(tmp, "origem.bin")
        destino = os.path.join(tmp, "destino.bin")

        with open(origem, "wb") as f:
            f.write(dados)

        checksum = migrate_block(dados, destino, fonte=origem)
        print(f"checksum da migacao: {checksum}")

        verify_block(destino, checksum)
        print("verificacao OK: checksum corresponde")

        with open(destino, "rb+") as f:
            f.seek(5)
            byte = f.read(1)
            f.seek(5)
            f.write(bytes([byte[0] ^ 0xFF]))

        try:
            verify_block(destino, checksum)
            print("FALHOU: verify_block nao levantou IOError apos corrupcao")
            return 1
        except IOError as e:
            print(f"OK: IOError levantado: {e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())