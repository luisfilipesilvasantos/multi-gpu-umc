import os
from datetime import datetime

from umc_integrity import migrate_block

LOG_CAMINHO = os.path.join("logs", "umc_service.log")


def _registrar(mensagem):
    os.makedirs(os.path.dirname(LOG_CAMINHO), exist_ok=True)
    linha = f"{datetime.utcnow().isoformat()}Z {mensagem}\n"
    with open(LOG_CAMINHO, "a", encoding="utf-8") as f:
        f.write(linha)


def migrate_and_report(dados, destino, fonte=None):
    try:
        checksum = migrate_block(dados, destino, fonte=fonte)
    except Exception as exc:
        _registrar(f"ERRO migracao para {destino}: {exc}")
        return {"ok": False, "checksum": None, "erro": str(exc)}

    _registrar(f"OK migracao para {destino} checksum {checksum}")
    return {"ok": True, "checksum": checksum, "erro": None}
