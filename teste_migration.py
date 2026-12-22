import os
import shutil
import sys
import tempfile

sys.path.insert(0, "src")

from umc_migration import migrate_and_report

dest_dir = tempfile.mkdtemp()
destino = os.path.join(dest_dir, "bloco_migrado.bin")
bloco = os.urandom(4096)

resultado = migrate_and_report(bloco, destino)

print("dict devolvido:", resultado)
print("destino existe:", os.path.exists(destino), "| bytes:", os.path.getsize(destino) if os.path.exists(destino) else 0)

with open(os.path.join("logs", "umc_service.log"), "r", encoding="utf-8") as f:
    linhas = f.read().splitlines()
print("ultima linha de log:", linhas[-1])

shutil.rmtree(dest_dir)