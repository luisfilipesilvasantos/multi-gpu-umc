# Teste do modulo src/umc_transport.py (Fase 7).
# 64 MiB: ram -> gpu0 -> gpu1 -> ram, fonte libertada so apos ok.
# Correr de %USERPROFILE%\driver-umc:
#   python teste_transporte_modulo.py
import hashlib
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "src"))

import torch  # noqa: E402
from umc_transport import migrate_tensor  # noqa: E402

if torch.cuda.device_count() != 2 \
        or "5060" not in torch.cuda.get_device_name(0) \
        or "3060" not in torch.cuda.get_device_name(1):
    print("ABORT: ordenacao CUDA inesperada. Nada foi movido.")
    sys.exit(2)

dados = os.urandom(64 * 1024 * 1024)
checksum = hashlib.sha256(dados).hexdigest()
atual = torch.frombuffer(bytearray(dados), dtype=torch.uint8)
print("inicio ram checksum=%s" % checksum)

for destino in ("gpu0", "gpu1", "ram"):
    novo, relatorio = migrate_tensor(atual, destino)
    print(relatorio)
    assert relatorio["ok"] and relatorio["checksum"] == checksum
    del atual  # fonte libertada so depois de verificado
    atual = novo

final = hashlib.sha256(atual.numpy().tobytes()).hexdigest()
assert final == checksum, "checksum final diferente"
del atual
torch.cuda.empty_cache()
for i in range(2):
    print("cuda:%d alloc=%dMiB" % (
        i, torch.cuda.memory_allocated(i) // (1024 * 1024)))
print("MODULO TRANSPORTE: PASS (64 MiB ram->gpu0->gpu1->ram, "
      "checksum integro, log registado). Nada instalado.")
