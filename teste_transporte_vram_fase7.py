# Fase 7 - teste de transporte real de VRAM (prova, nao instala nada).
# Bloco de 16 MiB: RAM -> cuda:0 (5060 Ti) -> cuda:1 (3060) -> RAM
# -> cuda:0, checksum SHA-256 conferido em cada chegada a RAM.
# Um so job pequeno, sem stress, liberta tudo no fim.
# Correr de %USERPROFILE%\driver-umc com um Python que tenha torch CUDA:
#   python teste_transporte_vram_fase7.py        (16 MiB, omissao)
#   python teste_transporte_vram_fase7.py 256    (256 MiB, largura real)
import hashlib
import os
import sys
import time

try:
    import torch
except ImportError:
    print("FAIL: este Python nao tem torch. Usa o Python do ComfyUI "
          "ou outro com torch CUDA. Nada foi alterado.")
    sys.exit(2)

MIB = int(sys.argv[1]) if len(sys.argv) > 1 else 16
if MIB < 1 or MIB > 1024:
    print("ABORT: tamanho em MiB tem de estar entre 1 e 1024.")
    sys.exit(2)
TAMANHO = MIB * 1024 * 1024


def sincronizar():
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def memoria(rotulo):
    partes = []
    for i in range(torch.cuda.device_count()):
        partes.append("cuda:%d alloc=%dMiB reserved=%dMiB" % (
            i,
            torch.cuda.memory_allocated(i) // (1024 * 1024),
            torch.cuda.memory_reserved(i) // (1024 * 1024)))
    print(rotulo + " | " + " | ".join(partes))


if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
    print("FAIL: esperava 2 GPUs CUDA, vi device_count=%s. Abortado."
          % torch.cuda.device_count())
    sys.exit(2)

nome0 = torch.cuda.get_device_name(0)
nome1 = torch.cuda.get_device_name(1)
print("cuda:0 =", nome0)
print("cuda:1 =", nome1)
if "5060" not in nome0 or "3060" not in nome1:
    print("ABORT: ordenacao CUDA inesperada (esperava cuda:0=5060 Ti, "
          "cuda:1=3060). Nada foi movido.")
    sys.exit(2)

memoria("baseline")
dados = os.urandom(TAMANHO)
checksum = hashlib.sha256(dados).hexdigest()
print("bloco=%d bytes sha256=%s" % (TAMANHO, checksum))

tensor_cpu = torch.frombuffer(bytearray(dados), dtype=torch.uint8)
falhas = []


def mover(origem, destino, rotulo):
    sincronizar()
    inicio = time.perf_counter()
    resultado = origem.to(destino)
    sincronizar()
    segundos = time.perf_counter() - inicio
    mb_s = (TAMANHO / (1024 * 1024)) / segundos if segundos > 0 else 0
    print("%s: %.3f s, %.0f MiB/s" % (rotulo, segundos, mb_s))
    return resultado


def conferir(tensor, rotulo):
    bytes_volta = tensor.cpu().numpy().tobytes()
    ok = hashlib.sha256(bytes_volta).hexdigest() == checksum
    print(("PASS " if ok else "FAIL ") + "checksum " + rotulo)
    if not ok:
        falhas.append(rotulo)


t0 = mover(tensor_cpu, "cuda:0", "RAM -> cuda:0 (5060 Ti)")
memoria("apos cuda:0")
t1 = mover(t0, "cuda:1", "cuda:0 -> cuda:1 (3060)")
memoria("apos cuda:1")
conferir(t1, "depois de cuda:0 -> cuda:1")
t_ram = mover(t1, "cpu", "cuda:1 -> RAM")
conferir(t_ram, "depois de cuda:1 -> RAM")
t0b = mover(t_ram, "cuda:0", "RAM -> cuda:0 (volta)")
conferir(t0b, "depois da volta a cuda:0")

del t0, t1, t_ram, t0b, tensor_cpu
sincronizar()
torch.cuda.empty_cache()
memoria("depois de libertar")

if falhas:
    print("TRANSPORTE FASE 7: FAIL ->", ", ".join(falhas))
    sys.exit(1)
print("TRANSPORTE FASE 7: PASS (%d MiB RAM->5060 Ti->3060->RAM->5060 Ti, "
      "checksum integro). Nada instalado." % MIB)
