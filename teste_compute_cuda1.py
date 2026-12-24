"""
Teste de compute em cuda:1 (RTX 3060).
Sem instalacao, sem commit.
Corre uma vez, relata PASS/FAIL por cada verificacao.
"""

import sys
import hashlib
import torch

_falhas = []
_total = 0


def verifica(nome, condicao, detalhe=""):
    global _total
    _total += 1
    if condicao:
        print("  [PASS] %-60s %s" % (nome, detalhe))
    else:
        _falhas.append(nome)
        print("  [FAIL] %-60s %s" % (nome, detalhe))


def sha_tensor(t):
    """SHA-256 dos bytes brutos do tensor (float32 little-endian)."""
    raw = t.detach().cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def cuda_pointer_device(ptr):
    """
    Usa cudaPointerGetAttributes via ctypes para confirmar o device
    fisico do ponteiro. O cudart64_13.dll ja esta carregado pelo PyTorch.
    """
    import ctypes

    lib = ctypes.CDLL("cudart64_13.dll")
    # cudaPointerGetAttributes(unsigned int*, void*)
    class CudaPointerAttributes(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_int),
            ("device", ctypes.c_int),
            ("devicePointer", ctypes.c_void_p),
            ("hostPointer", ctypes.c_void_p),
            ("isManaged", ctypes.c_int),
        ]

    attrs = CudaPointerAttributes()
    result = lib.cudaPointerGetAttributes(
        ctypes.byref(attrs), ctypes.c_void_p(ptr)
    )
    if result != 0:
        print("  [DEBUG] cudaPointerGetAttributes return=%d" % result)
        return None
    return attrs.device


def alloc_count():
    return torch.cuda.memory_allocated(1)


def main():
    print("=" * 70)
    print("TESTE COMPUTE CUDA:1 — RTX 3060")
    print("=" * 70)

    # --- Pre-requisitos ---
    if not torch.cuda.is_available():
        print("ERRO: CUDA nao disponivel")
        sys.exit(1)

    n_devices = torch.cuda.device_count()
    print("Dispositivos CUDA: %d" % n_devices)
    for i in range(n_devices):
        print("  cuda:%d = %s" % (i, torch.cuda.get_device_name(i)))

    if n_devices < 2:
        print("ERRO: necessarios >= 2 dispositivos CUDA")
        sys.exit(1)

    print("cuda:0 = %s" % torch.cuda.get_device_name(0))
    print("cuda:1 = %s" % torch.cuda.get_device_name(1))

    # Activar o contexto no device 1 antes de qualquer operacao.
    torch.cuda.set_device(1)
    print("Contexto activo: cuda:%d" % torch.cuda.current_device())

    # --- 1. Criar tensor real em cuda:1 ---
    print("\n[1] Criar tensor real em cuda:1")
    torch.manual_seed(42)
    a = torch.randn(1024, 1024, device="cuda:1", dtype=torch.float32)
    b = torch.randn(1024, 1024, device="cuda:1", dtype=torch.float32)

    dev_a = a.device
    dev_b = b.device
    verifica("tensor a em cuda:1", dev_a.index == 1, "device=%s" % dev_a)
    verifica("tensor b em cuda:1", dev_b.index == 1, "device=%s" % dev_b)

    # SHA antes das operacoes
    sha_a_antes = sha_tensor(a)
    sha_b_antes = sha_tensor(b)
    print("  SHA a (antes): %s" % sha_a_antes[:16])
    print("  SHA b (antes): %s" % sha_b_antes[:16])

    alloc_antes = alloc_count()
    print("  Alloc inicial: %d bytes" % alloc_antes)

    # --- 2. Confirmar current_device antes de cada operacao ---
    print("\n[2] Confirmar current_device()==1 antes das operacoes")
    with torch.cuda.device(1):
        cur_dev = torch.cuda.current_device()
        verifica("current_device()==1 (pre-soma)", cur_dev == 1,
                 "current_device=%d" % cur_dev)

    # --- 3. Soma ---
    print("\n[3] Soma em cuda:1")
    with torch.cuda.device(1):
        cur_dev_pre = torch.cuda.current_device()
        verifica("current_device()==1 (pre-soma, bloco)", cur_dev_pre == 1,
                 "current_device=%d" % cur_dev_pre)

        resultado_soma = a + b

    dev_soma = resultado_soma.device
    verifica("soma.get_device()==1 (a)", dev_soma.index == 1,
             "device=%s" % dev_soma)

    # cudaPointerGetAttributes no ponteiro fisico
    ptr_dev = cuda_pointer_device(resultado_soma.data_ptr())
    verifica("cudaPointerGetAttributes.device==1 (soma)",
             ptr_dev == 1, "ptr_device=%s" % ptr_dev)

    # Numerico: comparar com CPU
    ref_soma = (a.cpu() + b.cpu())
    max_diff_soma = (resultado_soma.cpu() - ref_soma).abs().max().item()
    verifica("soma numerica correcta (max_diff < 1e-5)",
             max_diff_soma < 1e-5, "max_diff=%.2e" % max_diff_soma)

    # SHA dos inputs nao mudou
    sha_a_pos_soma = sha_tensor(a)
    sha_b_pos_soma = sha_tensor(b)
    verifica("SHA a inalterado apos soma", sha_a_antes == sha_a_pos_soma,
             "antes=%s depois=%s" % (sha_a_antes[:16], sha_a_pos_soma[:16]))
    verifica("SHA b inalterado apos soma", sha_b_antes == sha_b_pos_soma,
             "antes=%s depois=%s" % (sha_b_antes[:16], sha_b_pos_soma[:16]))

    # --- 4. Multiplicacao ---
    print("\n[4] Multiplicacao em cuda:1")
    with torch.cuda.device(1):
        cur_dev_pre_mult = torch.cuda.current_device()
        verifica("current_device()==1 (pre-mult)", cur_dev_pre_mult == 1,
                 "current_device=%d" % cur_dev_pre_mult)

        resultado_mult = a * b

    dev_mult = resultado_mult.device
    verifica("mult.get_device()==1 (a)", dev_mult.index == 1,
             "device=%s" % dev_mult)

    ptr_dev_mult = cuda_pointer_device(resultado_mult.data_ptr())
    verifica("cudaPointerGetAttributes.device==1 (mult)",
             ptr_dev_mult == 1, "ptr_device=%s" % ptr_dev_mult)

    ref_mult = (a.cpu() * b.cpu())
    max_diff_mult = (resultado_mult.cpu() - ref_mult).abs().max().item()
    verifica("mult numerica correcta (max_diff < 1e-5)",
             max_diff_mult < 1e-5, "max_diff=%.2e" % max_diff_mult)

    # SHA dos inputs ainda nao mudou
    sha_a_pos_mult = sha_tensor(a)
    sha_b_pos_mult = sha_tensor(b)
    verifica("SHA a inalterado apos mult", sha_a_antes == sha_a_pos_mult,
             "antes=%s depois=%s" % (sha_a_antes[:16], sha_a_pos_mult[:16]))
    verifica("SHA b inalterado apos mult", sha_b_antes == sha_b_pos_mult,
             "antes=%s depois=%s" % (sha_b_antes[:16], sha_b_pos_mult[:16]))

    # --- 5. SHA final dos inputs ---
    print("\n[5] SHA final dos inputs (confirmar ausencia de corrupcao)")
    verifica("SHA a final == SHA inicial", sha_a_antes == sha_a_pos_mult,
             "inicial=%s final=%s" % (sha_a_antes[:16], sha_a_pos_mult[:16]))
    verifica("SHA b final == SHA inicial", sha_b_antes == sha_b_pos_mult,
             "inicial=%s depois=%s" % (sha_b_antes[:16], sha_b_pos_mult[:16]))

    # --- 6. Alloc 0->0 no fim ---
    print("\n[6] Libertar tudo e confirmar pool limpo")
    del a, b, resultado_soma, resultado_mult
    torch.cuda.empty_cache()
    alloc_final = alloc_count()
    verifica("alloc final == 0", alloc_final == 0,
             "alloc=%d bytes" % alloc_final)

    # --- Resumo ---
    print("\n" + "=" * 70)
    print("  verificacoes: %d  PASS: %d  FAIL: %d"
          % (_total, _total - len(_falhas), len(_falhas)))
    if _falhas:
        print("  falhas: %s" % _falhas)
    print("=" * 70)

    if _falhas:
        print("CUDA1 FAIL")
        sys.exit(1)
    else:
        print("CUDA1 PASS")
        sys.exit(0)


if __name__ == "__main__":
    main()