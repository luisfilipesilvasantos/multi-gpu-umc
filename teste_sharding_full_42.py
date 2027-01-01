# Fase 42 - Sharding/streaming completo do modelo qwen_image_edit_2511_bf16
# 1934 tensores, ~40.86 GB, janelas seguras por tier, journal append+fsync.
import hashlib
import json
import os
import struct
import sys
import time

import psutil
import torch

MODEL_PATH = r"D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable\ComfyUI\models\diffusion_models\qwen_image_edit_2511_bf16.safetensors"
JOURNAL_PATH = os.path.join("reports", "journal_shard_42.jsonl")
LOG_PATH = os.path.join("reports", "teste_sharding_full_42.log")

# Tier caps
GPU0_CAP_MAX = 3 * 1024 * 1024 * 1024  # 3 GiB hard cap
GPU1_CAP_MAX = 2 * 1024 * 1024 * 1024  # 2 GiB hard cap
RAM_CAP_BYTES = 1 * 1024 * 1024 * 1024
RESERVE_BYTES = 512 * 1024 * 1024  # 512 MiB reserva

falhas = []


def verifica(nome, cond, detalhe=""):
    tag = "[PASS]" if cond else "[FAIL]"
    print("%s %s %s" % (tag, nome, detalhe))
    if not cond:
        falhas.append(nome)


def log(msg):
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line)
    with open(LOG_PATH, "a", encoding="ascii", errors="replace") as f:
        f.write(line + "\n")


def parse_safetensors_header(path):
    """Le header JSON sem carregar o modelo. Retorna lista de dicts."""
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header_bytes = f.read(header_len)
    header = json.loads(header_bytes.decode("utf-8"))
    # Remove metadata keys
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        tensors[name] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": meta["data_offsets"],
        }
    return tensors


def dtype_to_torch(dt):
    mapping = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    return mapping.get(dt, torch.uint8)


def read_tensor_bytes(f, offset_start, offset_end):
    f.seek(offset_start)
    return f.read(offset_end - offset_start)


def get_free_vram(device_index):
    free, total = torch.cuda.mem_get_info(device_index)
    return free


def get_free_ram():
    vm = psutil.virtual_memory()
    return vm.available


def tier_cap(tier, device_index=None):
    if tier == "gpu0":
        free = get_free_vram(0) if torch.cuda.is_available() else 0
        return max(0, min(GPU0_CAP_MAX, int(0.70 * free) - RESERVE_BYTES))
    elif tier == "gpu1":
        free = get_free_vram(1) if torch.cuda.is_available() else 0
        return max(0, min(GPU1_CAP_MAX, int(0.70 * free) - RESERVE_BYTES))
    elif tier == "ram":
        free = get_free_ram()
        return max(0, min(RAM_CAP_BYTES, int(0.70 * free) - RESERVE_BYTES))
    return 0


def journal_append(record):
    os.makedirs(os.path.dirname(JOURNAL_PATH), exist_ok=True)
    line = json.dumps(record, sort_keys=True)
    with open(JOURNAL_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def main():
    log("=== Fase 42: Sharding completo %s ===" % MODEL_PATH)

    if not os.path.exists(MODEL_PATH):
        verifica("modelo_existe", False, "path nao encontrado: %s" % MODEL_PATH)
        sys.exit(1)

    file_size = os.path.getsize(MODEL_PATH)
    log("File size: %d bytes (%.2f GB)" % (file_size, file_size / (1024**3)))

    # Parse header
    tensors = parse_safetensors_header(MODEL_PATH)
    log("Tensors no header: %d" % len(tensors))

    # Filtra zero-byte
    active = {k: v for k, v in tensors.items() if v["data_offsets"][1] - v["data_offsets"][0] > 0}
    zero_byte = len(tensors) - len(active)
    log("Tensors ativos: %d (zero-byte ignorados: %d)" % (len(active), zero_byte))

    total_tensor_bytes = sum(v["data_offsets"][1] - v["data_offsets"][0] for v in active.values())
    log("Total bytes de tensores: %d (%.2f GB)" % (total_tensor_bytes, total_tensor_bytes / (1024**3)))

    # Baseline
    ram_baseline = get_free_ram()
    vram0_baseline = get_free_vram(0) if torch.cuda.is_available() else 0
    vram1_baseline = get_free_vram(1) if torch.cuda.is_available() else 0
    log("Baseline RAM free: %.2f GB" % (ram_baseline / (1024**3)))
    if torch.cuda.is_available():
        log("Baseline VRAM0 free: %.2f GB" % (vram0_baseline / (1024**3)))
        log("Baseline VRAM1 free: %.2f GB" % (vram1_baseline / (1024**3)))

    # Limpa journal anterior
    if os.path.exists(JOURNAL_PATH):
        os.remove(JOURNAL_PATH)

    # Ordena por tamanho (menores primeiro para melhor fitting)
    tensor_list = sorted(active.items(), key=lambda x: x[1]["data_offsets"][1] - x[1]["data_offsets"][0])

    # Estado
    processed_count = 0
    processed_bytes = 0
    mismatch_count = 0
    error_count = 0
    window_id = 0
    peak_vram0 = 0
    peak_vram1 = 0
    peak_ram_used = 0

    # tiers round-robin
    tier_cycle = ["gpu0", "gpu1", "ram"]
    tier_idx = 0

    log("=== Inicio do streaming de janelas ===")
    start_total = time.time()

    with open(MODEL_PATH, "rb") as f:
        i = 0
        while i < len(tensor_list):
            # Escolhe tier
            tier = tier_cycle[tier_idx % len(tier_cycle)]
            tier_idx += 1

            cap = tier_cap(tier)
            if cap <= 0:
                log("AVISO: cap=0 para tier %s, pulando tensor para RAM" % tier)
                tier = "ram"
                cap = tier_cap("ram")

            # Construir janela
            window_bytes = 0
            window_tensors = []
            j = i
            while j < len(tensor_list):
                name, meta = tensor_list[j]
                tbytes = meta["data_offsets"][1] - meta["data_offsets"][0]
                if window_bytes + tbytes > cap and window_tensors:
                    break
                window_tensors.append((name, meta, tbytes))
                window_bytes += tbytes
                j += 1
                # Limita a max 200 tensores por janela
                if len(window_tensors) >= 200:
                    break

            if not window_tensors:
                log("ERRO: janela vazia em posicao %d, pulando" % i)
                i += 1
                continue

            log("Janela %d: %d tensores, %d bytes, tier=%s" % (window_id, len(window_tensors), window_bytes, tier))
            win_start = time.time()

            entries = []
            win_ok = True

            for name, meta, tbytes in window_tensors:
                try:
                    raw = read_tensor_bytes(f, meta["data_offsets"][0], meta["data_offsets"][1])
                    src_sha = sha256_bytes(raw)

                    # Criar tensor CPU
                    dt = dtype_to_torch(meta["dtype"])
                    t_cpu = torch.frombuffer(bytearray(raw), dtype=dt).reshape(meta["shape"])

                    # H2D se tier e GPU
                    if tier in ("gpu0", "gpu1") and torch.cuda.is_available():
                        dev = "cuda:0" if tier == "gpu0" else "cuda:1"
                        t_gpu = t_cpu.to(dev)
                        if t_gpu.device.type == "cuda":
                            torch.cuda.synchronize(t_gpu.device.index)
                        # D2H readback
                        t_readback = t_gpu.cpu()
                    else:
                        t_readback = t_cpu.clone()

                    # Verificar SHA
                    rb_data = t_readback.contiguous().view(torch.uint8).numpy().tobytes()
                    rb_sha = sha256_bytes(rb_data)

                    if rb_sha != src_sha:
                        mismatch_count += 1
                        log("MISMATCH: %s src=%s dst=%s" % (name, src_sha[:16], rb_sha[:16]))
                        win_ok = False
                    else:
                        entries.append({
                            "name": name,
                            "bytes": tbytes,
                            "sha256": src_sha,
                            "tier": tier,
                        })

                    del t_cpu
                    if tier in ("gpu0", "gpu1") and torch.cuda.is_available():
                        del t_readback

                except Exception as e:
                    error_count += 1
                    log("ERRO tenso %s: %s" % (name, str(e)))
                    win_ok = False

                processed_count += 1
                processed_bytes += tbytes

            # Manifest da janela
            manifest_json = json.dumps(entries, sort_keys=True)
            manifest_sha = hashlib.sha256(manifest_json.encode()).hexdigest()

            # Journal
            record = {
                "window_id": window_id,
                "state": "committed",
                "tensors": entries,
                "total_bytes": sum(e["bytes"] for e in entries),
                "manifest_sha256": manifest_sha,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

            if win_ok:
                journal_append(record)
                log("Janela %d COMMITTED: %d tensores, %d bytes" % (window_id, len(entries), record["total_bytes"]))
            else:
                log("Janela %d FALHOU: %d tensores OK, %d falhas" % (window_id, len(entries), len(window_tensors) - len(entries)))

            # Free
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

            # Peak tracking
            if torch.cuda.is_available():
                vram0_used = vram0_baseline - get_free_vram(0)
                vram1_used = vram1_baseline - get_free_vram(1)
                peak_vram0 = max(peak_vram0, vram0_used)
                peak_vram1 = max(peak_vram1, vram1_used)
            ram_used = ram_baseline - get_free_ram()
            peak_ram_used = max(peak_ram_used, ram_used)

            win_elapsed = time.time() - win_start
            log("Janela %d tempo: %.2fs" % (window_id, win_elapsed))

            window_id += 1
            i = j

    total_elapsed = time.time() - start_total

    # Final summary
    log("=== RESUMO FINAL ===")
    log("Tensors processados: %d / %d" % (processed_count, len(active)))
    log("Bytes processados: %d / %d (%.2f%%)" % (processed_bytes, total_tensor_bytes, 100.0 * processed_bytes / max(1, total_tensor_bytes)))
    log("Mismatch count: %d" % mismatch_count)
    log("Error count: %d" % error_count)
    log("Janelas committed: %d" % window_id)
    log("Peak VRAM0 usado: %.2f GB" % (peak_vram0 / (1024**3)))
    log("Peak VRAM1 usado: %.2f GB" % (peak_vram1 / (1024**3)))
    log("Peak RAM usado: %.2f GB" % (peak_ram_used / (1024**3)))
    log("Tempo total: %.2fs" % total_elapsed)

    # Verificacoes
    verifica("todos_tensores_processados", processed_count == len(active),
              "processados=%d esperados=%d" % (processed_count, len(active)))
    verifica("bytes_completos", processed_bytes == total_tensor_bytes,
              "bytes=%d esperados=%d" % (processed_bytes, total_tensor_bytes))
    verifica("sem_mismatch", mismatch_count == 0, "mismatches=%d" % mismatch_count)
    verifica("sem_erros", error_count == 0, "erros=%d" % error_count)
    verifica("jornal_existe", os.path.exists(JOURNAL_PATH))

    if falhas:
        log("FALHAS: %d" % len(falhas))
        for f in falhas:
            log("  - %s" % f)
        sys.exit(1)
    else:
        log("TODOS PASSARAM")
        sys.exit(0)


if __name__ == "__main__":
    main()