# Fase 42c - Migration subset: GPU0->GPU1 and GPU1->RAM with SHA verify
import hashlib
import json
import os
import struct
import sys
import time

import torch

MODEL_PATH = r"D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable\ComfyUI\models\diffusion_models\qwen_image_edit_2511_bf16.safetensors"
LOG_PATH = os.path.join("reports", "teste_migration_42c.log")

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
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header_bytes = f.read(header_len)
    header = json.loads(header_bytes.decode("utf-8"))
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


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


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


def main():
    log("=== Fase 42c: Migration subset ===")

    if not os.path.exists(MODEL_PATH):
        verifica("modelo_existe", False, "path nao encontrado")
        sys.exit(1)

    tensors = parse_safetensors_header(MODEL_PATH)
    active = {k: v for k, v in tensors.items() if v["data_offsets"][1] - v["data_offsets"][0] > 0}

    # Select small tensors for migration test
    tensor_list = sorted(active.items(), key=lambda x: x[1]["data_offsets"][1] - x[1]["data_offsets"][0])
    sample = tensor_list[:50]  # First 50 small tensors

    log("Sample: %d tensors for migration test" % len(sample))

    # Test 1: GPU0 -> GPU1
    log("\n--- Migration GPU0 -> GPU1 ---")
    gpu0_migrated = 0
    gpu0_verified = 0

    for name, meta in sample[:25]:
        tbytes = meta["data_offsets"][1] - meta["data_offsets"][0]
        dt = dtype_to_torch(meta["dtype"])

        with open(MODEL_PATH, "rb") as f:
            f.seek(meta["data_offsets"][0])
            raw = f.read(tbytes)
            src_sha = sha256_bytes(raw)

        # Load to GPU0
        t_cpu = torch.frombuffer(bytearray(raw), dtype=dt).reshape(meta["shape"])
        t_gpu0 = t_cpu.to("cuda:0") if torch.cuda.is_available() else None

        if t_gpu0 is not None:
            torch.cuda.synchronize(0)
            gpu0_migrated += 1

            # Migrate to GPU1
            t_gpu1 = t_gpu0.to("cuda:1")
            torch.cuda.synchronize(1)

            # Readback and verify
            t_readback = t_gpu1.cpu()
            rb_data = t_readback.contiguous().view(torch.uint8).numpy().tobytes()
            rb_sha = sha256_bytes(rb_data)

            if rb_sha == src_sha:
                gpu0_verified += 1
                log("  OK %s: %d bytes" % (name, tbytes))
            else:
                log("  MISMATCH %s: src=%s dst=%s" % (name, src_sha[:16], rb_sha[:16]))

            del t_gpu0, t_gpu1, t_readback

        torch.cuda.empty_cache()

    verifica("gpu0_gpu1_migrated", gpu0_migrated > 0, "migrated=%d" % gpu0_migrated)
    verifica("gpu0_gpu1_verified", gpu0_migrated == gpu0_verified,
              "migrated=%d verified=%d" % (gpu0_migrated, gpu0_verified))

    # Test 2: GPU1 -> RAM
    log("\n--- Migration GPU1 -> RAM ---")
    gpu1_migrated = 0
    gpu1_verified = 0

    for name, meta in sample[25:50]:
        tbytes = meta["data_offsets"][1] - meta["data_offsets"][0]
        dt = dtype_to_torch(meta["dtype"])

        with open(MODEL_PATH, "rb") as f:
            f.seek(meta["data_offsets"][0])
            raw = f.read(tbytes)
            src_sha = sha256_bytes(raw)

        # Load to GPU1
        t_cpu = torch.frombuffer(bytearray(raw), dtype=dt).reshape(meta["shape"])
        t_gpu1 = t_cpu.to("cuda:1") if torch.cuda.is_available() else None

        if t_gpu1 is not None:
            torch.cuda.synchronize(1)
            gpu1_migrated += 1

            # Migrate to RAM
            t_ram = t_gpu1.cpu()
            rb_data = t_ram.contiguous().view(torch.uint8).numpy().tobytes()
            rb_sha = sha256_bytes(rb_data)

            if rb_sha == src_sha:
                gpu1_verified += 1
                log("  OK %s: %d bytes" % (name, tbytes))
            else:
                log("  MISMATCH %s: src=%s dst=%s" % (name, src_sha[:16], rb_sha[:16]))

            del t_gpu1, t_ram

        torch.cuda.empty_cache()

    verifica("gpu1_ram_migrated", gpu1_migrated > 0, "migrated=%d" % gpu1_migrated)
    verifica("gpu1_ram_verified", gpu1_migrated == gpu1_verified,
              "migrated=%d verified=%d" % (gpu1_migrated, gpu1_verified))

    # Summary
    log("\n=== RESUMO ===")
    log("GPU0->GPU1: %d migrated, %d verified" % (gpu0_migrated, gpu0_verified))
    log("GPU1->RAM: %d migrated, %d verified" % (gpu1_migrated, gpu1_verified))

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