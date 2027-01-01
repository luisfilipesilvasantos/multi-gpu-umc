# Fase 44 - Chunk transfer benchmark: 1-byte vs 2-byte vs aligned-grouped.
# Goal: quantify per-chunk overhead and throughput for byte-oriented vs
# chunked transfers, with SHA-256 reassembly verification.
# SEM quantizar/alterar modelo. SEM kernel driver. SEM D:\.
import hashlib
import json
import os
import time

import numpy as np

LOG_PATH = os.path.join("reports", "teste_chunk_transfer_44.log")
REPORT_PATH = os.path.join("reports", "chunk_transfer_44.json")

# Bounded chunk count per config (16 MB source, chunk sizes below)
SOURCE_BYTES = 16 * 1024 * 1024
# Per-chunk overhead measured over a bounded number of chunks per config
CHUNKS_PER_CONFIG = 200000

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


def sha256_hex(data):
    return hashlib.sha256(bytes(data)).hexdigest()


def benchmark_chunk_size(chunk_size, source):
    """Measure per-chunk overhead for a given chunk size over bounded chunks."""
    source_sha = sha256_hex(source.tobytes())
    n_chunks = min(CHUNKS_PER_CONFIG, SOURCE_BYTES // chunk_size)
    if n_chunks < 1:
        return None

    reassembly = bytearray(n_chunks * chunk_size)
    checksums = []

    t0 = time.perf_counter()
    for i in range(n_chunks):
        pos = i * chunk_size
        chunk_len = min(chunk_size, SOURCE_BYTES - pos)
        chunk = source[pos:pos + chunk_len]
        reassembly[pos:pos + chunk_len] = chunk.tobytes()
        checksums.append(sha256_hex(chunk.tobytes()))
    t1 = time.perf_counter()

    total_s = t1 - t0
    per_chunk_s = total_s / n_chunks
    bytes_transferred = n_chunks * chunk_size
    throughput_mbps = (bytes_transferred / total_s) / (1024 * 1024) if total_s > 0 else 0

    # Verify reassembly integrity: hash same byte range from source
    reassembled_sha = sha256_hex(reassembly[:bytes_transferred])
    source_prefix = source[:bytes_transferred].tobytes()
    source_range_sha = sha256_hex(source_prefix)
    sha_match = (reassembled_sha == source_range_sha)

    return {
        "chunk_size": chunk_size,
        "chunks": n_chunks,
        "total_time_s": total_s,
        "per_chunk_us": per_chunk_s * 1e6,
        "throughput_mbps": throughput_mbps,
        "sha256_source_prefix": source_range_sha[:32],
        "sha256_reassembled_prefix": reassembled_sha[:32],
        "sha_match": sha_match,
    }


def main():
    os.makedirs("reports", exist_ok=True)
    with open(LOG_PATH, "w") as f:
        pass

    log("=== Fase 44: Chunk transfer benchmark ===")
    log("Goal: 1-byte vs 2-byte vs aligned-grouped overhead and SHA verification")
    log("Source: %d MB random bytes" % (SOURCE_BYTES // (1024 * 1024)))

    rng = np.random.default_rng(42)
    source = rng.integers(0, 256, size=SOURCE_BYTES, dtype=np.uint8)

    results = []
    configs = [
        (1, "1-byte"),
        (2, "2-byte"),
        (4, "4-byte aligned"),
        (64, "64-byte (PCIe TLP typical)"),
        (4096, "4KB (page-aligned)"),
        (1024 * 1024, "1MB (bulk)"),
    ]

    for size, label in configs:
        log("\n--- Benchmark: %s chunks ---" % label)
        res = benchmark_chunk_size(size, source)
        if res is None:
            log("  SKIP: too few chunks")
            continue
        results.append(res)
        log("  chunks=%d per_chunk=%.2fus total=%.3fs mbps=%.1f sha_match=%s" % (
            res["chunks"], res["per_chunk_us"], res["total_time_s"],
            res["throughput_mbps"], res["sha_match"]))

    # --- Verification: all SHA256 must match ---
    log("\n--- Verification ---")
    for r in results:
        verifica("chunk_%s_sha_match" % r["chunk_size"], r["sha_match"],
                  "source=%s reassembled=%s" % (
                      r["sha256_source_prefix"][:16], r["sha256_reassembled_prefix"][:16]))

    # --- Analysis ---
    log("\n=== Analysis ===")
    base = results[0]
    log("1-byte per-chunk overhead: %.2fus (baseline)" % base["per_chunk_us"])
    for r in results[1:]:
        improvement = base["per_chunk_us"] / r["per_chunk_us"] if r["per_chunk_us"] > 0 else 0
        log("%d-byte per-chunk overhead: %.2fus (%.1fx faster per chunk)" % (
            r["chunk_size"], r["per_chunk_us"], improvement))

    # --- Save report ---
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_bytes": SOURCE_BYTES,
        "chunks_per_config": CHUNKS_PER_CONFIG,
        "results": results,
        "recommendation": "Use >=4KB chunks for bulk transfer; 64B for PCIe TLP alignment; avoid 1-2B chunks",
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    log("\nReport written: %s" % REPORT_PATH)

    if falhas:
        log("FALHAS: %d" % len(falhas))
        sys.exit(1)
    else:
        log("TODOS PASSARAM")
        sys.exit(0)


if __name__ == "__main__":
    import sys
    main()