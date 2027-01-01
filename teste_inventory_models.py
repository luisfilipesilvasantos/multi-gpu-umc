# Fase 15 — Recursive read-only inventory of ComfyUI models/ directory.
# Rules:
#   - NEVER write to D:\ (read-only)
#   - NEVER load/unpickle .ckpt/.pt/.pth/.bin files
#   - .safetensors: read header JSON only (first 8 bytes = length, then JSON)
#   - All paths stored relative to MODELS_ROOT
import json
import os
import struct
import sys
import time

MODELS_ROOT = r"D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable\ComfyUI\models"
REPORT_PATH = os.path.join("reports", "inventory_models_15.json")
LOG_PATH = os.path.join("reports", "teste_inventory_models_15.log")

EXTENSIONS = {
    ".safetensors", ".ckpt", ".pt", ".pth", ".bin",
    ".gguf", ".onnx", ".pkl", ".pickle", ".sft", ".engine",
}

PICKLE_RISK_EXTS = {".ckpt", ".pt", ".pth", ".bin", ".pkl", ".pickle"}

log_lines = []


def log(msg):
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line)
    log_lines.append(line)


def read_safetensors_header(path):
    """Read only the JSON header of a .safetensors file. Never loads tensors."""
    try:
        with open(path, "rb") as f:
            (header_len,) = struct.unpack("<Q", f.read(8))
            if header_len < 2 or header_len > 10 * 1024 * 1024:
                return None, "header_len_out_of_range:%d" % header_len
            header_bytes = f.read(header_len)
        header = json.loads(header_bytes.decode("utf-8"))
        tensor_names = [k for k in header if k != "__metadata__"]
        total_params = 0
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            shape = meta.get("shape", [])
            numel = 1
            for dim in shape:
                numel *= dim
            total_params += numel
        return {
            "tensor_count": len(tensor_names),
            "total_params": total_params,
            "dtypes": sorted(set(meta.get("dtype", "UNKNOWN") for k, meta in header.items() if k != "__metadata__")),
        }, None
    except Exception as e:
        return None, type(e).__name__ + ": " + str(e)[:100]


def classify_file(filename, size_bytes):
    ext = os.path.splitext(filename)[1].lower()
    if ext not in EXTENSIONS:
        return None
    risk = "high" if ext in PICKLE_RISK_EXTS else "none"
    return {
        "filename": filename,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "extension": ext,
        "pickle_risk": risk,
    }


def scan_dir(dirpath, rel_root):
    entries = []
    try:
        items = os.listdir(dirpath)
    except PermissionError:
        log("  SKIP (permission denied): %s" % rel_root)
        return entries
    except FileNotFoundError:
        return entries

    for name in sorted(items):
        full = os.path.join(dirpath, name)
        rel = os.path.relpath(full, rel_root).replace("\\", "/")
        try:
            if os.path.isdir(full):
                sub_entries = scan_dir(full, rel_root)
                entries.extend(sub_entries)
                # Record subdirectory
                try:
                    entries.append({
                        "_type": "dir",
                        "path": rel + "/",
                    })
                except Exception:
                    pass
                continue

            if not os.path.isfile(full):
                continue

            size = os.path.getsize(full)
            ext = os.path.splitext(name)[1].lower()

            if ext not in EXTENSIONS:
                continue

            entry = {
                "_type": "file",
                "path": rel,
                "size_bytes": size,
                "size_mb": round(size / (1024 * 1024), 2),
                "extension": ext,
                "pickle_risk": "high" if ext in PICKLE_RISK_EXTS else "none",
            }

            if ext == ".safetensors":
                hdr, err = read_safetensors_header(full)
                if hdr is not None:
                    entry["safetensors_header"] = hdr
                else:
                    entry["safetensors_header_error"] = err

            entries.append(entry)

        except PermissionError:
            log("  SKIP (permission denied): %s" % rel)
        except FileNotFoundError:
            pass
        except Exception as e:
            log("  ERROR on %s: %s" % (rel, type(e).__name__))

    return entries


def main():
    os.makedirs("reports", exist_ok=True)
    log("=== Fase 15: Recursive read-only inventory of models/ ===")
    log("Root: %s" % MODELS_ROOT)

    if not os.path.exists(MODELS_ROOT):
        log("ERROR: models root does not exist")
        sys.exit(1)

    entries = scan_dir(MODELS_ROOT, MODELS_ROOT)

    files = [e for e in entries if e["_type"] == "file"]
    dirs = [e for e in entries if e["_type"] == "dir"]

    # Build per-extension summary
    ext_summary = {}
    for f in files:
        ext = f["extension"]
        if ext not in ext_summary:
            ext_summary[ext] = {"count": 0, "total_bytes": 0, "pickle_risk": f["pickle_risk"]}
        ext_summary[ext]["count"] += 1
        ext_summary[ext]["total_bytes"] += f["size_bytes"]
        ext_summary[ext]["total_mb"] = round(ext_summary[ext]["total_bytes"] / (1024 * 1024), 2)

    # Per-subdirectory summary
    subdir_summary = {}
    for f in files:
        parts = f["path"].split("/")
        if len(parts) > 1:
            top = parts[0]
        else:
            top = "(root)"
        if top not in subdir_summary:
            subdir_summary[top] = {"count": 0, "total_bytes": 0}
        subdir_summary[top]["count"] += 1
        subdir_summary[top]["total_bytes"] += f["size_bytes"]
        subdir_summary[top]["total_mb"] = round(subdir_summary[top]["total_bytes"] / (1024 * 1024), 2)

    total_bytes = sum(f["size_bytes"] for f in files)

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models_root": MODELS_ROOT,
        "total_files": len(files),
        "total_dirs": len(dirs),
        "total_size_bytes": total_bytes,
        "total_size_gb": round(total_bytes / (1024 * 1024 * 1024), 2),
        "by_extension": ext_summary,
        "by_subdirectory": subdir_summary,
        "files": files,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as out:
        json.dump(report, out, indent=2)

    log("\n=== RESUMO ===")
    log("Total model files: %d" % len(files))
    log("Total size: %.2f GB" % (total_bytes / (1024 * 1024 * 1024)))
    log("\nBy extension:")
    for ext, info in sorted(ext_summary.items(), key=lambda x: -x[1]["total_bytes"]):
        log("  %s: %d files, %.2f GB, pickle_risk=%s" % (
            ext, info["count"], info["total_bytes"] / (1024 * 1024 * 1024), info["pickle_risk"]))

    log("\nBy subdirectory (top 10 by size):")
    for sub, info in sorted(subdir_summary.items(), key=lambda x: -x[1]["total_bytes"])[:10]:
        log("  %s: %d files, %.2f GB" % (sub, info["count"], info["total_bytes"] / (1024 * 1024 * 1024)))

    log("\nReport written: %s" % REPORT_PATH)
    sys.exit(0)


if __name__ == "__main__":
    main()