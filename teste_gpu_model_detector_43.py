# Fase 43 - GPU model loader detector (user-mode only)
# Deep scan (open_files/memory_maps) is restricted to a target PID set:
#   NVML compute PIDs (nvidia-smi) + controlled child + coder processes.
# Each deep-scan runs in an isolated subprocess with a timeout so a native
# crash kills only the child, not the detector. All other processes get
# name/PID only. Crash / AccessDenied / timeout are recorded as not-visible.
# SEM kernel/minifilter/driver. SEM cmdline/env. SEM tocar/matar processos
# existentes (only the controlled child is spawned and terminated).
import ctypes
import json
import os
import subprocess
import sys
import time

import psutil

MODEL_PATH = r"D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable\ComfyUI\models\diffusion_models\qwen_image_edit_2511_bf16.safetensors"
LOG_PATH = os.path.join("reports", "teste_gpu_model_detector_43.log")
SNAPSHOT_PATH = os.path.join("reports", "gpu_model_detector_snapshot_43.json")
EVENTS_PATH = os.path.join("reports", "gpu_model_detector_events_43.jsonl")

MODEL_BASENAME = os.path.basename(MODEL_PATH)
MODEL_DIR = os.path.dirname(MODEL_PATH)

DEEP_SCAN_TIMEOUT_S = 10
DEEP_SCAN_EXE_NAMES = {
    "python.exe", "python3.exe", "node.exe", "git.exe", "bash.exe",
    "claude.exe", "cmd.exe", "powershell.exe", "pwsh.exe", "llama-server.exe",
}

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


def events_append(record):
    os.makedirs(os.path.dirname(EVENTS_PATH), exist_ok=True)
    with open(EVENTS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def query_nvidia_smi():
    """Retorna lista de dicts {pid, gpu_name, used_memory} via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        "--query-compute-apps=pid,gpu_name,used_memory",
        "--format=csv,noheader",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except Exception as e:
        return [], str(e)

    rows = []
    for line in r.stdout.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        pid_str = parts[0].strip()
        gpu_name = parts[1].strip() if len(parts) > 1 else "unknown"
        used_mem_str = parts[2].strip() if len(parts) > 2 else "N/A"

        try:
            pid = int(pid_str)
        except ValueError:
            continue

        # Parse used_memory like "1234 MiB" or "[N/A]"
        used_mem_bytes = None
        if used_mem_str and used_mem_str != "[N/A]" and "MiB" in used_mem_str:
            try:
                mi_b = int(used_mem_str.replace("MiB", "").strip())
                used_mem_bytes = mi_b * 1024 * 1024
            except ValueError:
                pass

        rows.append({
            "pid": pid,
            "gpu_name": gpu_name,
            "used_mem_bytes": used_mem_bytes,
            "used_mem_raw": used_mem_str,
        })
    return rows, ""


def run_deep_scan(pid, model_basename):
    """Child mode: deep-scan a single PID. Called in isolated subprocess."""
    try:
        proc = psutil.Process(pid)
        result = {
            "pid": pid,
            "open_files_visible": [],
            "memory_maps_visible": [],
            "open_files_error": None,
            "memory_maps_error": None,
        }

        # open_files
        try:
            for f in proc.open_files():
                if model_basename.lower() in f.path.lower():
                    result["open_files_visible"].append(f.path)
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            result["open_files_error"] = "access_denied"
        except Exception as e:
            result["open_files_error"] = type(e).__name__

        # memory_maps
        try:
            for m in proc.memory_maps():
                if model_basename.lower() in m.path.lower():
                    result["memory_maps_visible"].append(m.path)
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            result["memory_maps_error"] = "access_denied"
        except Exception as e:
            result["memory_maps_error"] = type(e).__name__

        # Output JSON result
        print(json.dumps(result))
    except psutil.NoSuchProcess:
        print(json.dumps({"pid": pid, "error": "no_such_process"}))
    except Exception as e:
        print(json.dumps({"pid": pid, "error": type(e).__name__}))


def deep_scan_pid(pid, model_basename):
    """Spawn isolated subprocess to deep-scan a PID. Returns result or crash info."""
    script_path = os.path.abspath(__file__)
    cmd = [sys.executable, "-I", script_path, "--deep-scan", str(pid), model_basename]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=DEEP_SCAN_TIMEOUT_S
        )

        if result.returncode != 0:
            return {
                "pid": pid,
                "error": "subprocess_crash",
                "returncode": result.returncode,
                "stderr": result.stderr[:200] if result.stderr else None
            }

        # Parse JSON output
        scan_result = json.loads(result.stdout)
        scan_result["_isolated"] = True
        return scan_result

    except subprocess.TimeoutExpired:
        return {
            "pid": pid,
            "error": "timeout",
            "timeout_s": DEEP_SCAN_TIMEOUT_S
        }
    except Exception as e:
        return {
            "pid": pid,
            "error": "subprocess_error",
            "error_type": type(e).__name__
        }


def scan_process(proc, smi_rows, smi_error, nvidia_pids, child_pid):
    """Scan um processo: PID, exe basename, start_time, model file detection, GPU info.
    Deep-scan is only called for NVML compute PIDs, controlled child, or coder processes."""
    pid = proc.pid

    # Exe basename (seguro, sem cmdline/env)
    try:
        exe_path = proc.exe()
        exe_name = os.path.basename(exe_path) if exe_path else "unknown"
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        exe_name = "unknown"
        exe_path = None

    # Start time
    try:
        start_ts = proc.create_time()
        start_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start_ts))
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        start_iso = None
        start_ts = 0

    # Determine if this PID should get a deep scan
    is_target = (
        pid in nvidia_pids or  # NVML compute PID
        (child_pid is not None and pid == child_pid) or  # controlled child
        (exe_name in DEEP_SCAN_EXE_NAMES)  # coder process
    )

    # Model file detection
    if is_target:
        file_scan = deep_scan_pid(pid, MODEL_BASENAME)
    else:
        file_scan = {
            "open_files_visible": [],
            "memory_maps_visible": [],
            "open_files_error": "not_scanned",
            "memory_maps_error": "not_scanned",
        }

    has_model_file = bool(file_scan["open_files_visible"] or file_scan["memory_maps_visible"])

    # GPU info from nvidia-smi
    gpu_info = []
    for row in smi_rows:
        if row["pid"] == pid:
            gpu_info.append(row)

    has_gpu = len(gpu_info) > 0

    # Score: 0=not related, 1=partial, 2=model file only, 3=GPU only, 4=both
    if has_model_file and has_gpu:
        score = 4
        reasons = ["model_file_visible", "gpu_compute_app"]
    elif has_model_file:
        score = 2
        reasons = ["model_file_visible"]
    elif has_gpu:
        score = 1
        reasons = ["gpu_compute_app_only"]
    else:
        score = 0
        reasons = ["no_model_file_no_gpu"]

    return {
        "pid": pid,
        "exe_name": exe_name,
        "start_time": start_iso,
        "start_ts": start_ts,
        "model_file_visible": has_model_file,
        "open_files_matches": file_scan["open_files_visible"],
        "memory_maps_matches": file_scan["memory_maps_visible"],
        "open_files_error": file_scan["open_files_error"],
        "memory_maps_error": file_scan["memory_maps_error"],
        "gpu_info": gpu_info,
        "has_gpu": has_gpu,
        "score": score,
        "reasons": reasons,
    }


def build_snapshot(smi_rows, smi_error, child_pid=None):
    """Enumerar todos os processos e construir snapshot."""
    # Compute target PID set for deep scans
    nvidia_pids = {row["pid"] for row in smi_rows}
    log("Target PIDs for deep scan: %d NVML + child=%s + coder exe names" % (
        len(nvidia_pids), child_pid))

    procs = []
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pid = proc.info["pid"]
            scanned = scan_process(proc, smi_rows, smi_error, nvidia_pids, child_pid)
            procs.append(scanned)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        except Exception:
            continue

    # Sort by score descending
    procs.sort(key=lambda x: (-x["score"], x["pid"]))

    snapshot = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "nvidia_smi_error": smi_error,
        "total_processes": len(procs),
        "processes_with_gpu": sum(1 for p in procs if p["has_gpu"]),
        "processes_with_model_file": sum(1 for p in procs if p["model_file_visible"]),
        "processes_score_4": sum(1 for p in procs if p["score"] == 4),
        "model_target": MODEL_BASENAME,
        "model_path_redacted": MODEL_DIR,  # only dir, not full path
        "processes": procs,
    }
    return snapshot


def run_detector(label, child_pid=None):
    log("=== %s ===" % label)
    smi_rows, smi_error = query_nvidia_smi()
    log("nvidia-smi compute apps: %d rows, error=%s" % (len(smi_rows), smi_error or "none"))

    snapshot = build_snapshot(smi_rows, smi_error, child_pid)

    # Save snapshot
    os.makedirs(os.path.dirname(SNAPSHOT_PATH), exist_ok=True)
    with open(SNAPSHOT_PATH, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2, sort_keys=True)

    # Events: log processes with score > 0
    for p in snapshot["processes"]:
        if p["score"] > 0:
            events_append({
                "event": "gpu_model_detection",
                "label": label,
                "timestamp": snapshot["timestamp"],
                "pid": p["pid"],
                "exe_name": p["exe_name"],
                "start_time": p["start_time"],
                "score": p["score"],
                "reasons": p["reasons"],
                "model_file_visible": p["model_file_visible"],
                "has_gpu": p["has_gpu"],
                "gpu_info": p["gpu_info"],
            })

    log("Snapshot saved: %d processes, %d with GPU, %d with model file" % (
        snapshot["total_processes"],
        snapshot["processes_with_gpu"],
        snapshot["processes_with_model_file"],
    ))
    log("Score 4 (model+GPU): %d" % snapshot["processes_score_4"])

    return snapshot


# =============================================================================
# Test 1: Controlled child process
# =============================================================================
def run_child_hold():
    """Child mode: abre o modelo read-only, aloca tensor pequeno na GPU, espera."""
    import torch

    log("[CHILD] Opening model read-only: %s" % MODEL_BASENAME)

    # Read-only open and keep handle open for detection
    f = open(MODEL_PATH, "rb")
    (header_len,) = struct.unpack("<Q", f.read(8))
    log("[CHILD] Read header, keeping file handle open, pid=%d" % os.getpid())

    # Allocate small tensor on GPU (within safe cap)
    if torch.cuda.is_available():
        t = torch.zeros(1024, 1024, dtype=torch.float16, device="cuda:0")
        torch.cuda.synchronize(0)
        log("[CHILD] Allocated tensor on cuda:0")

    # Hold for detection (file handle stays open)
    time.sleep(30)

    f.close()
    log("[CHILD] Exiting.")


if __name__ == "__main__":
    if "--child" in sys.argv:
        import struct
        run_child_hold()
        sys.exit(0)

    if "--deep-scan" in sys.argv:
        idx = sys.argv.index("--deep-scan")
        if idx + 2 < len(sys.argv):
            pid = int(sys.argv[idx + 1])
            model_basename = sys.argv[idx + 2]
            run_deep_scan(pid, model_basename)
        sys.exit(0)

    os.makedirs("reports", exist_ok=True)
    # Truncate log
    with open(LOG_PATH, "w") as f:
        pass

    log("=== Fase 43: GPU Model Loader Detector (user-mode) ===")
    log("Model target: %s" % MODEL_BASENAME)

    # --- Test 1: Snapshot BEFORE spawning child ---
    snap_before = run_detector("pre_child_snapshot")

    # --- Test 2: Snapshot existing coder processes (read-only) ---
    log("\n--- Test 2: Existing process snapshot (no touch) ---")
    # Already captured in snap_before
    coder_pids = []
    for p in snap_before["processes"]:
        if p["exe_name"] and p["exe_name"] not in ("python.exe", "python3.exe"):
            coder_pids.append(p)
    log("Non-Python processes captured: %d" % len(coder_pids))
    # Report top 5 by score
    top = sorted(coder_pids, key=lambda x: -x["score"])[:5]
    for p in top:
        log("  PID %d exe=%s score=%d reasons=%s gpu=%d model_file=%d" % (
            p["pid"], p["exe_name"], p["score"], p["reasons"],
            int(p["has_gpu"]), int(p["model_file_visible"])))

    # --- Test 1: Spawn controlled child ---
    log("\n--- Test 1: Controlled child process ---")
    script_path = os.path.abspath(__file__)
    child = subprocess.Popen(
        [sys.executable, "-I", script_path, "--child"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    log("Child spawned: pid=%d" % child.pid)

    # Give child time to open model and allocate GPU tensor
    time.sleep(5)

    # Snapshot DURING child run (pass child_pid so it gets deep-scanned)
    snap_during = run_detector("child_during_snapshot", child_pid=child.pid)

    # Find the child in the snapshot
    child_found = None
    for p in snap_during["processes"]:
        if p["pid"] == child.pid:
            child_found = p
            break

    verifica("child_encontrado_no_snapshot", child_found is not None,
              "pid=%d found=%s" % (child.pid, child_found is not None))

    if child_found:
        verifica("child_model_file_visivel", child_found["model_file_visible"],
                  "open_files=%s maps=%s" % (
                      child_found["open_files_matches"],
                      child_found["memory_maps_matches"]))
        verifica("child_gpu_visivel", child_found["has_gpu"],
                  "gpu_info=%s" % child_found["gpu_info"])
        verifica("child_score_4", child_found["score"] == 4,
                  "score=%d reasons=%s" % (child_found["score"], child_found["reasons"]))
    else:
        verifica("child_model_file_visivel", False, "child not in snapshot")
        verifica("child_gpu_visivel", False, "child not in snapshot")
        verifica("child_score_4", False, "child not in snapshot")

    # Kill ONLY the controlled child
    log("Killing controlled child pid=%d" % child.pid)
    try:
        child.terminate()
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()

    # Confirm disappearance
    time.sleep(2)
    snap_after = run_detector("post_child_snapshot")

    child_gone = True
    for p in snap_after["processes"]:
        if p["pid"] == child.pid:
            child_gone = False
            break

    verifica("child_desaparecido", child_gone,
              "child pid=%d gone=%s" % (child.pid, child_gone))

    # --- Summary ---
    log("\n=== RESUMO ===")
    log("Score 4 pre-child: %d" % snap_before["processes_score_4"])
    log("Score 4 during-child: %d" % snap_during["processes_score_4"])
    log("Score 4 post-child: %d" % snap_after["processes_score_4"])

    if falhas:
        log("FALHAS: %d" % len(falhas))
        for f_name in falhas:
            log("  - %s" % f_name)
        sys.exit(1)
    else:
        log("TODOS PASSARAM")
        sys.exit(0)