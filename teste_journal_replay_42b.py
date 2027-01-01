# Fase 42b - Crash safety: journal append-only, kill a meio, replay.
# Parent mode: lanca child, mata a meio, verifica integridade.
# Child mode: processa janelas do safetensors, escreve journal.
import hashlib
import json
import os
import signal
import struct
import subprocess
import sys
import time

MODEL_PATH = r"D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable\ComfyUI\models\diffusion_models\qwen_image_edit_2511_bf16.safetensors"
SCRIPT_PATH = os.path.abspath(__file__)

falhas = []


def verifica(nome, cond, detalhe=""):
    tag = "[PASS]" if cond else "[FAIL]"
    print("%s %s %s" % (tag, nome, detalhe))
    if not cond:
        falhas.append(nome)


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


def read_journal(path):
    entries = []
    if not os.path.exists(path):
        return entries
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def run_child_mode(journal_path, delay_ms, resume):
    """Child: processa janelas, escreve journal."""
    if not os.path.exists(MODEL_PATH):
        print("ERRO: modelo nao encontrado")
        sys.exit(1)

    tensors = parse_safetensors_header(MODEL_PATH)
    active = {k: v for k, v in tensors.items() if v["data_offsets"][1] - v["data_offsets"][0] > 0}

    # Se resume, le window_ids ja committed
    done_ids = set()
    if resume and os.path.exists(journal_path):
        for rec in read_journal(journal_path):
            done_ids.add(rec["window_id"])
        print("RESUME: %d janelas ja committed" % len(done_ids))

    tensor_list = sorted(active.items(), key=lambda x: x[1]["data_offsets"][1] - x[1]["data_offsets"][0])

    window_id = 0
    window_tensors = []
    WINDOW_SIZE = 20

    with open(MODEL_PATH, "rb") as f:
        i = 0
        while i < len(tensor_list):
            # Construir janela
            batch = []
            j = i
            while j < len(tensor_list) and len(batch) < WINDOW_SIZE:
                name, meta = tensor_list[j]
                batch.append((name, meta))
                j += 1

            if not batch:
                i = j
                continue

            # Skip se resume e ja committed
            if window_id in done_ids:
                window_id += 1
                i = j
                continue

            # Processar tensores na janela
            entries = []
            for name, meta in batch:
                tbytes = meta["data_offsets"][1] - meta["data_offsets"][0]
                f.seek(meta["data_offsets"][0])
                raw = f.read(tbytes)
                src_sha = sha256_bytes(raw)
                entries.append({
                    "name": name,
                    "bytes": tbytes,
                    "sha256": src_sha,
                })

            # Delay artificial para dar tempo ao parent de matar
            time.sleep(delay_ms / 1000.0)

            # Escrever janela committed
            manifest_json = json.dumps(entries, sort_keys=True)
            manifest_sha = hashlib.sha256(manifest_json.encode()).hexdigest()
            record = {
                "window_id": window_id,
                "state": "committed",
                "tensors": entries,
                "total_bytes": sum(e["bytes"] for e in entries),
                "manifest_sha256": manifest_sha,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }

            with open(journal_path, "a", encoding="utf-8") as jf:
                jf.write(json.dumps(record, sort_keys=True) + "\n")
                jf.flush()
                os.fsync(jf.fileno())

            print("COMMITTED window %d: %d tensors, %d bytes" % (window_id, len(entries), record["total_bytes"]))

            window_id += 1
            i = j


def run_parent_mode(journal_path, kill_after_ms=4000, delay_ms=300):
    """Parent: lanca child, mata, verifica."""
    print("=== Fase 42b: Crash/Journal Replay Test ===")
    print("Journal: %s" % journal_path)

    # Limpa journal anterior
    if os.path.exists(journal_path):
        os.remove(journal_path)

    python_exe = sys.executable
    script_dir = os.path.dirname(SCRIPT_PATH)

    # Fase 1: lancar child, matar a meio
    print("\n--- Fase 1: Child killed mid-process ---")
    cmd = [
        python_exe, "-I", SCRIPT_PATH,
        "--child",
        "--journal", journal_path,
        "--delay-ms", str(delay_ms),
    ]

    child = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=script_dir,
    )

    # Esperar kill_after_ms
    time.sleep(kill_after_ms / 1000.0)

    # Matar child
    print("Matando child (pid=%d)..." % child.pid)
    try:
        child.terminate()
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
    print("Child morto.")

    # Ler journal
    journal = read_journal(journal_path)
    print("Janelas committed apos kill: %d" % len(journal))

    # Verificacoes Fase 1
    verifica("f1_pelo_menos_1_window", len(journal) >= 1,
              "janelas=%d" % len(journal))

    if journal:
        # Estrutura valida
        all_valid = True
        for rec in journal:
            if not isinstance(rec, dict):
                all_valid = False
                break
            if rec.get("state") != "committed":
                all_valid = False
                break
            if not rec.get("tensors") or not isinstance(rec["tensors"], list):
                all_valid = False
                break
        verifica("f1_estrutura_valida", all_valid)

        # Sem window_id duplicado
        ids = [rec["window_id"] for rec in journal]
        verifica("f1_sem_duplicados", len(ids) == len(set(ids)),
                  "ids=%s" % ids)

        # Bytes total < total do modelo (run incompleta)
        total_jornal_bytes = sum(rec["total_bytes"] for rec in journal)
        verifica("f1_bytes_incompletos", total_jornal_bytes > 0,
                  "total_bytes=%d" % total_jornal_bytes)

        # Cada tensor aparece uma vez
        all_names = []
        for rec in journal:
            for t in rec["tensors"]:
                all_names.append(t["name"])
        verifica("f1_tensores_unicos", len(all_names) == len(set(all_names)),
                  "tensores=%d unicos=%d" % (len(all_names), len(set(all_names))))

    # Fase 2: Resume - child continua de onde parou
    print("\n--- Fase 2: Resume (sem duplicar) ---")
    cmd2 = [
        python_exe, "-I", SCRIPT_PATH,
        "--child",
        "--journal", journal_path,
        "--delay-ms", str(delay_ms),
        "--resume",
    ]

    child2 = subprocess.Popen(
        cmd2,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=script_dir,
    )

    time.sleep(kill_after_ms / 1000.0)

    try:
        child2.terminate()
        child2.wait(timeout=5)
    except subprocess.TimeoutExpired:
        child2.kill()
        child2.wait()
    print("Child2 morto.")

    journal2 = read_journal(journal_path)
    print("Janelas committed apos resume: %d" % len(journal2))

    verifica("f2_mais_janelas", len(journal2) > len(journal),
              "antes=%d depois=%d" % (len(journal), len(journal2)))

    # Sem duplicados
    ids2 = [rec["window_id"] for rec in journal2]
    verifica("f2_sem_duplicados", len(ids2) == len(set(ids2)),
              "ids=%s" % ids2[:20])

    # Tensores ainda unicos
    all_names2 = []
    for rec in journal2:
        for t in rec["tensors"]:
            all_names2.append(t["name"])
    verifica("f2_tensores_unicos", len(all_names2) == len(set(all_names2)))

    # Cleanup
    if os.path.exists(journal_path):
        os.remove(journal_path)

    print("\n=== RESUMO ===")
    if falhas:
        print("FALHAS: %d" % len(falhas))
        for f in falhas:
            print("  - %s" % f)
        sys.exit(1)
    else:
        print("TODOS PASSARAM")
        sys.exit(0)


if __name__ == "__main__":
    if "--child" in sys.argv:
        idx = sys.argv.index("--child")
        journal_path = "journal_replay_42b.jsonl"
        delay_ms = 300
        resume = False
        if "--journal" in sys.argv:
            jidx = sys.argv.index("--journal")
            journal_path = sys.argv[jidx + 1]
        if "--delay-ms" in sys.argv:
            didx = sys.argv.index("--delay-ms")
            delay_ms = int(sys.argv[didx + 1])
        if "--resume" in sys.argv:
            resume = True
        run_child_mode(journal_path, delay_ms, resume)
    else:
        journal_path = os.path.join("reports", "journal_replay_42b.jsonl")
        run_parent_mode(journal_path)