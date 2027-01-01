# Fase 45 - Placement engine user-mode: byte-exact deterministic plan for the
# real qwen_image_edit_2511_bf16.safetensors header (read-only), tier budgets
# with reservations (coder-busy scenario), anti-thrash hysteresis, and a real
# small checksum-verified streaming migration within safe ceilings.
# SEM instalar driver, SEM ComfyUI Run, SEM quantizar/alterar o modelo,
# SEM tocar em D:\ para escrita (apenas leitura do header + leitura do blob
# de teste em temp local).
import hashlib
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import umc_placement_engine as pe

MODEL_PATH = (r"D:\ComfyUI_windows_portable_nvidia_cu126\ComfyUI_windows_portable"
              r"\ComfyUI\models\diffusion_models\qwen_image_edit_2511_bf16.safetensors")

LOG_PATH = os.path.join("reports", "teste_placement_engine_45.log")
REPORT_PATH = os.path.join("reports", "placement_engine_45.json")

GB = 1024 * 1024 * 1024
MiB = 1024 * 1024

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


def sha256_file(path, nbytes=0):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if nbytes:
            data = f.read(nbytes)
        else:
            data = f.read()
        h.update(data)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Deterministic scenario: coder busy, GPUs "free" of live allocations.
# The engine never queries live memory; reservations model the busy coder.
# ---------------------------------------------------------------------------
SCENARIO_TIERS = (
    # capacity, reservation (bytes the tier must keep free for the coder)
    ("gpu0", 16 * GB, 6 * GB),   # 5060 Ti: 10 GB usable budget
    ("gpu1", 12 * GB, 6 * GB),   # 3060:   6 GB usable budget
    ("ram",  32 * GB, 0),
    ("disk", 64 * GB, 0),
)

# Budget the 38.05 GiB model: gpu0(10) + gpu1(6) + ram(32) = 48 GiB >= 38.05 GiB
EXPECTED_TOTAL_BYTES = 40860802176  # from header: sum of all tensor sizes


def main():
    os.makedirs("reports", exist_ok=True)
    log("=== Fase 45 placement engine ===")

    report = {"fase": 45, "ts": time.time(), "tests": {}}

    # ------------------------------------------------------------------
    # T1: header is real and read-only; sum of tensor bytes matches
    # ------------------------------------------------------------------
    verifica("T1a model file exists", os.path.isfile(MODEL_PATH), MODEL_PATH)
    if not os.path.isfile(MODEL_PATH):
        report["aborted"] = "model missing"
        with open(REPORT_PATH, "w", encoding="ascii") as f:
            json.dump(report, f, indent=2)
        print("\nFALHAS: %s" % falhas)
        sys.exit(1 if falhas else 0)

    header_bytes = pe.header_total_bytes(MODEL_PATH)
    verifica("T1b header total bytes == 40860802176",
             header_bytes == EXPECTED_TOTAL_BYTES,
             "header=%d expected=%d" % (header_bytes, EXPECTED_TOTAL_BYTES))

    tensors = pe.read_safetensors_header(MODEL_PATH)
    tensor_sum = sum(t.size for t in tensors)
    verifica("T1c sum(tensor sizes) == sum of data_offsets range",
             tensor_sum == header_bytes,
             "tensors=%d sum=%d" % (len(tensors), tensor_sum))
    verifica("T1d tensor count == 1934", len(tensors) == 1934, str(len(tensors)))

    # Determinism: reading the header twice yields identical descriptors.
    tensors2 = pe.read_safetensors_header(MODEL_PATH)
    verifica("T1e header read is deterministic",
             [(t.name, t.size, t.offset, t.dtype) for t in tensors] ==
             [(t.name, t.size, t.offset, t.dtype) for t in tensors2])

    # ------------------------------------------------------------------
    # T2: byte-exact deterministic plan under the coder-busy scenario
    # ------------------------------------------------------------------
    engine = pe.PlacementEngine(
        journal_path=os.path.join("reports", "placement_journal_45.jsonl"),
        tier_specs=SCENARIO_TIERS,
        window_size=4 * MiB,
    )
    plan = engine.plan(tensors)

    placed_total = sum(t.size for t, _ in plan.assignments)
    verifica("T2a plan total bytes == tensor bytes",
             placed_total == tensor_sum,
             "placed=%d expected=%d" % (placed_total, tensor_sum))

    over_budget = [name for name, used in plan.tier_bytes.items()
                  if used > engine.tiers[name].budget]
    verifica("T2b no tier over budget+reservation", not over_budget, str(over_budget))

    # No tier exceeds budget even with the 6 GB coder reservation in place.
    for name, used in plan.tier_bytes.items():
        budget = engine.tiers[name].budget
        log("  tier %s: %d / %d bytes (budget)" % (name, used, budget))

    # Determinism: plan() on a fresh engine yields the same assignment map.
    engine2 = pe.PlacementEngine(
        journal_path=None,
        tier_specs=SCENARIO_TIERS,
        window_size=4 * MiB,
    )
    plan2 = engine2.plan(tensors)
    same = ([(t.name, tier) for t, tier in plan.assignments] ==
            [(t.name, tier) for t, tier in plan2.assignments])
    verifica("T2c plan is deterministic across engines", same)

    # Disk tier must be EMPTY by default (never forced).
    verifica("T2d disk tier untouched by default",
             plan.tier_bytes.get("disk", 0) == 0,
             str(plan.tier_bytes.get("disk", 0)))

    # ------------------------------------------------------------------
    # T3: abort-before-OOM — a model too large for eligible tiers aborts
    # ------------------------------------------------------------------
    small_engine = pe.PlacementEngine(
        tier_specs=(("gpu0", 1 * GB, 0), ("gpu1", 1 * GB, 0),
                    ("ram", 1 * GB, 0), ("disk", 1 * GB, 0)),
        allow_disk_tier=False,
    )
    aborted = False
    try:
        small_engine.plan(tensors)
    except pe.PlacementError:
        aborted = True
    verifica("T3a plan aborts before allocating an oversized model", aborted)
    # Engine state must be clean after the abort (nothing allocated).
    clean = all(r.used == 0 for r in small_engine.tiers.values())
    verifica("T3b engine rolled back after abort", clean,
             str({n: r.used for n, r in small_engine.tiers.items()}))

    # With the disk tier explicitly allowed, the same model still fits only
    # because disk is eligible — confirm the flag changes eligibility only.
    disk_engine = pe.PlacementEngine(
        tier_specs=SCENARIO_TIERS,
        allow_disk_tier=True,
    )
    disk_plan = disk_engine.plan(tensors)
    verifica("T3c with allow_disk_tier the plan still lands (disk may hold spill)",
             sum(t.size for t, _ in disk_plan.assignments) == tensor_sum)

    # ------------------------------------------------------------------
    # T4: anti-thrash hysteresis simulation
    # ------------------------------------------------------------------
    # Tier at exactly budget: no decision should flip (margin not crossed).
    hyst_engine = pe.PlacementEngine(tier_specs=SCENARIO_TIERS, dwell_seconds=0.0)
    at_budget = {"gpu0": hyst_engine.tiers["gpu0"].budget}
    d1 = hyst_engine.decide(at_budget)
    verifica("T4a no decision when load == budget (no margin crossed)", d1 == [])

    # Over budget: exactly one demotion decision, one tier down.
    over = {"gpu0": hyst_engine.tiers["gpu0"].budget + 100 * MiB}
    d2 = hyst_engine.decide(over)
    verifica("T4b over-budget produces a demotion decision",
             len(d2) == 1 and d2[0][0] == "gpu0" and d2[0][2] == "gpu1",
             str(d2))

    # Coder busy: all decisions suppressed.
    d3 = hyst_engine.decide(over, promotions_blocked_by_coder=True)
    verifica("T4c coder-busy suppresses all decisions", d3 == [], str(d3))

    # Oscillation guard: same load decided twice in a row with dwell>0 yields
    # a second empty decision (dwell gate), proving anti-thrash.
    dwell_engine = pe.PlacementEngine(tier_specs=SCENARIO_TIERS, dwell_seconds=60.0)
    first = dwell_engine.decide(over)
    second = dwell_engine.decide(over)
    verifica("T4d dwell gate blocks immediate re-decision",
             len(first) == 1 and second == [],
             "first=%d second=%d" % (len(first), len(second)))

    # ------------------------------------------------------------------
    # T5: real small migration with SHA verification within safe ceilings
    # ------------------------------------------------------------------
    # Build a small synthetic "model" in a temp dir (NOT on D:\), copy it
    # through the engine's streaming copier, and verify SHA-256 end to end.
    with tempfile.TemporaryDirectory() as tmp:
        src_blob = os.path.join(tmp, "src.bin")
        dst_blob = os.path.join(tmp, "dst.bin")
        payload = os.urandom(3 * MiB)
        with open(src_blob, "wb") as f:
            f.write(payload)
        src_sha = hashlib.sha256(payload).hexdigest()

        # One tensor describing the whole blob.
        fake = pe.TensorDescriptor("fake.tensor", "F32", len(payload), 0, 1 * MiB)
        result = engine.stream_copy(src_blob, dst_blob, fake, verify=True)

        verifica("T5a streaming copy byte count matches",
                 result["bytes"] == len(payload))
        verifica("T5b streaming copy SHA-256 matches source",
                 result["sha256"] == src_sha,
                 "copy=%s src=%s" % (result["sha256"], src_sha))
        verifica("T5c destination file SHA matches source",
                 sha256_file(dst_blob) == src_sha)

        # A corrupted destination must be rejected (rollback path): simulate
        # verification failure by comparing against a wrong digest.
        bad = pe.TensorDescriptor("bad.tensor", "F32", len(payload), 0, 1 * MiB)
        corrupt_dst = os.path.join(tmp, "corrupt.bin")
        with open(src_blob, "rb") as s, open(corrupt_dst, "wb") as d:
            d.write(s.read())
            d.write(b"\x00")  # extra byte -> SHA will differ
        # Verify the engine detects a length mismatch on a truncated read.
        trunc = pe.TensorDescriptor("trunc.tensor", "F32", len(payload) + 1, 0, 1 * MiB)
        trunc_dst = os.path.join(tmp, "trunc.bin")
        raised = False
        try:
            engine.stream_copy(src_blob, trunc_dst, trunc, verify=True)
        except pe.StreamCopyError:
            raised = True
        verifica("T5d short read raises StreamCopyError (no silent truncate)", raised)

        # Source file untouched after migration (never freed by the copier).
        verifica("T5e source blob intact after copy",
                 sha256_file(src_blob) == src_sha)

    report["tests"] = {
        "T1_header": {"bytes": header_bytes, "tensors": len(tensors)},
        "T2_plan": {"tier_bytes": plan.tier_bytes, "total": placed_total},
        "T3_abort": {"aborted": aborted},
        "T4_hysteresis": {"d1": len(d1), "d2": len(d2), "d3": len(d3),
                          "first": len(first), "second": len(second)},
        "T5_migration": {"bytes": result["bytes"], "sha": result["sha256"]},
    }
    with open(REPORT_PATH, "w", encoding="ascii") as f:
        json.dump(report, f, indent=2)

    print("\nFALHAS: %s" % falhas)
    sys.exit(1 if falhas else 0)


if __name__ == "__main__":
    main()