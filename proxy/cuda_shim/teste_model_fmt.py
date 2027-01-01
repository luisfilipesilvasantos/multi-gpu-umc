"""
teste_model_fmt.py
Tests for umc_model_fmt.py (content-based format detection) and
umc_model_loader.py (header-only safetensors loader).

Creates synthetic files with known content and checks that detection
returns the expected format, and that the loader produces a correct
placement plan without ever touching tensor data.

Run:
    python -I teste_model_fmt.py
"""

import os
import sys
import json
import struct
import tempfile
import shutil

# Add src/ to path so we can import the modules
# (test lives at proxy/cuda_shim/, repo root is two levels up)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import umc_model_fmt as fmt
import umc_model_loader as loader

falhas = []


def verifica(nome, cond, detalhe=""):
    tag = "[PASS]" if cond else "[FAIL]"
    print(f"{tag} {nome}" + (f": {detalhe}" if detalhe else ""))
    if not cond:
        falhas.append(nome)


def _make_tmpdir():
    d = tempfile.mkdtemp(prefix="umc_fmt_test_")
    return d


# ----------------------------------------------------------------
# Synthetic safetensors builder
# ----------------------------------------------------------------
def _build_safetensors(tmpdir, name="test.safetensors", tensors=None, metadata=None):
    """Write a minimal valid safetensors file. Returns path."""
    if tensors is None:
        tensors = {
            "model.layers.0.self_attn.q_proj.weight": {
                "dtype": "F16", "shape": [4096, 4096], "data_offsets": [0, 33554432],
            },
            "model.layers.0.self_attn.k_proj.weight": {
                "dtype": "F16", "shape": [4096, 4096], "data_offsets": [33554432, 67108864],
            },
            "model.layers.0.self_attn.v_proj.weight": {
                "dtype": "F16", "shape": [4096, 4096], "data_offsets": [67108864, 100663296],
            },
        }
    if metadata is None:
        metadata = {"format": "safetensors"}

    header = dict(tensors)
    header["__metadata__"] = metadata
    raw = json.dumps(header).encode("utf-8")
    # pad with spaces to align to 8 bytes (not required but realistic)
    pad = (8 - len(raw) % 8) % 8
    raw_padded = raw + b" " * pad

    # Write: u64 header_len, then padded header JSON, then dummy data
    # (data section is not needed for detection but keeps file realistic)
    data_section = b"\x00" * 64  # minimal dummy data

    path = os.path.join(tmpdir, name)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw_padded)))
        f.write(raw_padded)
        f.write(data_section)
    return path


# ----------------------------------------------------------------
# Synthetic GGUF builder
# ----------------------------------------------------------------
def _build_gguf(tmpdir, name="test.gguf"):
    path = os.path.join(tmpdir, name)
    with open(path, "wb") as f:
        # GGUF magic: 0x46474643 = "GGFQ" in little-endian
        f.write(struct.pack("<I", 0x46474643))
        f.write(struct.pack("<I", 3))           # version 3
        f.write(struct.pack("<Q", 0))           # claim
        f.write(b"generic.architecture\0")      # minimal string table
    return path


# ----------------------------------------------------------------
# Synthetic ONNX builder
# ----------------------------------------------------------------
def _build_onnx(tmpdir, name="test.onnx"):
    path = os.path.join(tmpdir, name)
    with open(path, "wb") as f:
        f.write(b"\x08ONNX\x12" + b"\x00" * 32)
    return path


# ----------------------------------------------------------------
# Synthetic HDF5 builder
# ----------------------------------------------------------------
def _build_h5(tmpdir, name="test.h5"):
    path = os.path.join(tmpdir, name)
    with open(path, "wb") as f:
        f.write(b"\x89HDF\r\n\x1a\n" + b"\x00" * 16)
    return path


# ----------------------------------------------------------------
# Synthetic torch .pt (zip) builder
# ----------------------------------------------------------------
def _build_torch_pt(tmpdir, name="test.pt"):
    path = os.path.join(tmpdir, name)
    with open(path, "wb") as f:
        f.write(b"PK\x03\x04" + b"\x00" * 26)
    return path


# ----------------------------------------------------------------
# Synthetic torch .pth (legacy pickle) builder
# ----------------------------------------------------------------
def _build_torch_pth(tmpdir, name="test.pth"):
    path = os.path.join(tmpdir, name)
    with open(path, "wb") as f:
        f.write(b"\x80\x02" + b"\x00" * 8)
    return path


# ----------------------------------------------------------------
# Test suite
# ----------------------------------------------------------------
def test_detect_safetensors(tmpdir):
    print("\n=== Test 1: safetensors detection ===")
    path = _build_safetensors(tmpdir, "model.safetensors")
    r = fmt.detect(path)
    verifica("safetensors: format == SAFETENSORS",
              r.format == fmt.ModelFormat.SAFETENSORS, f"got {r.format!r}")
    verifica("safetensors: header_ok", r.header_ok is True)
    verifica("safetensors: is_model()", r.is_model())
    verifica("safetensors: n_tensors in meta",
              r.meta.get("n_tensors") == 3, f"meta={r.meta}")
    verifica("safetensors: dtypes in meta",
              "F16" in r.meta.get("dtypes", []), f"dtypes={r.meta.get('dtypes')}")


def test_detect_safetensors_renamed(tmpdir):
    print("\n=== Test 1b: safetensors with misleading extension ===")
    path = _build_safetensors(tmpdir, "weights.bin")  # wrong extension
    r = fmt.detect(path)
    verifica("renamed safetensors: still detected as SAFETENSORS",
              r.format == fmt.ModelFormat.SAFETENSORS, f"got {r.format!r}")


def test_detect_gguf(tmpdir):
    print("\n=== Test 2: GGUF detection ===")
    path = _build_gguf(tmpdir, "model.gguf")
    r = fmt.detect(path)
    verifica("GGUF: format == GGUF", r.format == fmt.ModelFormat.GGUF, f"got {r.format!r}")
    verifica("GGUF: header_ok", r.header_ok is True)
    verifica("GGUF: version == 3", r.meta.get("version") == 3, f"meta={r.meta}")


def test_detect_onnx(tmpdir):
    print("\n=== Test 3: ONNX detection ===")
    path = _build_onnx(tmpdir, "model.onnx")
    r = fmt.detect(path)
    verifica("ONNX: format == ONNX", r.format == fmt.ModelFormat.ONNX, f"got {r.format!r}")
    verifica("ONNX: header_ok", r.header_ok is True)


def test_detect_h5(tmpdir):
    print("\n=== Test 4: HDF5 detection ===")
    path = _build_h5(tmpdir, "model.h5")
    r = fmt.detect(path)
    verifica("H5: format == H5", r.format == fmt.ModelFormat.H5, f"got {r.format!r}")
    verifica("H5: header_ok", r.header_ok is True)


def test_detect_torch_pt(tmpdir):
    print("\n=== Test 5: torch .pt (zip) detection ===")
    path = _build_torch_pt(tmpdir, "model.pt")
    r = fmt.detect(path)
    verifica("torch_pt: format == TORCH_PT", r.format == fmt.ModelFormat.TORCH_PT, f"got {r.format!r}")
    verifica("torch_pt: header_ok", r.header_ok is True)


def test_detect_torch_pth(tmpdir):
    print("\n=== Test 6: torch .pth (legacy pickle) detection ===")
    path = _build_torch_pth(tmpdir, "model.pth")
    r = fmt.detect(path)
    verifica("torch_pth: format == TORCH_PTH", r.format == fmt.ModelFormat.TORCH_PTH, f"got {r.format!r}")
    verifica("torch_pth: header_ok", r.header_ok is True)


def test_detect_random_file(tmpdir):
    print("\n=== Test 7: random file -> UNKNOWN ===")
    path = os.path.join(tmpdir, "random.dat")
    with open(path, "wb") as f:
        f.write(os.urandom(512))
    r = fmt.detect(path)
    verifica("random file: format == UNKNOWN",
              r.format == fmt.ModelFormat.UNKNOWN, f"got {r.format!r}")
    verifica("random file: is_model() == False", not r.is_model())


def test_detect_too_large(tmpdir):
    print("\n=== Test 8: oversize file rejected before read ===")
    path = os.path.join(tmpdir, "big.safetensors")
    # Write a tiny file but declare a huge size via a crafted header
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", 0xFFFFFFFFFFFF))  # header_len way too big
        f.write(b"\x00" * 8)
    # The size check in _open_checked will pass (file is small), but the
    # header_len check in detect_safetensors should reject it.
    # Try with a very low limit to force rejection.
    r = fmt.detect_safetensors(path, limit=64)
    verifica("oversize header: format == UNKNOWN",
              r.format == fmt.ModelFormat.UNKNOWN, f"got {r.format!r}")
    verifica("oversize header: header_ok == False", r.header_ok is False)


def test_classify_tensor():
    print("\n=== Test 9: tensor classification ===")
    cases = [
        ("model.layers.0.self_attn.k_cache", "F16", [4096, 4096], "KV_CACHE"),
        ("model.layers.0.self_attn.v_cache", "F16", [4096, 4096], "KV_CACHE"),
        ("model.layers.0.mlp.up_proj.weight", "F16", [11008, 4096], "WEIGHT"),
        ("workspace_buf", "F32", [1024], "WORKSPACE"),
        ("pinned_staging_area", "U8", [512], "PINNED_STAGING"),
        ("prompt_embeds", "F32", [1, 512, 4096], "PROMPT"),
        ("model.norm.weight", "F32", [4096], "WEIGHT"),
        ("lm_head.weight", "F16", [32000, 4096], "WEIGHT"),
    ]
    for name, dtype, shape, expected in cases:
        got = loader.classify_tensor(name, dtype, shape)
        verifica(f"classify_tensor({name!r}) == {expected}",
                  got == expected, f"got {got!r}")


def test_load_plan():
    print("\n=== Test 10: load_plan on synthetic safetensors ===")
    path = _build_safetensors(tmpdir_global, "plan_test.safetensors", tensors={
        "model.layers.0.self_attn.q_proj.weight": {
            "dtype": "F16", "shape": [4096, 4096], "data_offsets": [0, 33554432],
        },
        "model.layers.0.self_attn.k_cache": {
            "dtype": "F16", "shape": [4096, 512], "data_offsets": [33554432, 37748736],
        },
        "model.layers.0.mlp.down_proj.weight": {
            "dtype": "F16", "shape": [4096, 11008], "data_offsets": [37748736, 127663616],
        },
    })

    caps = {"gpu0": 16 * 1024, "gpu1": 12 * 1024, "ram": 8192}  # MB
    plan = loader.load_plan(path, caps)

    verifica("load_plan: n_tensors == 3", plan["n_tensors"] == 3, f"got {plan['n_tensors']}")
    verifica("load_plan: total_mb > 0", plan["total_mb"] > 0, f"got {plan['total_mb']}")

    tiers_used = set(t["tier"] for t in plan["plan"])
    verifica("load_plan: at least one tensor placed", len(tiers_used) >= 1,
              f"tiers={tiers_used}")

    # KV_CACHE should be classified correctly
    kv = [t for t in plan["plan"] if "kv" in t["name"].lower() or "cache" in t["name"].lower()]
    verifica("load_plan: KV tensor classified as KV_CACHE",
              all(t["class"] == "KV_CACHE" for t in kv),
              f"kv classes={[t['class'] for t in kv]}")

    # Plan is sorted by class weight then size descending
    weights = [loader.CLASS_WEIGHT.get(t["class"], 99) for t in plan["plan"]]
    verifica("load_plan: sorted by class weight",
              weights == sorted(weights), f"weights={weights}")


def test_load_plan_rejects_non_safetensors(tmpdir):
    print("\n=== Test 11: load_plan rejects non-safetensors ===")
    path = _build_onnx(tmpdir, "fake.onnx")
    try:
        loader.load_plan(path)
        verifica("load_plan on ONNX: raises ValueError", False, "no exception raised")
    except ValueError:
        verifica("load_plan on ONNX: raises ValueError", True)
    except Exception as e:
        verifica("load_plan on ONNX: raises ValueError", False,
                  f"got {type(e).__name__}: {e}")


def test_no_pickle_no_unpickle():
    print("\n=== Test 12: modules do not import pickle or torch ===")
    import inspect, re
    fmt_src = inspect.getsource(fmt)
    loader_src = inspect.getsource(loader)

    def has_actual_call(src, pattern):
        """Check for an actual call, not a substring in a comment or docstring."""
        for line in src.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'''"):
                continue
            if re.search(pattern, stripped):
                return True
        return False

    verifica("umc_model_fmt: no 'import pickle'",
              "import pickle" not in fmt_src)
    verifica("umc_model_fmt: no torch.load call",
              not has_actual_call(fmt_src, r"torch\.load\s*\("))
    verifica("umc_model_loader: no 'import pickle'",
              "import pickle" not in loader_src)
    verifica("umc_model_loader: no torch.load call",
              not has_actual_call(loader_src, r"torch\.load\s*\("))


# ----------------------------------------------------------------
# Main
# ----------------------------------------------------------------
tmpdir_global = None


def main():
    global tmpdir_global
    tmpdir_global = _make_tmpdir()
    try:
        test_detect_safetensors(tmpdir_global)
        test_detect_safetensors_renamed(tmpdir_global)
        test_detect_gguf(tmpdir_global)
        test_detect_onnx(tmpdir_global)
        test_detect_h5(tmpdir_global)
        test_detect_torch_pt(tmpdir_global)
        test_detect_torch_pth(tmpdir_global)
        test_detect_random_file(tmpdir_global)
        test_detect_too_large(tmpdir_global)
        test_classify_tensor()
        test_load_plan()
        test_load_plan_rejects_non_safetensors(tmpdir_global)
        test_no_pickle_no_unpickle()
    finally:
        shutil.rmtree(tmpdir_global, ignore_errors=True)

    if falhas:
        print(f"\n=== {len(falhas)} FAILURE(S) ===")
        for f in falhas:
            print(f"  - {f}")
        sys.exit(1)

    print("\n=== ALL CHECKS PASSED ===")
    sys.exit(0)


if __name__ == "__main__":
    main()