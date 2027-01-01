"""
teste_comfyui_pack.py
Isolated test of the UMC ComfyUI node pack with stubbed ComfyUI APIs.

Checks: pack import, NODE_CLASS_MAPPINGS/NODE_DISPLAY_NAME_MAPPINGS,
INPUT_TYPES/RETURN_TYPES/CATEGORY of each node, dry-run placement plan on
a local safetensors fixture, CRC/pool state via the shim DLL.

No generation, no Run, no ComfyUI launch, no install into custom_nodes.

Run:
    C:\\Users\\luisf\\scoop\\apps\\python\\current\\python.exe -I teste_comfyui_pack.py
"""

import json
import os
import struct
import sys
import tempfile
import shutil

PACK_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(PACK_DIR)
sys.path.insert(0, PACK_DIR)

import umc_nodes_pack as pack

falhas = []


def verifica(nome, cond, detalhe=""):
    tag = "[PASS]" if cond else "[FAIL]"
    print(tag + " " + nome + ((":" if detalhe else "") + " " + str(detalhe) if detalhe else ""))
    if not cond:
        falhas.append(nome)


# ----------------------------------------------------------------
# Stub ComfyUI API surface (folder_paths etc.)
# ----------------------------------------------------------------
def install_comfyui_stubs():
    """Register minimal stub modules so the pack can resolve ComfyUI APIs."""
    import types

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.models_dir = os.path.join(tempfile.gettempdir(), "umc_stub_models")
    os.makedirs(folder_paths.models_dir, exist_ok=True)

    comfyui_types = types.ModuleType("comfy_api")
    comfyui_types.folder_paths = folder_paths
    sys.modules["folder_paths"] = folder_paths
    sys.modules["comfy_api"] = comfyui_types


# ----------------------------------------------------------------
# Safetensors fixture (header-only builder, same pattern as
# teste_app_controlada.py / teste_model_fmt.py)
# ----------------------------------------------------------------
FIXTURE_TENSORS = [
    ("blocks.0.attn.qkv.weight", "F16", [1024, 1024]),
    ("blocks.0.mlp.up.weight",   "F16", [1024, 2048]),
    ("blocks.0.mlp.down.weight", "F16", [2048, 1024]),
    ("blocks.1.attn.qkv.weight", "F16", [1024, 1024]),
    ("kv_cache.k",               "F16", [512, 256]),
    ("norm.weight",              "F32", [1024]),
]


def build_safetensors(path):
    offset = 0
    tensors = {}
    for name, dtype, shape in FIXTURE_TENSORS:
        prod = 1
        for d in shape:
            prod *= d
        nbytes = {"F16": 2, "F32": 4}[dtype] * prod
        tensors[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header = dict(tensors)
    header["__metadata__"] = {"format": "safetensors", "name": "umc_fixture"}
    raw = json.dumps(header).encode("utf-8")
    pad = (8 - len(raw) % 8) % 8
    raw += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        f.write(b"\x00" * offset)
    return path


# ----------------------------------------------------------------
# Tests
# ----------------------------------------------------------------
def test_import_and_mappings():
    print("\n=== Test 1: import + mappings ===")
    verifica("pack imports cleanly", True,
              "umc_nodes_pack imported from %s" % PACK_DIR)
    for key, cls in pack.NODE_CLASS_MAPPINGS.items():
        verifica("NODE_CLASS_MAPPINGS has %s" % key, isinstance(cls, type))
    for key, name in pack.NODE_DISPLAY_NAME_MAPPINGS.items():
        verifica("NODE_DISPLAY_NAME_MAPPINGS has %s" % key, isinstance(name, str))
    verifica("mapping keys match (3 nodes)",
              set(pack.NODE_CLASS_MAPPINGS.keys()) == set(pack.NODE_DISPLAY_NAME_MAPPINGS.keys()),
              sorted(pack.NODE_CLASS_MAPPINGS.keys()))
    verifica("exactly 3 nodes", len(pack.NODE_CLASS_MAPPINGS) == 3,
              str(len(pack.NODE_CLASS_MAPPINGS)))


def test_node_schemas():
    print("\n=== Test 2: INPUT_TYPES / RETURN_TYPES / CATEGORY ===")
    for key, cls in pack.NODE_CLASS_MAPPINGS.items():
        it = cls.INPUT_TYPES()
        verifica("%s INPUT_TYPES is dict" % key, isinstance(it, dict))
        req = it.get("required", {})
        print("[INFO] %s required: %s" % (key, sorted(req.keys())))
        rt = cls.RETURN_TYPES
        verifica("%s RETURN_TYPES is tuple" % key, isinstance(rt, tuple))
        verifica("%s FUNCTION is str" % key, isinstance(cls.FUNCTION, str))
        verifica("%s CATEGORY == UMC" % key, cls.CATEGORY == "UMC", cls.CATEGORY)

    # spot checks
    it = pack.UMCPlacementPlan.INPUT_TYPES()
    verifica("PlacementPlan has model_path input", "model_path" in it["required"])
    verifica("PlacementPlan RETURN_TYPES == (STRING,)",
              pack.UMCPlacementPlan.RETURN_TYPES == ("STRING",))
    verifica("PoolState has no required inputs",
              pack.UMCPoolState.INPUT_TYPES()["required"] == {})


def test_placement_plan(tmpdir):
    print("\n=== Test 3: dry-run placement plan ===")
    path = build_safetensors(os.path.join(tmpdir, "umc_fixture.safetensors"))
    node = pack.UMCPlacementPlan()

    # valid plan: tiny caps force most tensors to ram
    out = node.plan(path, gpu0_mb=1, gpu1_mb=1, ram_mb=100000)[0]
    print(out)
    verifica("plan output non-empty", len(out) > 0)
    verifica("plan mentions total_mb", "total_mb=" in out)
    verifica("plan mentions n_tensors", "n_tensors=" in out)
    verifica("plan reports 6 tensors", "n_tensors=6" in out)
    verifica("plan has tier rows", "gpu0" in out or "ram" in out)

    # invalid path path handling
    bad = node.plan(os.path.join(tmpdir, "does_not_exist.safetensors"),
                    100, 100, 100)[0]
    verifica("invalid path -> 'invalid path'", bad.startswith("invalid path"))

    # non-safetensors file -> plan failed
    junk = os.path.join(tmpdir, "junk.bin")
    with open(junk, "wb") as f:
        f.write(b"this is not a model")
    bad2 = node.plan(junk, 100, 100, 100)[0]
    verifica("non-safetensors -> 'plan failed'", bad2.startswith("plan failed"))


def test_pool_state():
    print("\n=== Test 4: CRC / pool state ===")
    node = pack.UMCPoolState()
    out = node.state()[0]
    print("[INFO] pool state: %s" % out)
    if out.startswith("shim unavailable"):
        verifica("pool state degrades cleanly", True, out)
    else:
        verifica("pool state has alloc=", "alloc=" in out)
        verifica("pool state has free=", "free=" in out)
        verifica("pool state has errors=", "errors=" in out)
        verifica("pool state has crc_fail=", "crc_fail=" in out)


def test_activate_fallback():
    print("\n=== Test 5: activate allocator (dry, real torch) ===")
    node = pack.UMCActivateShim()
    if os.path.isfile(pack.SHIM_DLL):
        active, detail = node.activate(64, 32, 64)
        print("[INFO] activate -> active=%s detail=%s" % (active, detail))
        if active:
            print("[INFO] allocator engaged; pool stats now:")
            print("        " + pack.UMCPoolState().state()[0])
        verifica("activate returns (bool, str)", isinstance(active, bool) and isinstance(detail, str))
    else:
        print("[INFO] shim DLL missing -> clean fallback expected")
        active, detail = node.activate(64, 32, 64)
        verifica("activate degrades without DLL", active is False and "DLL missing" in detail)


# ----------------------------------------------------------------
# Main
# ----------------------------------------------------------------
def main():
    print("=" * 60)
    print("teste_comfyui_pack.py - UMC ComfyUI node pack (stubbed)")
    print("=" * 60)
    install_comfyui_stubs()
    tmpdir = tempfile.mkdtemp(prefix="umc_pack_")
    try:
        test_import_and_mappings()
        test_node_schemas()
        test_placement_plan(tmpdir)
        test_pool_state()
        test_activate_fallback()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if falhas:
        print("\n=== %d FAILURE(S) ===" % len(falhas))
        for f in falhas:
            print("  - " + f)
        sys.exit(1)
    print("\n=== ALL CHECKS PASSED ===")
    sys.exit(0)


if __name__ == "__main__":
    main()