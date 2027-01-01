"""UMC - model-aware loader plan. Header-only, never loads weights.

Reads a safetensors header and produces a placement plan without
allocating or touching the tensor data. This is the first step of the
model-aware loader: know what exists before deciding where it goes.

Safety: only the JSON header is parsed. No unpickling, no torch.load.
"""

import sys

sys.path.insert(0, "src")

import umc_model_fmt as fmt


# Class weights: lower = placed closer to compute.
CLASS_WEIGHT = {
    "WEIGHT": 0,
    "KV_CACHE": 1,
    "WORKSPACE": 2,
    "COMPUTE_BUFFER": 3,
    "PROMPT": 4,
    "PINNED_STAGING": 5,
}


def classify_tensor(name, dtype, shape):
    """Return a class name for a tensor based on its name and dtype."""
    name_lower = name.lower()

    if "kv" in name_lower or "k_cache" in name_lower or "v_cache" in name_lower:
        return "KV_CACHE"
    if "workspace" in name_lower or "buf" in name_lower:
        return "WORKSPACE"
    if "pinned" in name_lower or "staging" in name_lower:
        return "PINNED_STAGING"
    if "prompt" in name_lower or "input_embed" in name_lower:
        return "PROMPT"

    # Weight heuristics: embedding layers and transformer blocks.
    if any(x in name_lower for x in ("weight", "w_", ".w", "embed", "norm", "lm_head", "mlp")):
        return "WEIGHT"

    return "WEIGHT"


def _tensor_size_mb(dtype, shape):
    """Rough byte size estimate. Used for budgeting only."""
    prod = 1
    for dim in shape:
        prod *= dim
    # dtype byte widths (safetensors dtype names)
    dtype_bytes = {
        "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
        "I64": 8, "I32": 4, "I16": 2, "I8": 1,
        "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    }
    b = dtype_bytes.get(dtype.upper(), 4)
    return prod * b / (1024 * 1024)


def load_plan(path, capacities_mb=None):
    """Read a safetensors file and return a placement plan.

    Never allocates GPU memory or touches tensor data. Only the header
    is read. Returns a dict with tensor entries and a suggested tier.

    capacities_mb: dict with gpu0/gpu1/ram sizes in MB (default: all 0).
    """
    result = fmt.detect(path, limit=fmt.MAX_HEADER_BYTES)
    if not result.is_model() or result.format != fmt.ModelFormat.SAFETENSORS:
        raise ValueError("not a safetensors file or detection failed: %r" % result)

    # Re-read the header to get tensor entries (detect() only counts them)
    import json
    import struct

    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        raw = f.read(header_len)
    header = json.loads(raw.decode("utf-8"))

    tensors = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            continue
        if "dtype" not in entry or "shape" not in entry or "data_offsets" not in entry:
            continue
        size_mb = _tensor_size_mb(entry["dtype"], entry["shape"])
        klass = classify_tensor(name, entry["dtype"], entry["shape"])
        tensors.append({
            "name": name,
            "dtype": entry["dtype"],
            "shape": entry["shape"],
            "size_mb": round(size_mb, 2),
            "class": klass,
        })

    # Sort by class weight, then size descending
    tensors.sort(key=lambda t: (CLASS_WEIGHT.get(t["class"], 99), -t["size_mb"]))

    total_mb = sum(t["size_mb"] for t in tensors)
    plan = []
    used = {"gpu0": 0.0, "gpu1": 0.0, "ram": 0.0}
    caps = capacities_mb or {"gpu0": 0, "gpu1": 0, "ram": 0}

    for t in tensors:
        placed = None
        for tier in ("gpu0", "gpu1", "ram"):
            cap = float(caps.get(tier, 0))
            if used[tier] + t["size_mb"] <= cap:
                placed = tier
                break
        if placed is None:
            placed = "ram"  # best effort; caller decides overflow
        used[placed] += t["size_mb"]
        t["tier"] = placed
        plan.append(t)

    return {
        "path": path,
        "size_bytes": result.size,
        "n_tensors": len(tensors),
        "total_mb": round(total_mb, 2),
        "plan": plan,
        "used_by_tier": used,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: umc_model_loader.py <safetensors-path> [capacities]")
        sys.exit(2)
    path = sys.argv[1]
    caps = {}
    if len(sys.argv) >= 3:
        # simple "tier=size" pairs
        for arg in sys.argv[2].split(","):
            if "=" in arg:
                tier, val = arg.split("=", 1)
                caps[tier] = float(val)
    result = load_plan(path, caps)
    print("file: %s" % result["path"])
    print("size: %d bytes" % result["size_bytes"])
    print("tensors: %d" % result["n_tensors"])
    print("total: %.1f MiB" % result["total_mb"])
    for tier, used_mb in sorted(result["used_by_tier"].items()):
        print("  %s: %.1f MiB" % (tier, used_mb))
    print()
    for t in result["plan"][:20]:
        print("  [%s] %s: %s %s" % (t["class"], t["name"], t["dtype"], t["shape"]))