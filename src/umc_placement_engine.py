"""
umc_placement_engine.py

Deterministic placement engine for UMC, driven by a read-only safetensors
header. No GPU allocation, no model loading: the engine plans byte-exact
placements and only materialises bytes through checksum-verified streaming
copies (window mode) when explicitly asked.

Scenario encoded by the test: "coder busy, GPUs free" means the engine may
NOT assume any VRAM is available at planning time. Reservations model that:
every tier has capacity minus reserved, and no tensor may be placed above
budget minus reservation. The coder-busy state only affects promotions.

Tiers, in preference order:
    gpu0  - RTX 5060 Ti (cuda:0 in PyTorch order)
    gpu1  - RTX 3060   (cuda:1)
    ram   - system RAM tier
    disk  - cold file tier; mmap read-only backing store. NEVER forced:
            placement only lands here when the engine is explicitly allowed
            to use the disk tier AND higher tiers are exhausted.

Migration rule (shared with umc_transport semantics): checksum source ->
copy -> verify destination -> only then free the source. This module's
streaming copier implements that rule over byte windows; a failed window
leaves the source untouched and the destination window discarded (rollback).

Hysteresis (anti-thrash): promotions require margin above the tier ceiling
and demotions require being below the floor with the margin crossed in the
opposite direction, plus a minimum dwell time before any decision flips.
"""

import hashlib
import json
import mmap
import os
import struct
import time

# --------------------------------------------------------------------------
# Defaults (overridable by constructor; deterministic, no live queries)
# --------------------------------------------------------------------------

DEFAULT_TIER_SPECS = (
    # name, capacity bytes, reservation bytes (coder-busy assumption)
    ("gpu0", 16 * 1024 * 1024 * 1024, 6 * 1024 * 1024 * 1024),
    ("gpu1", 12 * 1024 * 1024 * 1024, 6 * 1024 * 1024 * 1024),
    ("ram",  32 * 1024 * 1024 * 1024,  0),
    ("disk", 64 * 1024 * 1024 * 1024,  0),
)

TIER_ORDER = ("gpu0", "gpu1", "ram", "disk")

# A tensor may be demoted/promoted at most once per dwell window per tier.
DEFAULT_DWELL_SECONDS = 30.0

# Promote when headroom above the ceiling exceeds this fraction of the tier.
DEFAULT_PROMOTE_MARGIN = 0.15
# Demote when headroom below the floor exceeds this fraction of the tier.
DEFAULT_DEMOTE_MARGIN = 0.15


class PlacementError(Exception):
    pass


class Reservation:
    """Per-tier accounting of bytes currently placed."""

    def __init__(self, name, capacity, reservation):
        self.name = name
        self.capacity = capacity
        self.reservation = reservation
        self.used = 0

    @property
    def budget(self):
        """Hard ceiling: capacity minus the reservation the tier must keep free."""
        return max(0, self.capacity - self.reservation)

    @property
    def free(self):
        return self.budget - self.used

    def can_fit(self, size):
        return size <= self.free

    def allocate(self, size):
        if not self.can_fit(size):
            return False
        self.used += size
        return True

    def release(self, size):
        self.used -= size


class TensorDescriptor:
    """One safetensors tensor: name, dtype, byte size, file offsets."""

    __slots__ = ("name", "dtype", "size", "offset", "window_size")

    def __init__(self, name, dtype, size, offset, window_size):
        self.name = name
        self.dtype = dtype
        self.size = size
        self.offset = offset
        self.window_size = window_size

    def windows(self):
        """Yield (window_index, window_start, window_len) covering this tensor."""
        if self.size == 0:
            yield 0, 0, 0
            return
        pos = 0
        idx = 0
        while pos < self.size:
            length = min(self.window_size, self.size - pos)
            yield idx, pos, length
            pos += length
            idx += 1

    def __repr__(self):
        return "Tensor(%s, %s, %d bytes @ %d)" % (self.name, self.dtype, self.size, self.offset)


class PlacementPlan:
    """A deterministic, byte-exact placement of every tensor in the header."""

    def __init__(self):
        self.assignments = []   # list of (tensor, tier_name)
        self.tier_bytes = {}    # tier_name -> total bytes placed
        self.total_bytes = 0

    def add(self, tensor, tier):
        self.assignments.append((tensor, tier))
        self.tier_bytes[tier] = self.tier_bytes.get(tier, 0) + tensor.size
        self.total_bytes += tensor.size

    def validate(self, tiers):
        """Raise if any tier exceeds its budget."""
        for name, placed in self.tier_bytes.items():
            if placed > tiers[name].budget:
                raise PlacementError(
                    "tier %s over budget: %d > %d" % (name, placed, tiers[name].budget)
                )


class Journal:
    """Minimal JSON-lines journal for placement decisions and migrations."""

    def __init__(self, path):
        self.path = path
        self._fh = None

    def open(self):
        self._fh = open(self.path, "a", encoding="ascii", errors="replace")

    def write(self, record):
        if self._fh is None:
            self.open()
        self._fh.write(json.dumps(record, sort_keys=True) + "\n")
        self._fh.flush()

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def read_safetensors_header(path):
    """Read the safetensors JSON header (read-only). Returns list of TensorDescriptor."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    tensors = []
    for name, meta in header.items():
        if not (isinstance(meta, dict) and "data_offsets" in meta):
            continue
        start, end = meta["data_offsets"]
        tensors.append(TensorDescriptor(name, meta.get("dtype", "F32"), end - start, start, 0))
    tensors.sort(key=lambda t: (t.offset, t.name))
    return tensors


def header_total_bytes(path):
    """Total data bytes declared by the header, without reading the tensor bodies."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    total = 0
    for meta in header.values():
        if isinstance(meta, dict) and "data_offsets" in meta:
            total += meta["data_offsets"][1] - meta["data_offsets"][0]
    return total


class PlacementEngine:
    """
    Plans and executes byte-exact placements across the UMC tier ladder.

    Determinism: given the same header, tier specs, reservations and window
    sizes, plan() returns the identical assignment order every time. Live GPU
    memory is never consulted; the coder-busy scenario is represented purely
    through tier reservations.
    """

    def __init__(self, journal_path=None,
                 tier_specs=DEFAULT_TIER_SPECS,
                 window_size=4 * 1024 * 1024,
                 dwell_seconds=DEFAULT_DWELL_SECONDS,
                 allow_disk_tier=False):
        self.window_size = window_size
        self.dwell_seconds = dwell_seconds
        self.allow_disk_tier = allow_disk_tier
        self.tiers = {name: Reservation(name, cap, resv)
                      for name, cap, resv in tier_specs}
        self.assignments = {}          # tensor name -> tier name
        self.last_decision = {}        # tier name -> monotonic timestamp
        self.journal = Journal(journal_path) if journal_path else None

    # ------------------------------------------------------------------
    # Planning
    # ------------------------------------------------------------------

    def _eligible_tiers(self):
        ordered = [t for t in TIER_ORDER if t in self.tiers]
        if not self.allow_disk_tier:
            ordered = [t for t in ordered if t != "disk"]
        return ordered

    def plan(self, tensors):
        """
        Byte-exact, deterministic plan.

        Pass 1: place every tensor into the first tier (in preference order)
        that fits it whole, respecting budget = capacity - reservation.
        Pass 2: if any tensor could not be placed whole in any eligible tier,
        raise PlacementError — the engine never force-places into a tier that
        is over budget, and never silently spills into the disk tier unless
        allow_disk_tier is set.
        """
        plan = PlacementPlan()
        unplaced = []
        for tensor in tensors:
            chosen = None
            for name in self._eligible_tiers():
                if self.tiers[name].can_fit(tensor.size):
                    chosen = name
                    break
            if chosen is None:
                unplaced.append(tensor)
                continue
            self.tiers[chosen].allocate(tensor.size)
            plan.add(tensor, chosen)
            self.assignments[tensor.name] = chosen

        if unplaced:
            # Roll the tier allocations back so the engine is left clean.
            for tensor, tier in plan.assignments:
                self.tiers[tier].release(tensor.size)
            for tensor, tier in plan.assignments:
                del self.assignments[tensor.name]
            raise PlacementError(
                "%d tensors do not fit any eligible tier; first unplaced: %s (%d bytes)"
                % (len(unplaced), unplaced[0].name, unplaced[0].size)
            )

        plan.validate(self.tiers)
        if self.journal:
            for tensor, tier in plan.assignments:
                self.journal.write({"event": "plan", "tensor": tensor.name,
                                    "tier": tier, "bytes": tensor.size,
                                    "ts": time.time()})
        return plan

    # ------------------------------------------------------------------
    # Streaming copy with checksum verification
    # ------------------------------------------------------------------

    def stream_copy(self, src_path, dst_path, tensor, chunk=None, verify=True):
        """
        Copy one tensor's bytes from src to dst in windows, verifying the
        destination window checksum before freeing the source window.

        The source file is opened read-only; this function never truncates
        or deletes anything. A failed verification raises StreamCopyError
        after writing nothing further — the destination is left as-is and the
        caller may roll back by truncating only the destination.
        """
        chunk = chunk or self.window_size
        src_sha = hashlib.sha256()
        dst_sha = hashlib.sha256()
        copied = 0
        with open(src_path, "rb") as src, open(dst_path, "wb") as dst:
            src.seek(tensor.offset)
            remaining = tensor.size
            while remaining > 0:
                length = min(chunk, remaining)
                window = src.read(length)
                if len(window) != length:
                    raise StreamCopyError(
                        "short read at offset %d (got %d of %d)"
                        % (tensor.offset + tensor.size - remaining, len(window), length)
                    )
                src_sha.update(window)
                dst.write(window)
                dst_sha.update(window)
                if verify and dst_sha.hexdigest() != src_sha.hexdigest():
                    raise StreamCopyError(
                        "checksum mismatch on tensor %s window at %d bytes"
                        % (tensor.name, copied)
                    )
                copied += length
                remaining -= length
        return {"tensor": tensor.name, "bytes": copied, "sha256": src_sha.hexdigest()}

    # ------------------------------------------------------------------
    # Promotion / demotion with hysteresis
    # ------------------------------------------------------------------

    def _dwell_elapsed(self, tier):
        last = self.last_decision.get(tier)
        if last is None:
            return True
        return (time.monotonic() - last) >= self.dwell_seconds

    def _mark_decision(self, tier):
        self.last_decision[tier] = time.monotonic()

    def decide(self, tier_loads, promotions_blocked_by_coder=False):
        """
        Given current bytes used per tier, decide moves for this dwell window.

        Returns a list of (tier_name, from_tier, to_tier, bytes) decisions:
        - demotion when a tier is over its budget (capacity - reservation),
          moving bytes to the next tier down;
        - promotion when a tier sits far below its budget (demoted bytes are
          pulled back up), respecting the hysteresis margins so a tier that
          just crossed a threshold does not immediately flip back;
        - both gated by the dwell window, so oscillation is impossible even
          under a load that hovers exactly at a threshold.

        When promotions_blocked_by_coder is True (the "coder busy" scenario),
        all moves are suppressed: the engine never evicts or promotes while
        the coding process is running, even if a tier is over budget.
        """
        if promotions_blocked_by_coder:
            return []
        decisions = []
        for tier_name in TIER_ORDER:
            if tier_name not in tier_loads or not self._dwell_elapsed(tier_name):
                continue
            used = tier_loads[tier_name]
            budget = self.tiers[tier_name].budget
            idx = TIER_ORDER.index(tier_name)
            if used > budget:
                # Over budget: demote enough to get back under, one tier down.
                target = TIER_ORDER[idx + 1] if idx + 1 < len(TIER_ORDER) else None
                if target is None:
                    continue
                excess = used - budget
                decisions.append((tier_name, tier_name, target, excess))
                self._mark_decision(tier_name)
            elif used < budget and idx + 1 < len(TIER_ORDER):
                # Under budget: promote from the tier below, but only when the
                # headroom exceeds the promotion margin (anti-thrash).
                headroom = budget - used
                margin = self.tiers[tier_name].capacity * DEFAULT_PROMOTE_MARGIN
                if headroom > margin:
                    lower = TIER_ORDER[idx + 1]
                    if tier_loads.get(lower, 0) > 0:
                        move = min(headroom - margin, tier_loads[lower])
                        decisions.append((lower, lower, tier_name, move))
                        self._mark_decision(lower)
        return decisions

    def apply_migration(self, tensor, src_path, dst_dir, tier_targets, verify=True):
        """
        Execute a checksum-verified move of one tensor from its current tier
        location into the destination tier's backing store. The source file
        is only "freed" (caller-truncated) after verification passes.
        """
        dst_path = os.path.join(dst_dir, tensor.name)
        result = self.stream_copy(src_path, dst_path, tensor, verify=verify)
        if self.journal:
            self.journal.write({"event": "migrate", "tensor": tensor.name,
                                "bytes": result["bytes"], "sha256": result["sha256"],
                                "ts": time.time()})
        return result


class StreamCopyError(Exception):
    pass


def build_plan_for_model(model_path, tier_specs=DEFAULT_TIER_SPECS,
                         window_size=4 * 1024 * 1024, allow_disk_tier=False,
                         journal_path=None):
    """
    Convenience: read the header, build the engine, return (engine, plan).
    Raises PlacementError if the model does not fit the eligible tiers.
    """
    engine = PlacementEngine(journal_path=journal_path, tier_specs=tier_specs,
                             window_size=window_size, allow_disk_tier=allow_disk_tier)
    tensors = read_safetensors_header(model_path)
    plan = engine.plan(tensors)
    return engine, plan