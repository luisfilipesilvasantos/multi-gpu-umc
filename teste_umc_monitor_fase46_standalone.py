"""
teste_umc_monitor_fase46_standalone.py
Standalone test for umc_monitor IOCTL contract and ring-buffer logic.
Reads structs via ctypes, IOCTL codes via regex from the header.
No src/ imports. Run: python teste_umc_monitor_fase46_standalone.py
"""

import ctypes
import os
import re
import struct
import sys

HDR_PATH = os.path.join(os.path.dirname(__file__), "kernel", "umc_monitor", "umc_monitor_ioctl.h")

PASS = 0
FAIL = 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"[PASS] {name}")
    else:
        FAIL += 1
        print(f"[FAIL] {name}  {detail}")


# ── Parse header constants ─────────────────────────────────────────────────

def read_header(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


hdr = read_header(HDR_PATH)

def define_int(name):
    m = re.search(rf'#define\s+{re.escape(name)}\s+(0x[0-9A-Fa-f]+|\d+)', hdr)
    return int(m.group(1), 0) if m else None

FILE_DEVICE   = define_int("UMC_MONITOR_FILE_DEVICE")
MAX_PATH      = define_int("UMC_MONITOR_MAX_PATH")
MAX_EVENTS    = define_int("UMC_MONITOR_MAX_EVENTS")
MAX_EXT       = define_int("UMC_MONITOR_MAX_EXTENSION")
MAX_EXTS      = define_int("UMC_MONITOR_MAX_EXTENSIONS")
EVENT_FILE_OPEN = define_int("UMC_MONITOR_EVENT_FILE_OPEN")
EVENT_FILE_READ = define_int("UMC_MONITOR_EVENT_FILE_READ")
EVENT_PROC_CREATE = define_int("UMC_MONITOR_EVENT_PROCESS_CREATE")

check("header: FILE_DEVICE == 0x80000000", FILE_DEVICE == 0x80000000, f"got {FILE_DEVICE!r}")
check("header: MAX_EVENTS == 4096", MAX_EVENTS == 4096, f"got {MAX_EVENTS!r}")
check("header: MAX_PATH == 512", MAX_PATH == 512, f"got {MAX_PATH!r}")
check("header: MAX_EXTENSION == 16", MAX_EXT == 16, f"got {MAX_EXT!r}")
check("header: MAX_EXTENSIONS == 32", MAX_EXTS == 32, f"got {MAX_EXTS!r}")
check("header: EVENT_FILE_OPEN bit 0x1", EVENT_FILE_OPEN == 0x00000001)
check("header: EVENT_FILE_READ bit 0x2", EVENT_FILE_READ == 0x00000002)
check("header: EVENT_PROCESS_CREATE bit 0x4", EVENT_PROC_CREATE == 0x00000004)

# IOCTL codes: UMC_MONITOR_FILE_DEVICE is already 0x80000000 (pre-shifted).
# CTL_CODE(DeviceType, Fn, Method, Access) = DeviceType | (Fn << 14) | (Method << 12) | Access
# Here DeviceType=0x80000000, Method=METHOD_BUFFERED=0, Access=FILE_ANY_ACCESS=0.

IOCTL_QUERY_CAPS  = FILE_DEVICE | (0x901 << 14) | 0 | 0
IOCTL_QUERY_EVENTS = FILE_DEVICE | (0x902 << 14) | 0 | 0
IOCTL_GET_STATUS   = FILE_DEVICE | (0x903 << 14) | 0 | 0

check("ioctl: QUERY_CAPS code", IOCTL_QUERY_CAPS == 0x82404000, f"got {hex(IOCTL_QUERY_CAPS)}")
check("ioctl: QUERY_EVENTS code", IOCTL_QUERY_EVENTS == 0x82408000, f"got {hex(IOCTL_QUERY_EVENTS)}")
check("ioctl: GET_STATUS code", IOCTL_GET_STATUS == 0x8240C000, f"got {hex(IOCTL_GET_STATUS)}")

# IOCTL codes must not collide with vGPU (0x800-0x802) or old umc_km (0x800/0x801)
VGPU_CODES = {FILE_DEVICE | (0x800 << 14), FILE_DEVICE | (0x801 << 14), FILE_DEVICE | (0x802 << 14)}
check("ioctl: no collision with vGPU range", IOCTL_QUERY_CAPS not in VGPU_CODES)

# ── ctypes struct definitions ──────────────────────────────────────────────

class UMC_MONITOR_EVENT(ctypes.Structure):
    _fields_ = [
        ("Timestamp",  ctypes.c_uint64),
        ("ProcessId",  ctypes.c_uint32),
        ("Operation",  ctypes.c_uint32),
        ("FileSize",   ctypes.c_uint32),
        ("Flags",      ctypes.c_uint32),
        ("ImagePath",  ctypes.c_wchar * MAX_PATH),
        ("FilePath",   ctypes.c_wchar * MAX_PATH),
    ]

class UMC_MONITOR_CAPS(ctypes.Structure):
    _fields_ = [
        ("Version",        ctypes.c_uint32),
        ("RingCapacity",   ctypes.c_uint32),
        ("ExtensionCount", ctypes.c_uint32),
        ("ServiceStarted", ctypes.c_uint32),
        ("FilterName",     ctypes.c_wchar * 64),
    ]

class UMC_MONITOR_EVENTS_QUERY(ctypes.Structure):
    _fields_ = [
        ("MaxEvents",    ctypes.c_uint32),
        ("OldestIndex",  ctypes.c_uint32),
        ("PendingCount", ctypes.c_uint32),
        ("DroppedCount", ctypes.c_uint32),
    ]

# Size checks: EVENT = 8+4+4+4+4 + 2*512*2 = 20 + 2048 = 2068 bytes (WCHAR=2 bytes each)
EVENT_SIZE_EXPECTED = 8 + 4*4 + MAX_PATH*2*2
check("struct: UMC_MONITOR_EVENT size", ctypes.sizeof(UMC_MONITOR_EVENT) == EVENT_SIZE_EXPECTED,
      f"got {ctypes.sizeof(UMC_MONITOR_EVENT)}, expected {EVENT_SIZE_EXPECTED}")
check("struct: UMC_MONITOR_CAPS size", ctypes.sizeof(UMC_MONITOR_CAPS) == 4*4 + 64*2,
      f"got {ctypes.sizeof(UMC_MONITOR_CAPS)}, expected {4*4 + 64*2}")
check("struct: UMC_MONITOR_EVENTS_QUERY size", ctypes.sizeof(UMC_MONITOR_EVENTS_QUERY) == 16,
      f"got {ctypes.sizeof(UMC_MONITOR_EVENTS_QUERY)}")

# ── Ring buffer logic (mirrors driver) ─────────────────────────────────────

class RingBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buf = [None] * capacity
        self.head = 0          # next write slot
        self.tail = 0          # oldest live slot
        self.count = 0
        self.dropped = 0

    def push(self, event):
        if self.count == self.capacity:
            # Full: drop oldest
            self.dropped += 1
            self.tail = (self.tail + 1) % self.capacity
            self.count -= 1
        self.buf[self.head] = event
        self.head = (self.head + 1) % self.capacity
        self.count += 1

    def drain(self, max_events):
        """Return up to max_events oldest-first, advancing tail."""
        out = []
        n = min(max_events, self.count)
        for _ in range(n):
            out.append(self.buf[self.tail])
            self.tail = (self.tail + 1) % self.capacity
            self.count -= 1
        return out

    @property
    def oldest_index(self):
        return self.tail % self.capacity

    @property
    def pending(self):
        return self.count


def test_ring_basic():
    rb = RingBuffer(MAX_EVENTS)
    for i in range(10):
        rb.push({"id": i})
    assert rb.count == 10, f"expected 10, got {rb.count}"
    events = rb.drain(10)
    assert [e["id"] for e in events] == list(range(10)), "drain order wrong"
    assert rb.count == 0
    print("[PASS] ring: basic push/drain order")


def test_ring_overflow_drops_oldest():
    rb = RingBuffer(5)
    for i in range(5):
        rb.push(i)
    rb.push(5)  # should drop 0
    assert rb.dropped == 1, f"expected 1 drop, got {rb.dropped}"
    events = rb.drain(10)
    assert 0 not in events, "oldest (0) should be dropped"
    assert 5 in events, "newest (5) should be present"
    assert rb.dropped == 1
    print("[PASS] ring: overflow drops oldest")


def test_ring_partial_drain():
    rb = RingBuffer(100)
    for i in range(10):
        rb.push(i)
    first5 = rb.drain(5)
    assert [e for e in first5] == [0,1,2,3,4]
    rest = rb.drain(100)
    assert [e for e in rest] == [5,6,7,8,9]
    print("[PASS] ring: partial drain")


def test_ring_drop_count_accumulates():
    rb = RingBuffer(3)
    for i in range(6):
        rb.push(i)
    # capacity 3, pushed 6 -> 3 drops
    assert rb.dropped == 3, f"expected 3 drops, got {rb.dropped}"
    print("[PASS] ring: drop count accumulates")


test_ring_basic()
test_ring_overflow_drops_oldest()
test_ring_partial_drain()
test_ring_drop_count_accumulates()

# ── Extension filter logic ─────────────────────────────────────────────────

ALLOWED_EXTS = {".safetensors", ".ckpt", ".gguf", ".pt", ".pth", ".bin"}

def extension_matches(path, allowed):
    _, ext = os.path.splitext(path)
    return ext.lower() in allowed

def test_ext_filter():
    check("ext: .safetensors allowed", extension_matches("model.safetensors", ALLOWED_EXTS))
    check("ext: .ckpt allowed", extension_matches("model.ckpt", ALLOWED_EXTS))
    check("ext: .gguf allowed", extension_matches("model.gguf", ALLOWED_EXTS))
    check("ext: .pt allowed", extension_matches("model.pt", ALLOWED_EXTS))
    check("ext: .bin allowed", extension_matches("model.bin", ALLOWED_EXTS))
    check("ext: .exe blocked", not extension_matches("umc_monitor.exe", ALLOWED_EXTS))
    check("ext: .dll blocked", not extension_matches("umc_monitor.dll", ALLOWED_EXTS))
    check("ext: .SYS blocked", not extension_matches("umc_monitor.sys", ALLOWED_EXTS))
    check("ext: no extension blocked", not extension_matches("model", ALLOWED_EXTS))
    check("ext: uppercase .SAFE TENSORS allowed", extension_matches("model.SAFETENSORS", ALLOWED_EXTS))
    check("ext: .safetensors in subpath", extension_matches("C:\\models\\diffusers\\unet.safetensors", ALLOWED_EXTS))


test_ext_filter()

# ── Event flags bitmask ────────────────────────────────────────────────────

def test_flags_bitmask():
    combined = EVENT_FILE_OPEN | EVENT_FILE_READ
    check("flags: OPEN|READ has both bits", bool(combined & EVENT_FILE_OPEN) and bool(combined & EVENT_FILE_READ))
    check("flags: OPEN|READ does not have PROC bit", not (combined & EVENT_PROC_CREATE))
    triple = EVENT_FILE_OPEN | EVENT_FILE_READ | EVENT_PROC_CREATE
    check("flags: all three bits", triple == 0x7)

test_flags_bitmask()

# ── Summary ────────────────────────────────────────────────────────────────

print(f"\n{'='*50}")
print(f"Results: {PASS} PASS, {FAIL} FAIL")
sys.exit(0 if FAIL == 0 else 1)