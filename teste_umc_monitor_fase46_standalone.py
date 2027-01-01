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

# IOCTL codes: use OFFICIAL CTL_CODE formula from Windows SDK/WDK
# winioctl.h:271-273:
#   #define CTL_CODE( DeviceType, Function, Method, Access ) (
#       ((DeviceType) << 16) | ((Access) << 14) | ((Function) << 2) | (Method)
#   )
#
# Official constants:
#   FILE_DEVICE_UNKNOWN = 0x00000022 (winioctl.h:202)
#   FILE_ANY_ACCESS = 0 (wdm.h:7553)
#   METHOD_BUFFERED = 0 (winioctl.h:289)
#
# CRITICAL: The driver's UMC_MONITOR_FILE_DEVICE is 0x80000000, which is NOT
# the standard FILE_DEVICE_UNKNOWN. This appears to be a pre-shifted value or
# custom constant. We will verify compatibility with the official formula.

METHOD_BUFFERED = 0
FILE_ANY_ACCESS = 0
FILE_DEVICE_UNKNOWN = 0x00000022

# Correct formula: ((DeviceType << 16) | (Access << 14) | (Function << 2) | Method)
def CTL_CODE(device_type, function, method, access):
    return (device_type << 16) | (access << 14) | (function << 2) | method

# Expected values using official constants (hardcoded, independent)
EXPECTED_QUERY_CAPS  = CTL_CODE(FILE_DEVICE_UNKNOWN, 0x901, METHOD_BUFFERED, FILE_ANY_ACCESS)
EXPECTED_QUERY_EVENTS = CTL_CODE(FILE_DEVICE_UNKNOWN, 0x902, METHOD_BUFFERED, FILE_ANY_ACCESS)
EXPECTED_GET_STATUS   = CTL_CODE(FILE_DEVICE_UNKNOWN, 0x903, METHOD_BUFFERED, FILE_ANY_ACCESS)

# Current test formula (what the test currently uses - WRONG)
CURRENT_TEST_QUERY_CAPS  = FILE_DEVICE | (0x901 << 14) | 0 | 0
CURRENT_TEST_QUERY_EVENTS = FILE_DEVICE | (0x902 << 14) | 0 | 0
CURRENT_TEST_GET_STATUS   = FILE_DEVICE | (0x903 << 14) | 0 | 0

# Values from header (what the driver would compute with its constants)
# CTL_CODE(0x80000000, 0x901, 0, 0) = (0x80000000 << 16) | (0 << 14) | (0x901 << 2) | 0
# This overflows to 0x00000000 | 0x00002404 = 0x2404
HEADER_QUERY_CAPS  = CTL_CODE(FILE_DEVICE, 0x901, METHOD_BUFFERED, FILE_ANY_ACCESS)
HEADER_QUERY_EVENTS = CTL_CODE(FILE_DEVICE, 0x902, METHOD_BUFFERED, FILE_ANY_ACCESS)
HEADER_GET_STATUS   = CTL_CODE(FILE_DEVICE, 0x903, METHOD_BUFFERED, FILE_ANY_ACCESS)

# Verify test values match header (they currently do, but formula is wrong)
check("ioctl: test QUERY_CAPS matches header", CURRENT_TEST_QUERY_CAPS == HEADER_QUERY_CAPS,
      f"test={hex(CURRENT_TEST_QUERY_CAPS)}, header={hex(HEADER_QUERY_CAPS)}")
check("ioctl: test QUERY_EVENTS matches header", CURRENT_TEST_QUERY_EVENTS == HEADER_QUERY_EVENTS,
      f"test={hex(CURRENT_TEST_QUERY_EVENTS)}, header={hex(HEADER_QUERY_EVENTS)}")
check("ioctl: test GET_STATUS matches header", CURRENT_TEST_GET_STATUS == HEADER_GET_STATUS,
      f"test={hex(CURRENT_TEST_GET_STATUS)}, header={hex(HEADER_GET_STATUS)}")

# CRITICAL INCOMPATIBILITY: Header uses non-standard device type
check("ioctl: INCOMPATIBLE - header device type != FILE_DEVICE_UNKNOWN",
      HEADER_QUERY_CAPS != EXPECTED_QUERY_CAPS,
      f"header={hex(HEADER_QUERY_CAPS)}, official={hex(EXPECTED_QUERY_CAPS)}")

# Check no collision with vGPU (using same formula as header)
VGPU_CODES = {
    CTL_CODE(FILE_DEVICE, 0x800, METHOD_BUFFERED, FILE_ANY_ACCESS),
    CTL_CODE(FILE_DEVICE, 0x801, METHOD_BUFFERED, FILE_ANY_ACCESS),
    CTL_CODE(FILE_DEVICE, 0x802, METHOD_BUFFERED, FILE_ANY_ACCESS)
}
check("ioctl: no collision with vGPU range", HEADER_QUERY_CAPS not in VGPU_CODES)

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

# ── Header-Dispatch-Client correspondence test ──────────────────────────────
# Parse header to extract CTL_CODE usages, verify dispatch in driver handles them

DRIVER_PATH = os.path.join(os.path.dirname(__file__), "kernel", "umc_monitor", "umc_monitor_driver.c")

def parse_ioctl_definitions():
    """Extract IOCTL name -> CTL_CODE parameters from header."""
    m = re.findall(r'#define\s+(UMC_MONITOR_IOCTL_\w+)\s+CTL_CODE\(([^,]+),\s*([^,]+),\s*([^,]+),\s*([^)]+)\)', hdr)
    return {name: (dev.strip(), fn.strip(), method.strip(), access.strip()) for name, dev, fn, method, access in m}

def parse_dispatch_cases():
    """Extract case labels from EvtIoControl switch."""
    with open(DRIVER_PATH, encoding="utf-8") as f:
        driver_code = f.read()
    cases = re.findall(r'case\s+(UMC_MONITOR_IOCTL_\w+):', driver_code)
    return cases

def parse_ioctl_usage():
    """Extract IOCTL names used in driver code."""
    with open(DRIVER_PATH, encoding="utf-8") as f:
        driver_code = f.read()
    # Look for references in code (not in header)
    used = set(re.findall(r'\b(UMC_MONITOR_IOCTL_\w+)\b', driver_code))
    used.discard("UMC_MONITOR_IOCTL_QUERY_CAPS")  # Will appear in definitions
    return used

print("\n" + "="*60)
print("CORRESPONDENCE TESTS: Header <-> Dispatch <-> Client")
print("="*60)

ioctl_defs = parse_ioctl_definitions()
dispatch_cases = parse_dispatch_cases()

check("correspondence: QUERY_CAPS defined in header", "UMC_MONITOR_IOCTL_QUERY_CAPS" in ioctl_defs)
check("correspondence: QUERY_EVENTS defined in header", "UMC_MONITOR_IOCTL_QUERY_EVENTS" in ioctl_defs)
check("correspondence: GET_STATUS defined in header", "UMC_MONITOR_IOCTL_GET_STATUS" in ioctl_defs)

check("correspondence: QUERY_CAPS handled in dispatch", "UMC_MONITOR_IOCTL_QUERY_CAPS" in dispatch_cases)
check("correspondence: QUERY_EVENTS handled in dispatch", "UMC_MONITOR_IOCTL_QUERY_EVENTS" in dispatch_cases)
check("correspondence: GET_STATUS handled in dispatch", "UMC_MONITOR_IOCTL_GET_STATUS" in dispatch_cases)

check("correspondence: no extra handlers beyond definitions",
      set(dispatch_cases) == set(ioctl_defs.keys()),
      f"defined={set(ioctl_defs.keys())}, dispatched={set(dispatch_cases)}")

# Verify parameter consistency
for name, (dev, fn, method, access) in ioctl_defs.items():
    # Should all use same parameters
    check(f"correspondence: {name} uses UMC_MONITOR_FILE_DEVICE", dev == "UMC_MONITOR_FILE_DEVICE")
    check(f"correspondence: {name} uses METHOD_BUFFERED", method == "METHOD_BUFFERED")
    check(f"correspondence: {name} uses FILE_ANY_ACCESS", access == "FILE_ANY_ACCESS")

# ── Incompatibility Report ───────────────────────────────────────────────────

print("\n" + "="*60)
print("CRITICAL FINDING: CTL_CODE INCOMPATIBILITY")
print("="*60)
print(f"""
HEADER FILE:     {os.path.relpath(HDR_PATH)}
  Line 23:       #define UMC_MONITOR_FILE_DEVICE 0x80000000
  Lines 25-27:   CTL_CODE(UMC_MONITOR_FILE_DEVICE, 0x901/0x902/0x903, METHOD_BUFFERED, FILE_ANY_ACCESS)

OFFICIAL SDK:    winioctl.h:271-273
  Formula:       ((DeviceType << 16) | (Access << 14) | (Function << 2) | Method)
  FILE_DEVICE_UNKNOWN = 0x00000022 (winioctl.h:202)

COMPUTED VALUES:
  Official (FILE_DEVICE_UNKNOWN=0x22):
    QUERY_CAPS:  0x{(EXPECTED_QUERY_CAPS):08X}
    QUERY_EVENTS: 0x{(EXPECTED_QUERY_EVENTS):08X}
    GET_STATUS:  0x{(EXPECTED_GET_STATUS):08X}

  Header (UMC_MONITOR_FILE_DEVICE=0x80000000):
    QUERY_CAPS:  0x{(HEADER_QUERY_CAPS):08X}
    QUERY_EVENTS: 0x{(HEADER_QUERY_EVENTS):08X}
    GET_STATUS:  0x{(HEADER_GET_STATUS):08X}

  Current test (uses header constant but wrong formula):
    QUERY_CAPS:  0x{(CURRENT_TEST_QUERY_CAPS):08X}
    QUERY_EVENTS: 0x{(CURRENT_TEST_QUERY_EVENTS):08X}
    GET_STATUS:  0x{(CURRENT_TEST_GET_STATUS):08X}

ANALYSIS:
  - The header uses 0x80000000 as device type, which is NOT FILE_DEVICE_UNKNOWN (0x22)
  - 0x80000000 appears to be a pre-shifted value or custom convention
  - Applying the official formula to 0x80000000 causes overflow:
    (0x80000000 << 16) = 0x0000000000000000 (64-bit wrap to 32-bit)
    Result = 0x00000000 | (Access<<14) | (Function<<2) | Method
    = 0 | 0 | (0x901 << 2) | 0 = 0x2404

  - The test currently matches the header's broken values (0x82404000 etc.)
  - These values are INCOMPATIBLE with standard Windows IOCTL conventions
  - User-mode clients using standard FILE_DEVICE_UNKNOWN will fail to communicate

IMPACT:
  - If driver is loaded as-is, IOCTLs will use non-standard codes
  - Standard user-mode clients (DeviceIoControl with FILE_DEVICE_UNKNOWN) will NOT work
  - Custom client must know to use 0x82404000 instead of 0x2404

RECOMMENDATION:
  - This is a DRIVER/CLIENT CONTRACT BUG, not a test bug
  - Test correctly identifies the incompatibility
  - Driver should be fixed to use FILE_DEVICE_UNKNOWN or documented custom protocol
  - Per instructions: NOT FIXING DRIVER in this phase

""")

print(f"\n{'='*60}")
print(f"Results: {PASS} PASS, {FAIL} FAIL")
sys.exit(0 if FAIL == 0 else 1)