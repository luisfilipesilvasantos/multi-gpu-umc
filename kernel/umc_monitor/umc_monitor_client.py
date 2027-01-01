"""
umc_monitor_client.py
Minimal real user-mode client for umc_monitor.sys IOCTLs.
Derives constants from the shared header — does NOT duplicate them.
Run: python umc_monitor_client.py  (prints derived IOCTL codes; no driver needed)
"""
import ctypes
import os
import re

HEADER = os.path.join(os.path.dirname(__file__), "umc_monitor_ioctl.h")


def to_int(raw):
    """Map a header token to an int: hex/decimal literal, or known symbolic name."""
    symbolic = {
        "FILE_DEVICE_UNKNOWN": 0x00000022,  # winioctl.h:202
        "METHOD_BUFFERED": 0,               # winioctl.h
        "METHOD_IN_DIRECT": 1,
        "METHOD_OUT_DIRECT": 2,
        "METHOD_NEITHER": 3,
        "FILE_ANY_ACCESS": 0,               # km/wdm.h:7553
        "FILE_READ_ACCESS": 0x0001,
        "FILE_WRITE_ACCESS": 0x0002,
    }
    stripped = raw.strip()
    if stripped in symbolic:
        return symbolic[stripped]
    return int(stripped, 0)


def parse_header(path):
    """Read umc_monitor_ioctl.h; return (file_device, {ioctl_name: code})."""
    with open(path, "r", encoding="ascii", errors="replace") as f:
        src = f.read()

    # UMC_MONITOR_FILE_DEVICE may be FILE_DEVICE_UNKNOWN or a literal
    m = re.search(r"#define\s+UMC_MONITOR_FILE_DEVICE\s+(.+?)(?:/\*.*\*?/)?$", src, re.MULTILINE)
    if not m:
        raise ValueError("UMC_MONITOR_FILE_DEVICE not found in header")
    file_device = to_int(m.group(1))

    # Official CTL_CODE formula (winioctl.h:271):
    # ((DeviceType << 16) | (Access << 14) | (Function << 2) | Method)
    def ctl_code(device_type, function, method, access):
        return (device_type << 16) | (access << 14) | (function << 2) | method

    def resolve(raw):
        raw = raw.strip()
        if raw == "UMC_MONITOR_FILE_DEVICE":
            return file_device
        return to_int(raw)

    ioctls = {}
    for m in re.finditer(
        r"#define\s+(UMC_MONITOR_IOCTL_\w+)\s+CTL_CODE\(\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^)]+)\)",
        src,
    ):
        name, dev, fn, meth, acc = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        ioctls[name] = ctl_code(resolve(dev), resolve(fn), resolve(meth), resolve(acc))

    return file_device, ioctls


FILE_DEVICE, IOCTL_CODES = parse_header(HEADER)
IOCTL_QUERY_CAPS = IOCTL_CODES["UMC_MONITOR_IOCTL_QUERY_CAPS"]
IOCTL_QUERY_EVENTS = IOCTL_CODES["UMC_MONITOR_IOCTL_QUERY_EVENTS"]
IOCTL_GET_STATUS = IOCTL_CODES["UMC_MONITOR_IOCTL_GET_STATUS"]

# Struct definitions matching umc_monitor_ioctl.h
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


def open_monitor_device():
    """Open the umc_monitor device handle (user-mode, no admin needed if ACL allows)."""
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    handle = ctypes.windll.kernel32.CreateFileW(
        r"\\.\UMC_MONITOR",
        0x80000000 | 0x40000000,  # GENERIC_READ | GENERIC_WRITE (IOCTLs are read-only)
        0,                        # exclusive
        None,                     # default security
        3,                        # OPEN_EXISTING
        0,                        # FILE_ATTRIBUTE_NORMAL
        None                      # no template
    )
    if handle == INVALID_HANDLE_VALUE or handle == 0:
        raise ctypes.WinError(ctypes.get_last_error())
    return handle


def query_caps(handle):
    """Send IOCTL_UMC_MONITOR_QUERY_CAPS (METHOD_BUFFERED, In==Out)."""
    caps = UMC_MONITOR_CAPS()
    bytes_returned = ctypes.c_uint32(0)
    ok = ctypes.windll.kernel32.DeviceIoControl(
        handle,
        IOCTL_QUERY_CAPS,
        ctypes.byref(caps),
        ctypes.sizeof(caps),
        ctypes.byref(caps),
        ctypes.sizeof(caps),
        ctypes.byref(bytes_returned),
        0,
    )
    return ok, caps


def query_events(handle, max_events=64):
    """Send IOCTL_UMC_MONITOR_QUERY_EVENTS (METHOD_BUFFERED, In==Out)."""
    req = UMC_MONITOR_EVENTS_QUERY()
    req.MaxEvents = max_events
    resp = UMC_MONITOR_EVENTS_QUERY()
    bytes_returned = ctypes.c_uint32(0)
    ok = ctypes.windll.kernel32.DeviceIoControl(
        handle,
        IOCTL_QUERY_EVENTS,
        ctypes.byref(req),
        ctypes.sizeof(req),
        ctypes.byref(resp),
        ctypes.sizeof(resp),
        ctypes.byref(bytes_returned),
        0,
    )
    return ok, resp


def get_status(handle):
    """Send IOCTL_UMC_MONITOR_GET_STATUS (zero-length input, 64-byte output)."""
    bytes_returned = ctypes.c_uint32(0)
    out = ctypes.create_string_buffer(64)
    ok = ctypes.windll.kernel32.DeviceIoControl(
        handle,
        IOCTL_GET_STATUS,
        None,
        0,
        out,
        64,
        ctypes.byref(bytes_returned),
        0,
    )
    return ok, bytes_returned.value


if __name__ == "__main__":
    print(f"FILE_DEVICE = 0x{FILE_DEVICE:08X} (FILE_DEVICE_UNKNOWN)")
    print(f"IOCTL_QUERY_CAPS   = 0x{IOCTL_QUERY_CAPS:08X}")
    print(f"IOCTL_QUERY_EVENTS = 0x{IOCTL_QUERY_EVENTS:08X}")
    print(f"IOCTL_GET_STATUS   = 0x{IOCTL_GET_STATUS:08X}")
    print("\nConstants derived from umc_monitor_ioctl.h — no driver required for this step.")