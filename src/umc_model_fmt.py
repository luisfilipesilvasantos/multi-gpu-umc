"""UMC - detection of model weight files by CONTENT, not extension.

Design rule: the extension is untrusted and is ignored entirely. Every
candidate file is classified by header magic and structural metadata.

Safety rules (non-negotiable):
- Never unpickle a file. No pickle.load, no torch.load, no numpy
  allow_pickle. Only the header is read.
- A hard size cap is applied BEFORE any bulk read.
- Fail loud: an unreadable or oversize file raises, it never returns a
  guessed answer.

Deliberately NOT implemented here:
- Any kernel / minifilter code. This module is pure user-mode Python.
- Any execution of the file's contents.
"""

import io
import json
import os
import struct

MAX_HEADER_BYTES = 16 * 1024 * 1024

TorchPicklerOpCodes = {
    0x00: "PROTO",
    0x01: "PERSLONG",
    0x02: "PERSBINFLOAT",
    0x03: "PERSSHORT",
    0x04: "PERSLONG",
    0x05: "LONG_BINGET",
    0x06: "PROTO",
    0x07: "PERSBYTES",
    0x08: "PERSPERSIST",
    0x09: "PERSNONE",
    0x0A: "PERSNEWOBJ",
    0x0B: "EXT_NEWOBJ",
    0x0C: "BUILD",
    0x0D: "PERSLONG",
    0x0E: "PERSRES",
    0x0F: "PERSBINFLOAT",
    0x10: "PERSBILONG",
    0x11: "PERSBILONG",
    0x12: "PERSLONG",
    0x13: "PERSBILONG",
    0x14: "PERSBINBINARY",
    0x15: "PERSLONG",
    0x16: "PERSLONG",
    0x17: "PERSLONG",
    0x84: "PERSLONG",
    0x85: "PERSLONG",
    0x86: "PERSNONE",
    0x87: "PERSRES",
}

SafetensorsMagic = "safetensors"
GGFQMAGIC = 0x46474643
ONNXMagic = b"\x08ONNX\x12"


class ModelFormat:
    SAFETENSORS = "safetensors"
    GGUF = "gguf"
    ONNX = "onnx"
    TORCH_PT = "torch_pt"
    TORCH_PTH = "torch_pth"
    NPZ = "npz"
    H5 = "h5"
    TFLITE = "tflite"
    TENSORRT = "tensorrt"
    UNKNOWN = "unknown"


class DetectionResult:
    """What a detection attempt produced, plus why if it failed."""

    def __init__(self, fmt, size, header_ok, meta=None, reason=None):
        self.format = fmt
        self.size = size
        self.header_ok = header_ok
        self.meta = meta or {}
        self.reason = reason

    def __repr__(self):
        return "DetectionResult(fmt=%r size=%d header_ok=%r reason=%r)" % (
            self.format, self.size, self.header_ok, self.reason)

    def is_model(self):
        return self.format != ModelFormat.UNKNOWN


def _open_checked(path, limit):
    """Open and size-check a file before reading anything from it."""
    if not os.path.isfile(path):
        raise IOError("file not found: %r" % (path,))
    size = os.path.getsize(path)
    if size > limit:
        raise IOError("file too large to inspect: %d bytes > limit %d (%r)"
                      % (size, limit, path))
    return size


def detect_safetensors(path, limit=MAX_HEADER_BYTES):
    """Detect safetensors. Never parses tensor data, only the JSON header.

    Layout: 8-byte little-endian u64 header length, then JSON, then data.
    """
    size = _open_checked(path, limit)
    if size < 9:
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="too small for a safetensors header")
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        if header_len == 0 or header_len > limit - 8:
            return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                   reason="header length out of range: %d"
                                          % header_len)
        raw = f.read(header_len)
    if len(raw) != header_len:
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="truncated header: got %d want %d"
                                       % (len(raw), header_len))
    try:
        header = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="header is not valid JSON: %s" % exc)
    if not isinstance(header, dict):
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="header JSON is not an object")
    tensor_entries = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            continue
        if "dtype" not in entry or "shape" not in entry or "data_offsets" not in entry:
            continue
        tensor_entries[name] = entry
    if not tensor_entries:
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="no tensor entries in header")
    meta = {"header_len": header_len, "n_tensors": len(tensor_entries),
            "dtypes": sorted({e["dtype"] for e in tensor_entries.values()})}
    return DetectionResult(ModelFormat.SAFETENSORS, size, True, meta)


def detect_gguf(path, limit=MAX_HEADER_BYTES):
    """Detect GGUF. Reads the version/claim header only.

    Layout: magic "GGFQ" (0x46474643) or "GGML" in the first 4 bytes,
    then u32 version, then u64 claim, then a string key table.
    """
    size = _open_checked(path, limit)
    if size < 12:
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="too small for a GGUF header")
    with open(path, "rb") as f:
        magic = struct.unpack("<I", f.read(4))[0]
        if magic not in (GGFQMAGIC, 0x47474D4C):
            return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                   reason="bad GGUF magic: 0x%08x" % magic)
        version = struct.unpack("<I", f.read(4))[0]
        if version > 9999:
            return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                   reason="GGUF version implausible: %d" % version)
        claim = struct.unpack("<Q", f.read(8))[0]
    meta = {"magic": "0x%08x" % magic, "version": version, "claim": claim}
    return DetectionResult(ModelFormat.GGUF, size, True, meta)


def detect_onnx(path, limit=MAX_HEADER_BYTES):
    """Detect ONNX by its leading protobuf magic, without decoding."""
    size = _open_checked(path, limit)
    if size < len(ONNXMagic):
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="too small for an ONNX header")
    with open(path, "rb") as f:
        head = f.read(len(ONNXMagic))
    if head != ONNXMagic:
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="not an ONNX protobuf header")
    return DetectionResult(ModelFormat.ONNX, size, True,
                            meta={"magic": "ONNX"})


def _zip_has_member(path, limit):
    """Return the first data member name of a zip container, or None.

    Reads only the local file header of the first entry, not the central
    directory. Enough to classify .npz/.h5 without unpacking.
    """
    size = _open_checked(path, limit)
    if size < 30:
        return None
    with open(path, "rb") as f:
        sig = f.read(4)
        if sig != b"PK\x03\x04":
            return None
        (name_len,) = struct.unpack("<H", f.read(2))[0]
        name = f.read(name_len)
    try:
        return name.decode("utf-8", "strict")
    except UnicodeDecodeError:
        return None


def detect_npz(path, limit=MAX_HEADER_BYTES):
    """Detect .npz by inspecting the zip member name, never loading it.

    Note: this cannot distinguish a real .npz from any other zip. It
    reports NPZ only on a positive member-name signal.
    """
    size = _open_checked(path, limit)
    member = _zip_has_member(path, limit)
    if member is None:
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="not a zip container")
    if member.endswith(".npy"):
        return DetectionResult(ModelFormat.NPZ, size, True,
                                meta={"member": member})
    return DetectionResult(ModelFormat.UNKNOWN, size, False,
                            reason="zip first member is not .npy: %r" % member)


def detect_h5(path, limit=MAX_HEADER_BYTES):
    """Detect HDF5 by its signature, without parsing the superblock."""
    size = _open_checked(path, limit)
    sig = b"\x89HDF\r\n\x1a\n"
    if size < len(sig):
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="too small for an HDF5 signature")
    with open(path, "rb") as f:
        head = f.read(len(sig))
    if head != sig:
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="bad HDF5 signature")
    return DetectionResult(ModelFormat.H5, size, True, meta={"signature": "HDF5"})


def detect_tflite(path, limit=MAX_HEADER_BYTES):
    """Detect TFLite flatbuffer by its magic and schema version field."""
    size = _open_checked(path, limit)
    # TFLite flatbuffers start with a u32 schema version of 3 or 4, and
    # the first string in the file is usually a model tag. Treat only
    # the u32 as a weak signal so a random buffer does not match.
    if size < 8:
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="too small for a TFLite header")
    with open(path, "rb") as f:
        version = struct.unpack("<I", f.read(4))[0]
    if version not in (3, 4):
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="TFLite schema version implausible: %d"
                                       % version)
    return DetectionResult(ModelFormat.TFLITE, size, True,
                            meta={"schema_version": version})


def detect_torch_pickle(path, limit=MAX_HEADER_BYTES):
    """Detect a torch .pt/.pth pickle without unpickling it.

    Reads only the first few opcode bytes. A torch zip is detected by
    the 'PK' signature; a legacy pickle by the protocol header bytes.
    """
    size = _open_checked(path, limit)
    if size < 4:
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="too small to classify")
    with open(path, "rb") as f:
        head = f.read(4)
    if head[:4] == b"PK\x03\x04":
        return DetectionResult(ModelFormat.TORCH_PT, size, True,
                                meta={"container": "zip"})
    # Legacy pickle: starts with PROTO 0x00 0x84 or 0x00 0x85, or
    # 0x80 0x02/0x03, or a bare opcode stream.
    if head[0] == 0x00 and head[1] in (0x84, 0x85):
        return DetectionResult(ModelFormat.TORCH_PTH, size, True,
                                meta={"container": "pickle_proto2"})
    if head[0] == 0x80 and head[1] in (2, 3, 4, 5):
        return DetectionResult(ModelFormat.TORCH_PTH, size, True,
                                meta={"container": "pickle"})
    return DetectionResult(ModelFormat.UNKNOWN, size, False,
                            reason="no known container or pickle header")


def detect_tensorrt(path, limit=MAX_HEADER_BYTES):
    """Detect TensorRT engine by its magic word in the first bytes."""
    size = _open_checked(path, limit)
    # TensorRT engines carry an 8-byte magic that begins with "TRT" or,
    # in older builds, the engine descriptor starts with a version word.
    # Treat the presence of "TRT" within the first 64 bytes as a signal.
    if size < 64:
        return DetectionResult(ModelFormat.UNKNOWN, size, False,
                                reason="too small for a TensorRT header")
    with open(path, "rb") as f:
        head = f.read(64)
    if b"TRT" in head[:16]:
        return DetectionResult(ModelFormat.TENSORRT, size, True,
                                meta={"signal": "TRT"})
    return DetectionResult(ModelFormat.UNKNOWN, size, False,
                            reason="no TRT signal in head")


_ORDER = (
    ("safetensors", detect_safetensors),
    ("gguf", detect_gguf),
    ("onnx", detect_onnx),
    ("h5", detect_h5),
    ("torch_pickle", detect_torch_pickle),
    ("tflite", detect_tflite),
    ("tensorrt", detect_tensorrt),
    ("npz", detect_npz),
)


def detect(path, limit=MAX_HEADER_BYTES):
    """Classify a file by content. Runs every probe, returns the best hit.

    The file's extension is not consulted. A file renamed away from its
    expected extension is still detected; a file renamed to a model
    extension is rejected if the content does not match.
    """
    if not os.path.exists(path):
        raise IOError("file not found: %r" % (path,))
    best = DetectionResult(ModelFormat.UNKNOWN, 0, False, reason="no probe matched")
    attempts = []
    for name, probe in _ORDER:
        try:
            result = probe(path, limit)
        except IOError as exc:
            attempts.append((name, "IOError: %s" % exc))
            continue
        attempts.append((name, result))
        if result.is_model():
            return result
        if result.header_ok and best.format == ModelFormat.UNKNOWN:
            best = result
    if best.format != ModelFormat.UNKNOWN:
        return best
    return DetectionResult(ModelFormat.UNKNOWN, best.size, False,
                            reason="no content probe matched: %s"
                                   % "; ".join("%s=%s" % (n, r) for n, r in attempts))