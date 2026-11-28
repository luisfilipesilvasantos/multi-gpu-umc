#!/usr/bin/env python3
"""Normalise a docs corpus to UTF-8 without BOM and report what needed fixing.

  python sanitize_corpus.py DIR --report report.json            # dry run
  python sanitize_corpus.py DIR --report report.json --write    # emit <name>.clean.<ext>
  python sanitize_corpus.py DIR --write --in-place              # rewrite in place

Detection: UTF-8 / UTF-8 BOM / UTF-16 LE,BE (BOM or NUL-pair heuristic) / CP1252 /
Latin-1 / binary. PDFs are never rewritten - their text layer is scanned, and a UTF-16
font encoding is reported as "needs re-extraction".

Artefact cleanup (line numbering preserved): U+2215 -> "/", ligatures -> letters,
NBSP -> space, curly quotes/guillemets -> ASCII, en/em dash -> "-", U+FFFF/U+FFFD and
Private Use Area (Symbol/Wingdings glyphs) dropped, embedded NUL + C1 controls dropped.
"""
import argparse
import json
import os
from collections import Counter

DROP = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x0B, 0x0C, 0x0E, 0x0F,
        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1C, 0x1D,
        0x1E, 0x1F, 0x7F, 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8A, 0x8B, 0x8C, 0x8D, 0x8E, 0x8F, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96,
        0x97, 0x98, 0x99, 0x9A, 0x9B, 0x9C, 0x9D, 0x9E, 0x9F, 0xAD,
        0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF}
SUB = {0xFFFF: "", 0xFFFD: "", 0x2215: "/", 0x2044: "/", 0x2018: "'", 0x2019: "'",
       0x201B: "'", 0x201C: '"', 0x201D: '"', 0x00AB: '"', 0x00BB: '"', 0x2039: "'",
       0x203A: "'", 0x00A0: " ", 0x2007: " ", 0x2008: " ", 0x2009: " ", 0x200A: " ",
       0x202F: " ", 0x2013: "-", 0x2014: "-", 0x2012: "-", 0x2010: "-", 0x2011: "",
       0x2026: "...", 0x22EF: "...", 0xFB00: "ff", 0xFB01: "fi", 0xFB02: "fl",
       0xFB03: "ffi", 0xFB04: "ffl", 0x2022: "*", 0x2023: "*", 0x25B6: ">",
       0x25AA: "*", 0x25CF: "*", 0x25CB: "*", 0x2713: "[ok]", 0x2717: "[no]",
       0x2192: "->", 0x2190: "<-", 0x21D0: "<->"}
PUA = lambda cp: (0xE000 <= cp <= 0xF8FF) or (0xFFF0 <= cp <= 0xFFFF)
CLASSES = {"solidus_as_slash": [0x2215], "unmapped_glyph": [0xFFFF], "pua_glyph": None,
           "embedded_nul": [0x00], "c1_control": None, "nbsp": [0x00A0],
           "smart_quote": [0x2018, 0x2019, 0x201C, 0x201D],
           "dash": [0x2010, 0x2012, 0x2013, 0x2014]}


def clean(t):
    out = []
    for ch in t:
        cp = ord(ch)
        if ch in "\r\n\t":
            out.append(ch)
        elif cp in DROP:
            pass
        elif cp in SUB:
            out.append(SUB[cp])
        elif PUA(cp) or 0x300 <= cp <= 0x36F:
            pass
        else:
            out.append(ch)
    return "".join(out)


def sniff(b):
    if b[:3] == b"\xef\xbb\xbf":
        return "utf-8-sig", b[3:].decode("utf-8", "replace")
    if b[:2] in (b"\xff\xfe", b"\xfe\xff"):
        enc = "utf-16-le" if b[0] == 0xFF else "utf-16-be"
        return enc, b[2:].decode(enc, "replace")
    if b[:5] == b"%PDF-":
        return "pdf-binary", None
    try:
        return "utf-8", b.decode("utf-8")
    except UnicodeError:
        pass
    z = b[:8192]
    if z and z[0::2].count(b"\x00") == len(z[0::2]):
        return "utf-16-le", b.decode("utf-16-le", "replace")
    if z and z[1::2].count(b"\x00") == len(z[1::2]):
        return "utf-16-be", b.decode("utf-16-be", "replace")
    hi = sum(1 for x in b if x >= 0x80)
    if hi and hi / max(len(b), 1) > 0.25:
        return "binary", None
    try:
        return "windows-1252", b.decode("cp1252")
    except UnicodeError:
        return "latin-1", b.decode("latin-1")


def artefacts(t):
    c = Counter(ch for ch in t
                if ord(ch) > 127 or (ord(ch) < 0x20 and ch not in "\r\n\t"))
    got = {}
    for name, cps in CLASSES.items():
        if cps is None:
            got[name] = (sum(n for ch, n in c.items() if PUA(ord(ch)))
                         if name == "pua_glyph" else
                         sum(n for ch, n in c.items() if 0x80 <= ord(ch) <= 0x9F))
        else:
            got[name] = sum(c[chr(cp)] for cp in cps)
    got["non_ascii_total"] = sum(c.values())
    return got


def segments(path):
    """Per embedded source document inside the concatenated corpus."""
    lines = open(path, "rb").read().decode("utf-8", "replace").split("\n")
    bounds = [(i, l.strip()[2:]) for i, l in enumerate(lines, 1)
              if l.strip().startswith("# ") and l.strip()[2:].lower().endswith(".pdf")]
    rows = []
    for k, (start, name) in enumerate(bounds):
        end = bounds[k + 1][0] - 1 if k + 1 < len(bounds) else len(lines)
        seg = "\n".join(lines[start - 1:end])
        a = artefacts(seg)
        rows.append({"doc": name, "lines": f"{start}-{end}", "n_lines": end - start + 1,
                     "bytes": len(seg.encode("utf-8", "replace")),
                     "artefacts": {k2: v for k2, v in a.items() if v}})
    return rows


ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--report", metavar="PATH")
ap.add_argument("--write", action="store_true")
ap.add_argument("--in-place", action="store_true")
ap.add_argument("--corpus", metavar="FILE",
                help="concatenated corpus to break down per embedded source doc "
                     "(default: largest .md under ROOT)")
a = ap.parse_args()

files, summary = [], Counter()
for dirpath, dirs, names in os.walk(a.root):
    for n in sorted(names):
        p = os.path.join(dirpath, n)
        data = open(p, "rb").read()
        enc, text = sniff(data)
        rec = {"path": p, "bytes_in": len(data), "encoding_in": enc,
               "bom_in": data[:3] == b"\xef\xbb\xbf" or data[:2] in (b"\xff\xfe", b"\xfe\xff")}
        if text is None:
            rec["kind"] = "binary"
            if enc == "pdf-binary":
                rec["utf16_text_layers"] = data.count(b"UTF-16") + data.count(b"UCS-2")
                rec["needs"] = "re-extract text layer" if rec["utf16_text_layers"] else "none (binary container)"
            summary["binary"] += 1
            files.append(rec)
            continue
        fixed = clean(text)
        rec["artefacts"] = {k: v for k, v in artefacts(text).items() if v}
        out = fixed.encode("utf-8")
        rec["bytes_out"] = len(out)
        rec["changed"] = out != data
        rec["needs"] = ("re-encode + clean artefacts" if rec["changed"] else "none")
        if rec["changed"]:
            summary["needs_work"] += 1
            if a.write:
                dst = p if a.in_place else os.path.splitext(p)[0] + ".clean" + os.path.splitext(p)[1]
                open(dst, "wb").write(out)
                rec["written"] = dst
        else:
            summary["already_clean"] += 1
        files.append(rec)

corpus = a.corpus or max((r["path"] for r in files
                          if r["path"].lower().endswith(".md") and r.get("kind") != "binary"),
                          key=lambda p: os.path.getsize(p), default=None)
rep = {"root": os.path.abspath(a.root), "mode": "write" if a.write else "dry-run",
       "summary": dict(summary), "artifacts": files}
if corpus:
    rep["embedded_segments"] = segments(corpus)
    rep["corpus"] = corpus
if a.report:
    open(a.report, "w", encoding="utf-8").write(json.dumps(rep, indent=2))

print(f"root={a.root}  files={len(files)} binary={summary['binary']} "
      f"needs_work={summary['needs_work']} already_clean={summary['already_clean']} "
      f"mode={rep['mode']}")
for r in files:
    if r.get("needs", "none") != "none" or r.get("utf16_text_layers"):
        art = r.get("artefacts", {})
        print(f"  {os.path.basename(r['path'])[:60]:60} {r['encoding_in']:12} "
              f"{r['bytes_in']:>10}  {r['needs']:28} pdf_utf16_layers={r.get('utf16_text_layers', 0)} "
              f"{art}")
if corpus:
    print(f"\nembedded docs inside {os.path.basename(corpus)}:")
    for s in rep["embedded_segments"]:
        a_ = s["artefacts"]
        print(f"  {s['doc'][:56]:56} {s['lines']:>13} {s['bytes']:>10}  "
              f"slash2215={a_.get('solidus_as_slash', 0)} "
              f"ffff={a_.get('unmapped_glyph', 0)} pua={a_.get('pua_glyph', 0)} "
              f"nul={a_.get('embedded_nul', 0)} c1={a_.get('c1_control', 0)} nbsp={a_.get('nbsp', 0)}")
