#!/usr/bin/env python3
"""
CUDA Knowledge Base Query Tool
Use this to search the knowledge base before writing CUDA code.
"""
import json
import sys

KB_PATH = "D:/ComfyUI_windows_portable_nvidia_cu126/ComfyUI_windows_portable/UMC_v4_strata/knowledge_base.json"

def load_kb():
    with open(KB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def search(term, kb=None):
    if kb is None:
        kb = load_kb()
    term_lower = term.lower()
    results = []
    for category, terms in kb["index"].items():
        for kw, pdf in terms:
            if term_lower in kw.lower() or kw.lower() in term_lower:
                results.append({"category": category, "keyword": kw, "source": pdf})
    return results

def search_category(category, kb=None):
    if kb is None:
        kb = load_kb()
    if category in kb["index"]:
        return kb["index"][category]
    return []

def get_pdf_info(pdf_name, kb=None):
    if kb is None:
        kb = load_kb()
    return kb["pdfs"].get(pdf_name, {})

def main():
    if len(sys.argv) < 2:
        kb = load_kb()
        print("Usage: python query_kb.py <search_term> [--category <cat>] [--info <pdf>]")
        print("\nCategories:", list(kb["index"].keys()))
        print("\nExamples:")
        print("  python query_kb.py coalescing")
        print("  python query_kb.py --category multi_gpu")
        print("  python query_kb.py --info CUDA_C_Programming_Guide.pdf")
        return

    kb = load_kb()

    if sys.argv[1] == "--category" and len(sys.argv) > 2:
        cat = sys.argv[2]
        results = search_category(cat, kb)
        print(f"Category '{cat}': {len(results)} terms")
        for kw, pdf in results:
            print(f"  - {kw} (from {pdf})")
    elif sys.argv[1] == "--info" and len(sys.argv) > 2:
        info = get_pdf_info(sys.argv[2], kb)
        print(f"PDF: {sys.argv[2]}")
        print(f"  Pages: {info.get('pages', 'N/A')}")
        print(f"  Text length: {info.get('text_length', 'N/A')} chars")
    else:
        term = sys.argv[1]
        results = search(term, kb)
        print(f"Search '{term}': {len(results)} results")
        for r in results:
            print(f"  [{r['category']}] {r['keyword']} -> {r['source']}")

if __name__ == "__main__":
    main()
PYEOF