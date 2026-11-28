import fitz
from pathlib import Path

all_text = []

for pdf in Path(".").glob("*.pdf"):
    print(f"Lendo {pdf.name}")

    try:
        doc = fitz.open(pdf)

        content = ""

        for page in doc:
            content += page.get_text()

        all_text.append(
            f"\n\n# {pdf.name}\n\n{content}"
        )

    except Exception as e:
        print(f"Erro em {pdf.name}: {e}")

Path("ALL_CUDA_DOCS.md").write_text(
    "\n".join(all_text),
    encoding="utf-8"
)

print("Concluído.")
