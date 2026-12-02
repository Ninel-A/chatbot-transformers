import json
from pathlib import Path

import pymupdf

data = Path(__file__).resolve().parent / "data"
pdfs = sorted(
    path for path in (data / "raw_pdfs").iterdir()
    if path.is_file() and path.suffix.lower() == ".pdf"
)

if not pdfs:
    raise SystemExit("Coloca al menos un PDF dentro de data/raw_pdfs.")

total = 0
with (data / "extracted.jsonl").open("w", encoding="utf-8") as salida:
    for pdf in pdfs:
        with pymupdf.open(pdf) as documento:
            metadata = documento.metadata or {}
            fecha = metadata.get("creationDate") or metadata.get("modDate")
            if fecha and fecha.startswith("D:"):
                fecha = fecha[2:6]

            for numero, pagina in enumerate(documento, start=1):
                texto = pagina.get_text(sort=True).strip()
                if texto:
                    registro = {
                        "text": texto,
                        "source": pdf.name,
                        "page": numero,
                        "source_type": "pdf",
                        "source_date": fecha,
                    }
                    salida.write(json.dumps(registro, ensure_ascii=False) + "\n")
                    total += 1

print(f"Se guardaron {total} páginas en data/extracted.jsonl.")