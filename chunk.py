import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

data = Path(__file__).resolve().parent / "data"

temas = {
    "Cochabamba_en_la_Mano.pdf": "Historia y cultura de Cochabamba",
}

separador = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=75,
)

total = 0

with (data / "extracted.jsonl").open(encoding="utf-8") as entrada:
    with (data / "chunks.jsonl").open("w", encoding="utf-8") as salida:
        for linea in entrada:
            if not linea.strip():
                continue

            pagina = json.loads(linea)
            texto = " ".join(pagina["text"].split())
            tema = temas.get(pagina["source"], Path(pagina["source"]).stem)

            for numero, fragmento in enumerate(separador.split_text(texto)):
                registro = {
                    **pagina,
                    "text": fragmento,
                    "topic": tema,
                    "chunk_index": numero,
                }
                salida.write(json.dumps(registro, ensure_ascii=False) + "\n")
                total += 1

print(f"Se guardaron {total} fragmentos en data/chunks.jsonl.")