import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

DATA = Path(__file__).resolve().parent / "data"
MODELO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def main():
    entrada = DATA / "chunks.jsonl"
    if not entrada.exists():
        raise SystemExit("Falta data/chunks.jsonl. Ejecuta chunk.py primero.")

    with entrada.open(encoding="utf-8") as archivo:
        fragmentos = [json.loads(linea) for linea in archivo if linea.strip()]

    if not fragmentos:
        raise SystemExit("chunks.jsonl está vacío.")

    modelo = SentenceTransformer(MODELO)
    vectores = modelo.encode(
        [fragmento["text"] for fragmento in fragmentos],
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    indice = faiss.IndexFlatIP(vectores.shape[1])
    indice.add(vectores)

    faiss.write_index(indice, str(DATA / "faiss_index.bin"))
    (DATA / "fragmentos_indexados.json").write_text(
        json.dumps(fragmentos, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Se indexaron {indice.ntotal} fragmentos.")


if __name__ == "__main__":
    main()