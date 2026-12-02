import json

import faiss
from sentence_transformers import SentenceTransformer

from index import DATA, MODELO

pregunta = input("Pregunta: ").strip()
if not pregunta:
    raise SystemExit("Escribe una pregunta.")

ruta_indice = DATA / "faiss_index.bin"
ruta_fragmentos = DATA / "fragmentos_indexados.json"
if not ruta_indice.exists() or not ruta_fragmentos.exists():
    raise SystemExit("Ejecuta index.py para crear el índice y sus fragmentos.")

indice = faiss.read_index(str(ruta_indice))
fragmentos = json.loads(ruta_fragmentos.read_text(encoding="utf-8"))
if indice.ntotal == 0 or indice.ntotal != len(fragmentos):
    raise SystemExit("Vuelve a ejecutar index.py para reconstruir el índice.")

modelo = SentenceTransformer(MODELO)
vector = modelo.encode([pregunta], normalize_embeddings=True).astype("float32")
_, posiciones = indice.search(vector, min(3, indice.ntotal))

for numero, posicion in enumerate(posiciones[0], start=1):
    fragmento = fragmentos[int(posicion)]
    print(f"\n{numero}. {fragmento['source']} · página {fragmento['page']} del PDF")
    print(fragmento["text"])