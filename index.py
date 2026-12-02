import json
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INPUT = "data/chunks.jsonl"
INDEX_OUT = "data/faiss_index.bin"
CHUNKS_OUT = "data/chunks.pkl"

def main():
    # Load chunks
    chunks = []
    with open(INPUT, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    print(f"Loaded {len(chunks)} chunks")

    # Embed
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    print(f"Embeddings shape: {embeddings.shape}")

    # Build FAISS index
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings.astype(np.float32))
    faiss.write_index(index, INDEX_OUT)

    # Save chunks in the same order as the index
    with open(CHUNKS_OUT, "wb") as f:
        pickle.dump(chunks, f)

    print(f"Index saved to {INDEX_OUT}, chunks saved to {CHUNKS_OUT}")

if __name__ == "__main__":
    main()