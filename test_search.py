import pickle
import faiss
from sentence_transformers import SentenceTransformer

chunks = pickle.load(open("data/chunks.pkl", "rb"))
index = faiss.read_index("data/faiss_index.bin")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

query = "¿Qué es el folklore de Cochabamba?" 
qvec = embedder.encode([query], convert_to_numpy=True)

distances, indices = index.search(qvec.astype("float32"), 3)

print(f"\n--- Results for: '{query}' ---\n")
for i, idx in enumerate(indices[0]):
    c = chunks[idx]
    print(f"[{i+1}] Distance: {distances[0][i]:.4f} | Source: {c['source']} (Page {c['page']}) | Topic: {c['topic']}")
    print(f"Text snippet: {c['text'][:250].replace(chr(10), ' ')}...\n")