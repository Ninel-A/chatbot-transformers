import os
# Set the Hugging Face cache directory
# os.environ["HF_HOME"] = "E:\\huggingface_cache"  # ignore this line in your local environment
import pickle
import faiss
import torch
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from rank_bm25 import BM25Okapi

print("Loading embedding model and index...")
chunks = pickle.load(open("data/chunks.pkl", "rb"))
index = faiss.read_index("data/faiss_index.bin")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Preparing Keyword Search...")
tokenized_corpus = [c["text"].lower().split() for c in chunks]
bm25 = BM25Okapi(tokenized_corpus)

print("Loading generative model...")
generator = pipeline(
    "text-generation", 
    model="Qwen/Qwen2.5-1.5B-Instruct",
    device_map=None,
    dtype=torch.float32 
)

def ask_bot(query):
    # 1. VECTOR SEARCH
    qvec = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(qvec.astype("float32"), k=4) 
    
    # 2. SMARTER KEYWORD SEARCH
    # Ignore short filler words (la, el, un, de, que, etc.)
    stopwords = {"que", "es", "la", "el", "los", "las", "un", "una", "de", "en", "y", "sobre", "cuentame", "cuento", "como"}
    tokenized_query = [word for word in query.lower().split() if word not in stopwords and len(word) > 2]
    
    bm25_scores = bm25.get_scores(tokenized_query)
    top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:3]

    # 3. MERGE RESULTS
    retrieved_indices = set()
    for i, idx in enumerate(indices[0]):
        if distances[0][i] < 0.6: 
            retrieved_indices.add(idx)
            
    for idx in top_bm25_indices:
        if bm25_scores[idx] > 0.5: 
            retrieved_indices.add(idx)

    if not retrieved_indices:
        return "Lo siento, no encontré información relevante sobre eso en mis documentos.", []

    # 4. BUILD CONTEXT
    context_text = ""
    sources_list = []
    
    for idx in list(retrieved_indices)[:4]: 
        c = chunks[idx]
        context_text += f"\n[INICIO DOCUMENTO - Página {c['page']}]\n{c['text']}\n[FIN DOCUMENTO]\n"
        
        source_info = f"{c['source']} (Página {c['page']})"
        if source_info not in sources_list:
            sources_list.append(source_info)
            
    # generate
    messages = [
        {
            "role": "system", 
            "content": "Eres un asistente experto en historia, cultura y literatura de Bolivia. "
                       "Responde a la pregunta del usuario utilizando ÚNICAMENTE la información del contexto proporcionado. "
                       "Si el contexto no contiene la respuesta, di exactamente: 'Lo siento, no tengo esa información en mis documentos.' "
                       "NO inventes información ni uses conocimiento externo. "
                       "Sé detallado y completo en tu respuesta."
        },
        {
            "role": "user", 
            "content": f"Texto de referencia:\n{context_text}\n\nPregunta: {query}\n\nRespuesta:"
        }
    ]
    
    result = generator(
        messages, 
        max_new_tokens=500,
        do_sample=False, 
        repetition_penalty=1.1 
    )
    
    answer = result[0]["generated_text"][-1]["content"]
    return answer, sources_list

# console loop
if __name__ == "__main__":
    print("\n" + "="*50)
    print("Chatbot de Cultura e Historia Boliviana")
    print("Escribe 'salir' para terminar.")
    print("="*50 + "\n")
    
    while True:
        user_input = input("Tú: ").strip().strip('"')
        if user_input.lower() in ["salir", "exit", "quit"]:
            break
        if not user_input:
            continue
            
        print("\nBuscando en los documentos...")
        response, sources = ask_bot(user_input)
        
        print(f"\nBot: {response}\n")
        
        if sources:
            print("Fuentes consultadas:")
            for src in sources:
                print(f"  - {src}")
        print("-" * 50)