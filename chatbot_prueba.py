import os
# Set the Hugging Face cache directory
# os.environ["HF_HOME"] = "E:\\huggingface_cache"  # ignore this line in your local environment
import pickle
import faiss
import torch
import nltk
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from rank_bm25 import BM25Okapi
from nltk.stem.snowball import SnowballStemmer


try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

print("Loading embedding model and index...")
chunks = pickle.load(open("data/chunks.pkl", "rb"))
index = faiss.read_index("data/faiss_index.bin")
embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

print("Preparing Keyword Search...")
stemmer = SnowballStemmer("spanish")
tokenized_corpus = []
for c in chunks:
    words = c["text"].lower().split()
    tokenized_corpus.append([stemmer.stem(w) for w in words])
bm25 = BM25Okapi(tokenized_corpus)

print("Loading generative model...")
generator = pipeline(
    "text-generation", 
    model="Qwen/Qwen2.5-1.5B-Instruct",
    device_map=None,
    dtype=torch.float32 
)

def ask_bot(query):
    qvec = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(qvec.astype("float32"), k=4) 
    
    stopwords = {"que", "es", "la", "el", "los", "las", "un", "una", "de", "en", "y", "sobre", "cuentame", "cuento", "como"}
    raw_query_words = [w for w in query.lower().split() if w not in stopwords and len(w) > 2]
    tokenized_query = [stemmer.stem(w) for w in raw_query_words]
    
    bm25_scores = bm25.get_scores(tokenized_query)
    top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:3]

    retrieved_indices = set()
    for i, idx in enumerate(indices[0]):
        if distances[0][i] < 0.6: 
            retrieved_indices.add(idx)
            
    for idx in top_bm25_indices:
        if bm25_scores[idx] > 0.5: 
            retrieved_indices.add(idx)

    if not retrieved_indices:
        return "Lo siento, no encontré información relevante sobre eso en mis documentos.", []

    sorted_indices = sorted(list(retrieved_indices), key=lambda i: (chunks[i]['source'], chunks[i]['page']))
    context_text = ""
    sources_list = []
    
    for idx in sorted_indices[:4]: 
        c = chunks[idx]
        context_text += f"\n[INICIO DOCUMENTO - Página {c['page']}]\n{c['text']}\n[FIN DOCUMENTO]\n"
        
        source_info = f"{c['source']} (Página {c['page']})"
        if source_info not in sources_list:
            sources_list.append(source_info)
            
    messages = [
        {
            "role": "system", 
            "content": "Eres un asistente experto en historia y cultura boliviana. Tu única tarea es responder la pregunta del usuario basándote EXCLUSIVAMENTE en el 'Texto de referencia' proporcionado. "
                   "Si el texto no contiene la información necesaria para responder, debes decir: 'No encuentro esa información específica en los documentos proporcionados.' "
                   "Si el texto menciona el tema pero de forma indirecta, úsalo para responder, pero sé honesto si la información es limitada."
                   "No intentes adivinar ni completar la información con conocimiento general. "
                   "Para evitar errores, lee cuidadosamente cada documento. Si la respuesta requiere juntar información de varios documentos, hazlo. "
                    "Sé detallado y completo en tu respuesta."
        },
        {
            "role": "user", 
            "content": f"Texto de referencia:\n{context_text}\n\nPregunta: {query}\n\nRespuesta:"
        }
    ]
    
    result = generator(
        messages, 
        max_new_tokens=600,
        do_sample=True,       
        temperature=0.2,      
        top_p=0.9,
        repetition_penalty=1.1  
    )
    
    answer = result[0]["generated_text"][-1]["content"]
    return answer, sources_list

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