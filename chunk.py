import json
from langchain_text_splitters import RecursiveCharacterTextSplitter

INPUT = "data/extracted.jsonl"
OUTPUT = "data/chunks.jsonl"

def main():
    # 1. Splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,  
        chunk_overlap=150, 
        separators=["\n\n", "\n", "(?<=\. )", " ", ""],
        add_start_index=True
    )

    total_chunks = 0
    with open(INPUT, "r", encoding="utf-8") as fin, \
         open(OUTPUT, "w", encoding="utf-8") as fout:
        
        for line in fin:
            record = json.loads(line)
            
            chunks = splitter.split_text(record["text"])
            
            for i, chunk_text in enumerate(chunks):
                if not chunk_text.strip():
                    continue
                if len(chunk_text.strip()) < 150: 
                    continue

                
                chunk = {
                    "text": chunk_text,
                    "raw_text": chunk_text,
                    "source": record["source"],
                    "page": record["page"],
                    "source_type": record["source_type"],
                    "source_date": record["source_date"],
                    "topic": record["topic"],
                    "chunk_index": i,
                }
                fout.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                total_chunks += 1
                
    print(f"Done. {total_chunks} chunks written to {OUTPUT}")

if __name__ == "__main__":
    main()