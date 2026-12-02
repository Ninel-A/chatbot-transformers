import json
import os
import re
import pymupdf

PDF_DIR = "data/raw_pdfs"
OUTPUT = "data/extracted.jsonl"

def extract_pdf(path):
    doc = pymupdf.open(path)
    pdf_meta = doc.metadata or {}
    
    source_date = pdf_meta.get("creationDate") or pdf_meta.get("modDate")
    if source_date and isinstance(source_date, str) and source_date.startswith("D:"):
        source_date = source_date[2:6]
    else:
        source_date = None

    filename = os.path.basename(path)
    folder_name = os.path.basename(os.path.dirname(path))
    topic = folder_name.capitalize() if folder_name != "raw_pdfs" else "General"

    for page_num, page in enumerate(doc):
        text = page.get_text("text", sort=True) 
        
        if not text.strip():
            continue 
            
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        lines = text.split('\n')
        cleaned_lines = [line for line in lines if not re.match(r'^\s*[-–—]?\s*\d{1,3}\s*[-–—]?\s*$', line)]
        text = '\n'.join(cleaned_lines)

        yield {
            "text": text,
            "source": filename,
            "page": page_num + 1,
            "source_type": "pdf",
            "source_date": source_date,
            "topic": topic,
        }
    doc.close()


def main():
    os.makedirs("data", exist_ok=True)
    
    pdf_paths = []
    for root, dirs, files in os.walk(PDF_DIR):
        for file in files:
            if file.lower().endswith(".pdf"):
                pdf_paths.append(os.path.join(root, file))

    if not pdf_paths:
        print(f"No PDFs found in {PDF_DIR} or its subfolders.")
        return

    with open(OUTPUT, "w", encoding="utf-8") as f:
        total_pages = 0
        for path in pdf_paths:
            filename = os.path.basename(path)
            print(f"Extracting: {filename}")
            
            for record in extract_pdf(path):
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_pages += 1
                
    print(f"Done. {total_pages} pages written to {OUTPUT}")

if __name__ == "__main__":
    main()