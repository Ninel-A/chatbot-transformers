import pymupdf
import os

PDF_DIR = "data/raw_pdfs"

for root, dirs, files in os.walk(PDF_DIR):
    for file in files:
        if file.endswith(".pdf"):
            path = os.path.join(root, file)
            doc = pymupdf.open(path)
            meta = doc.metadata
            
            # Print just the creation date and title, if they exist
            print(f"File: {file}")
            print(f"  -> Creation Date: {meta.get('creationDate')}")
            print(f"  -> Title: {meta.get('title')}")
            doc.close()