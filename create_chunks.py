#Split the plain text files into contextual chunks for indexing and fine-tuning.
import os
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter

IN_DIR = Path("data/plain_text")
CHUNKS_DIR = Path("data/chunks")
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

def split_all():
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    files = sorted(IN_DIR.glob("*.txt"))
    chunk_id = 0
    for f in files:
        text = f.read_text(encoding="utf-8")
        docs = splitter.split_text(text)
        for i, chunk in enumerate(docs):
            chunk_file = CHUNKS_DIR / f"chunk_{chunk_id:06d}.txt"
            chunk_file.write_text(chunk, encoding="utf-8")
            chunk_id += 1
    print(f"Saved {chunk_id} chunks to {CHUNKS_DIR}")

if __name__ == "__main__":
    split_all()
