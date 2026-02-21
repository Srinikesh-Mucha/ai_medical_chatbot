# src/index/build_faiss.py
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

CHUNKS_DIR = Path("data/chunks")
DB_FAISS_PATH = Path("vectorstore/db_faiss")

def build_index():
    texts = []
    metadatas = []
    for p in sorted(CHUNKS_DIR.glob("*.txt")):
        txt = p.read_text(encoding="utf-8")
        texts.append(txt)
        metadatas.append({"source": str(p)})

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    docs = [Document(page_content=t, metadata=m) for t,m in zip(texts, metadatas)]
    db = FAISS.from_documents(docs, embeddings)
    DB_FAISS_PATH.mkdir(parents=True, exist_ok=True)
    db.save_local(str(DB_FAISS_PATH))
    print("FAISS index saved to", DB_FAISS_PATH)

if __name__ == "__main__":
    build_index()
