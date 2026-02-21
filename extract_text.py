#Extract text from the uploaded PDF, save as plain text.
import os
from pathlib import Path
from pypdf import PdfReader
from tqdm import tqdm

PDF_PATH = Path("data/The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND.pdf")
OUT_DIR = Path("data/plain_text")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def extract_pages(pdf_path=PDF_PATH, out_dir=OUT_DIR):
    reader = PdfReader(str(pdf_path))
    for i, page in enumerate(tqdm(reader.pages, desc="Extracting pages")):
        text = page.extract_text() or ""
        # small cleaning
        text = text.strip()
        if not text:
            continue
        out_file = out_dir / f"page_{i+1:04d}.txt"
        out_file.write_text(text, encoding="utf-8")
    print("Extraction complete. Files in:", out_dir)

if __name__ == "__main__":
    extract_pages()
