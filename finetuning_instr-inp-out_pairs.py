#Turn raw text chunks into instruction–response training pairs for fine-tuning.
import os
from pathlib import Path
import json
from tqdm import tqdm

CHUNKS_DIR = Path("data/chunks")
FT_DIR = Path("data/finetune")
FT_DIR.mkdir(parents=True, exist_ok=True)

def create_pairs():
    pairs = []
    for f in tqdm(sorted(CHUNKS_DIR.glob("*.txt"))):
        chunk = f.read_text(encoding="utf-8").strip()
        if not chunk:
            continue
        # Simple instruction: "Answer medical question about this text."
        instruction = "Given the context, answer medical questions accurately using only the context. If not present, say 'I don't know.'"
        # We'll use the chunk as 'context' in prompt engineering; for LoRA, we'll format as instruction->response where response is a short summary
        response = chunk[:1000]  # keep response limited; or better: summarize automatically (optional)
        # Format as SFT/Instruction tuning record:
        record = {
            "instruction": instruction,
            "input": chunk,
            "output": response
        }
        pairs.append(record)
    # Write to jsonl
    out_file = FT_DIR / "finetune_data.jsonl"
    with out_file.open("w", encoding="utf-8") as fh:
        for r in pairs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("Wrote", out_file, "with", len(pairs), "records")

if __name__ == "__main__":
    create_pairs()
