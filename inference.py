# src/infer/chatbot_infer.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from peft import PeftModel

# ============================
# Paths
# ============================
BASE_MODEL = "tiiuae/Falcon3-3B-Instruct"
LORA_WEIGHTS = r"C:\Users\nikes\Documents\falcon3b_lora_medical"  # your LoRA folder
DB_FAISS_PATH = "vectorstore/db_faiss"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ============================
# Load fine-tuned model
# ============================
print("🔹 Loading Falcon + LoRA...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)
model = PeftModel.from_pretrained(
    base_model,
    LORA_WEIGHTS,
    device_map="auto",
    offload_folder="D:/Chatbot/offload"
)

# ============================
# Load FAISS Vector DB
# ============================
print("🔹 Loading FAISS database...")
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
retriever = db.as_retriever(search_kwargs={"k": 3})

# ============================
# RAG Pipeline
# ============================
def ask(query: str):
    """Retrieve context from FAISS and generate an answer."""
    context_docs = retriever.get_relevant_documents(query)
    context = "\n".join([doc.page_content for doc in context_docs])
    prompt = f"""You are a medical assistant.
Use the following context to answer the question truthfully.
If the context does not contain enough information, reply "I don't know."

Context:
{context}

Question: {query}
Answer:"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=True,
        temperature=0.3,
        eos_token_id=tokenizer.eos_token_id
    )
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    sources = [d.metadata["source"] for d in context_docs]
    answer = answer.split("Answer:")[-1].strip()
    return answer, sources

if __name__ == "__main__":
    print("✅ Falcon Medical Chatbot Ready!\n")
    while True:
        q = input("You: ")
        if q.lower() in ["exit", "quit"]:
            break
        ans, src = ask(q)
        print("\nAssistant:", ans)
        print("Sources:", src, "\n")
