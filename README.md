# 🏥 AI Medical Chatbot (RAG + LoRA Fine-Tuned LLM)

An end-to-end AI-powered Medical Question Answering System built using:

🔎 Retrieval-Augmented Generation (RAG)

🧠 Fine-tuned Falcon 3B LLM using LoRA

📚 FAISS Vector Database

🤗 HuggingFace Transformers

🦜 LangChain

This chatbot retrieves relevant medical context from documents and generates accurate answers using a fine-tuned Large Language Model.

# 🚀 Project Overview

This project builds a domain-specific medical chatbot capable of answering medical questions based strictly on provided documents.

Instead of relying only on a base LLM, the system:

Extracts medical PDFs

Splits them into chunks

Converts chunks into embeddings

Stores embeddings in FAISS

Fine-tunes Falcon 3B using LoRA

Uses RAG to retrieve relevant context

Generates medically grounded responses

# 🏗️ System Architecture

User Question

⬇

FAISS Vector Search

⬇

Top-K Relevant Chunks Retrieved

⬇

Prompt Construction

⬇

Fine-Tuned Falcon 3B + LoRA

⬇

Final Medical Answer + Sources

# 🧠 Technologies Used

Base Model	        -       Falcon 3B Instruct

Fine-Tuning	        -       LoRA (PEFT)     

Embeddings	        -       sentence-transformers/all-MiniLM-L6-v2

Vector DB	          -       FAISS

Framework	          -       LangChain

Training	          -       HuggingFace Transformers

Hardware	          -       Google Colab GPU (Tesla T4)

# 🏋️ Model Fine-Tuning

The Falcon 3B model was fine-tuned using:

LoRA (Low Rank Adaptation)

4-bit Quantization

Custom medical instruction dataset

Instruction → Input → Output format

This allowed:

Efficient training on limited GPU memory

Reduced training cost

Domain specialization without full model retraining

# 🔎 Retrieval-Augmented Generation (RAG)

The chatbot uses FAISS to retrieve the most relevant medical text chunks before generating answers.

Benefits:

Reduces hallucination

Provides source-backed responses

Improves factual reliability

# 🖥️ How to Run Locally

1️⃣ Clone the Repository

git clone https://github.com/your-username/your-repo-name.git
cd Chatbot

2️⃣ Create Virtual Environment

python -m venv venv

venv\Scripts\activate   # Windows

3️⃣ Install Requirements

pip install -r requirements.txt

4️⃣ Run the Chatbot

python inference.py

# 💬 Example Usage
You: What are the symptoms of diabetes?

Assistant: [Medical response generated from retrieved context]

Sources: ['data/chunk_0045.txt', 'data/chunk_0210.txt']

# 📊 Key Features

✅ Fine-tuned LLM for medical domain

✅ RAG-based context retrieval

✅ LoRA for efficient training

✅ GPU-optimized training pipeline

✅ Modular project structure

✅ Production-ready inference script

# 🧩 Challenges Solved

Managed GPU memory constraints using 4-bit quantization

Integrated LoRA adapters correctly

Handled FAISS index persistence

Fixed offloading and CUDA memory issues

Structured end-to-end ML pipeline

# 📈 What I Learned

Practical LLM fine-tuning

Parameter Efficient Fine-Tuning (PEFT)

Vector database indexing

Prompt engineering for domain control

GPU memory management

End-to-end AI system deployment

# 🔮 Future Improvements

Add Streamlit web interface

Add evaluation metrics (BLEU / ROUGE / Faithfulness score)

Deploy on HuggingFace Spaces

Add citation highlighting in answers

Add user authentication
