import faiss
import os
import pickle
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import numpy as np
import google.generativeai as genai

INDEX_FILE = "vector.index"
TEXTS_FILE = "texts.pkl"
MODEL_NAME = "all-MiniLM-L6-v2"

EMBEDDING_MODEL = SentenceTransformer(MODEL_NAME)

# ---------------------------
# PDF Reading & Chunking
# ---------------------------
def read_pdf(file):
    text = ""
    pdf_document = fitz.open(stream=file.read(), filetype="pdf")
    for page_num in range(len(pdf_document)):
        page = pdf_document.load_page(page_num)
        text += page.get_text()
    return text

def split_into_chunks(text, chunk_size=500):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

# ---------------------------
# Build FAISS index from PDF
# ---------------------------
def build_faiss_from_pdf(file):
    text = read_pdf(file)
    chunks = split_into_chunks(text)

    embeddings = EMBEDDING_MODEL.encode(chunks, convert_to_numpy=True)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    with open(TEXTS_FILE, "wb") as f:
        pickle.dump(chunks, f)

    faiss.write_index(index, INDEX_FILE)

# ---------------------------
# Search & Generate Answer
# ---------------------------
def generate_answer(query, google_api_key, top_k=3):
    if not os.path.exists(INDEX_FILE) or not os.path.exists(TEXTS_FILE):
        return "No PDF indexed yet. Please upload a PDF."

    index = faiss.read_index(INDEX_FILE)
    with open(TEXTS_FILE, "rb") as f:
        chunks = pickle.load(f)

    query_embedding = EMBEDDING_MODEL.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_embedding, top_k)

    relevant_chunks = [chunks[i] for i in indices[0]]
    context = "\n\n".join(relevant_chunks)

    # Configure Gemini API
    genai.configure(api_key=google_api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")

    prompt = f"""
You are a helpful assistant. Use ONLY the following context from the PDF to answer the question.
If the answer is not found in the context, say "I could not find this information in the PDF."

Context:
{context}

Question:
{query}
"""

    response = model.generate_content(prompt)
    return response.text.strip()
