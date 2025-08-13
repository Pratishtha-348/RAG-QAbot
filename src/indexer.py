import os
from pathlib import Path
import pandas as pd
import numpy as np
import faiss
from dotenv import load_dotenv
import google.generativeai as genai
import re

# ------------------------
# Load API Key
# ------------------------
load_dotenv()
API_KEY = os.environ.get("GOOGLE_API_KEY")
if not API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY not found in .env file")
genai.configure(api_key=API_KEY)

# ------------------------
# Paths & Config
# ------------------------
DATA_FILE = Path("data/docs/dataset_python_qa.csv")
INDEX_DIR = Path("data/faiss_index/index.faiss")
INDEX_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  
EMBED_DIM = 768  # textembedding-gecko outputs 768 dimensions


# ------------------------
# Helpers
# ------------------------
def clean_text(text):
    """Remove extra spaces and special characters."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def embed_texts(texts):
    """Generate embeddings for a list of texts."""
    embeddings = []
    for text in texts:
        try:
            result = genai.embed_content(model=EMBEDDING_MODEL, content=text)
            embeddings.append(result["embedding"])
        except Exception as e:
            print(f"⚠️ Error embedding text: {e}")
            embeddings.append([0.0] * EMBED_DIM)  # Fallback zero vector
    return np.array(embeddings, dtype="float32")


# ------------------------
# Main indexing function
# ------------------------
def build_index():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"❌ CSV file not found: {DATA_FILE}")

    # Read CSV
    df = pd.read_csv(DATA_FILE)

    if "question" not in df.columns or "answer" not in df.columns:
        raise ValueError("❌ CSV must have 'question' and 'answer' columns")

    # Combine Q & A into one text field
    texts = [
        clean_text(q) + " " + clean_text(a)
        for q, a in zip(df["question"], df["answer"])
    ]

    print(f"📄 Loaded {len(texts)} Q&A pairs from CSV")

    # Generate embeddings
    vectors = embed_texts(texts)
    print(f"✅ Generated embeddings with shape: {vectors.shape}")

    # Create FAISS index
    index = faiss.IndexFlatL2(EMBED_DIM)
    index.add(vectors)

    # Save index
    faiss.write_index(index, str(INDEX_DIR / "index.faiss"))
    print(f"💾 FAISS index saved to {INDEX_DIR / 'index.faiss'}")


if __name__ == "__main__":
    build_index()
