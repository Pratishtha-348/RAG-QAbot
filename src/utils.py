# src/utils.py
import re
import nltk

# If using nltk for sentence tokenization, download punkt once
# nltk.download('punkt')

def clean_text(text):
    text = text.replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text

def chunk_text(text, chunk_size=800, overlap=100):
    """
    Simple chunker: split by sentences until chunk_size chars approximately reached.
    """
    sentences = text.split(". ")  # naive; for production use nltk.sent_tokenize
    chunks = []
    current = ""
    for s in sentences:
        if len(current) + len(s) + 1 <= chunk_size:
            current += (s + ". ")
        else:
            chunks.append(current.strip())
            current = s + ". "
    if current.strip():
        chunks.append(current.strip())

    # add overlap
    out = []
    for i, c in enumerate(chunks):
        if i == 0:
            out.append(c)
        else:
            prev = chunks[i-1]
            # create overlap by taking the last overlap chars from prev
            ov = prev[-overlap:] if len(prev) > overlap else prev
            out.append(ov + " " + c)
    return out
