import streamlit as st
from src.search import build_faiss_from_pdf, generate_answer

st.set_page_config(page_title="PDF Q&A with Gemini", layout="wide")
st.title("📄 PDF Question Answering Bot (Google Gemini)")

# API Key input
GOOGLE_API_KEY = st.text_input("Enter your Google Gemini API Key:", type="password")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file and GOOGLE_API_KEY:
    with st.spinner("Processing PDF..."):
        build_faiss_from_pdf(uploaded_file)
    st.success("✅ PDF processed and indexed!")

    question = st.text_input("Ask a question from the PDF content:")
    if question:
        with st.spinner("Generating answer..."):
            answer = generate_answer(question, GOOGLE_API_KEY)
        st.markdown(f"**Answer:** {answer}")
