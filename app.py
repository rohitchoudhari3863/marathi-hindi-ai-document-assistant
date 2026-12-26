import io
import os
import re
from dataclasses import dataclass

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

try:
    import fitz  # PyMuPDF, for rendering scanned pages for OCR
except Exception:
    fitz = None

load_dotenv(override=True)

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.5-flash"]
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 3


@dataclass
class Chunk:
    document: str
    page: int
    text: str
    embedding: np.ndarray


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to .env locally or Streamlit Secrets when deployed.")
    return genai.Client(api_key=api_key)


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = clean_text(text)
    if len(text) <= size:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = max(text.rfind(". ", start, end), text.rfind("। ", start, end), text.rfind(" ", start, end))
            if boundary > start + size // 2:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def ocr_page(client: genai.Client, pdf_bytes: bytes, page_index: int) -> str:
    """OCR one scanned page by rendering it and asking Gemini vision to transcribe."""
    if fitz is None:
        return ""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc.load_page(page_index)
    pixmap = page.get_pixmap(dpi=200)
    image_bytes = pixmap.tobytes("png")
    prompt = (
        "Transcribe all readable text from this document page exactly, "
        "preserving English, Hindi and Marathi (Devanagari) text, headings, "
        "lists and tables as plain text. Do not summarize or add anything."
    )
    last_error = None
    for model in GENERATION_MODELS:
        try:
            response = client.models.generate_content(
                model=model,
                contents=[types.Part.from_bytes(data=image_bytes, mime_type="image/png"), prompt],
            )
            return clean_text(response.text or "")
        except Exception as exc:
            last_error = exc
    raise last_error


def extract_chunks(client: genai.Client, uploaded_files) -> list[tuple[str, int, str]]:
    extracted: list[tuple[str, int, str]] = []
    for uploaded in uploaded_files:
        pdf_bytes = uploaded.getvalue()
        reader = PdfReader(io.BytesIO(pdf_bytes))
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = clean_text(page.extract_text() or "")
            if len(page_text) < 40:
                # Scanned / image-only page: fall back to Gemini OCR.
                try:
                    ocr_text = ocr_page(client, pdf_bytes, page_number - 1)
                    if len(ocr_text) > len(page_text):
                        page_text = ocr_text
                except Exception:
                    pass
            for chunk in split_text(page_text):
                extracted.append((uploaded.name, page_number, chunk))
    return extracted


def embed_texts(client: genai.Client, texts: list[str], task_type: str) -> list[np.ndarray]:
    embeddings: list[np.ndarray] = []
    batch_size = 20
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config={"task_type": task_type},
        )
        for item in response.embeddings:
            vector = np.array(item.values, dtype=np.float32)
            norm = np.linalg.norm(vector)
            embeddings.append(vector / norm if norm else vector)
    return embeddings


def build_index(client: genai.Client, raw_chunks: list[tuple[str, int, str]]) -> list[Chunk]:
    vectors = embed_texts(client, [text for _, _, text in raw_chunks], "RETRIEVAL_DOCUMENT")
    return [
        Chunk(document=name, page=page, text=text, embedding=vector)
        for (name, page, text), vector in zip(raw_chunks, vectors)
    ]


def retrieve(client: genai.Client, chunks: list[Chunk], question: str, top_k: int = TOP_K) -> list[tuple[Chunk, float]]:
    query_vector = embed_texts(client, [question], "RETRIEVAL_QUERY")[0]
    scored = [(chunk, float(np.dot(query_vector, chunk.embedding))) for chunk in chunks]
    return sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]


def answer_question(client: genai.Client, question: str, language: str, sources: list[tuple[Chunk, float]]) -> str:
    context = "\n\n".join(
        f"[Source {index}: {chunk.document}, page {chunk.page}]\n{chunk.text}"
        for index, (chunk, _) in enumerate(sources, start=1)
    )
    language_instruction = {
        "Auto (match my question)": "Reply in the same language and script as the user's question. If the question mixes languages, use the dominant language.",
        "English": "Reply in clear, simple English.",
        "हिन्दी (Hindi)": "Reply in Hindi using Devanagari script.",
        "मराठी (Marathi)": "Reply in Marathi using Devanagari script.",
    }[language]

    prompt = f"""
You are a careful document assistant for Indian users.

Rules:
- Answer ONLY from the document excerpts below. Do not use outside knowledge.
- If the excerpts do not contain the answer, clearly say that the uploaded documents do not contain enough information.
- Cite every important claim with citations like [Source 1], [Source 2].
- Do not invent page numbers, dates, names, amounts, or rules.
- Keep the answer practical and easy to understand. Use bullets when helpful.
- {language_instruction}

Document excerpts:
{context}

User question:
{question}
""".strip()

    last_error = None
    for model in GENERATION_MODELS:
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            return (response.text or "").strip()
        except Exception as exc:
            last_error = exc
    raise last_error


st.set_page_config(page_title="Marathi/Hindi AI Document Assistant", page_icon="📚", layout="wide")
st.title("📚 Marathi / Hindi AI Document Assistant")
st.caption("Upload PDFs and ask questions in English, Hindi, or Marathi. Answers are grounded in your documents with source citations.")

with st.sidebar:
    st.header("How it works")
    st.write("1. Upload one or more PDFs")
    st.write("2. Click **Build document index**")
    st.write("3. Ask a question in your language")
    st.write("4. Check the cited source pages")
    st.divider()
    st.write("**Tech:** Python, Streamlit, PyPDF, PyMuPDF + Gemini OCR, Gemini embeddings, vector search, Gemini LLM")
    st.warning("Do not upload passwords, Aadhaar, bank documents, or other highly sensitive files to a public demo.")

uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    help="Examples: college notices, syllabus, company policy, manuals, circulars, reports.",
)

if uploaded_files and st.button("Build document index", type="primary"):
    try:
        with st.spinner("Reading PDFs (OCR for scanned pages) and creating embeddings..."):
            client = get_client()
            raw_chunks = extract_chunks(client, uploaded_files)
            if not raw_chunks:
                st.error("No readable text was found, even after OCR. Try a clearer PDF scan.")
            else:
                st.session_state["chunks"] = build_index(client, raw_chunks)
                st.session_state["documents"] = [file.name for file in uploaded_files]
                st.success(f"Indexed {len(raw_chunks)} text chunks from {len(uploaded_files)} PDF(s).")
    except Exception as exc:
        st.error(f"Could not build the index: {exc}")

chunks = st.session_state.get("chunks", [])
if chunks:
    st.info("Indexed documents: " + ", ".join(st.session_state.get("documents", [])))

    language = st.selectbox(
        "Answer language",
        ["Auto (match my question)", "English", "हिन्दी (Hindi)", "मराठी (Marathi)"],
    )
    question = st.text_area(
        "Ask a question",
        placeholder="Example: या दस्तऐवजानुसार अर्ज करण्याची शेवटची तारीख काय आहे?\nExample: इस दस्तावेज़ के अनुसार आवेदन की अंतिम तिथि क्या है?",
        height=110,
    )

    if st.button("Ask document", type="primary", disabled=not question.strip()):
        try:
            with st.spinner("Searching document sections and preparing a cited answer..."):
                client = get_client()
                sources = retrieve(client, chunks, question.strip())
                answer = answer_question(client, question.strip(), language, sources)

            st.subheader("Answer")
            st.write(answer)

            st.subheader("Sources used")
            for index, (chunk, score) in enumerate(sources, start=1):
                with st.expander(f"Source {index}: {chunk.document} — page {chunk.page} · similarity {score:.3f}"):
                    st.write(chunk.text)
        except Exception as exc:
            st.error(f"Could not answer: {exc}")
else:
    st.write("Upload a PDF and build the index to start asking questions.")
