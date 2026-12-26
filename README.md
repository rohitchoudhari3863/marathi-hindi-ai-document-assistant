# Marathi / Hindi AI Document Assistant

A retrieval-augmented generation (RAG) web application that lets users upload PDF documents and ask questions in **English, Hindi, or Marathi**. Answers are generated only from retrieved document excerpts and include source citations with document name and page number.

**Live demo:** https://marathi-hindi-ai-document-assistant-r.streamlit.app

## Why this project?

Most student PDF-chatbot projects are English-only and do not show evidence for their answers. This project focuses on Indian-language accessibility and trustworthy, source-grounded answers for documents such as college notices, circulars, policies, manuals, syllabus documents, and reports.

## Features

- Upload and index multiple PDF documents
- Extract text page by page with PyPDF
- OCR fallback for scanned/image-only pages using PyMuPDF rendering + Gemini vision transcription (English/Hindi/Marathi)
- Split documents into overlapping chunks
- Create Gemini embeddings for semantic search
- Retrieve the most relevant document sections using cosine similarity
- Ask questions in English, Hindi, or Marathi
- Choose auto language matching or a fixed answer language
- Generate answers grounded only in retrieved excerpts
- Show citations, source page numbers, similarity scores, and source text
- Refuse to invent an answer when the documents do not contain enough information

## Tech Stack

- Python
- Streamlit
- PyPDF
- Google Gemini embeddings (`gemini-embedding-001`)
- Google Gemini LLM
- NumPy vector search
- python-dotenv

## Architecture

```text
PDF upload
  -> page-wise text extraction
  -> overlapping text chunks
  -> Gemini document embeddings
  -> in-memory vector index
  -> question embedding
  -> cosine-similarity retrieval (top 5 chunks)
  -> grounded Gemini answer with citations
```

## Run Locally

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Run:

```bash
python -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this project to GitHub without the real `.env` file.
2. Create a Streamlit app from the repository.
3. Set the main file path to `app.py`.
4. Add this secret in Streamlit settings:

```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
```

## Limitations

- Scanned PDFs are OCR-processed page by page, so large scanned files take longer to index.
- The vector index is stored in session memory, so documents must be re-indexed after restarting the app.
- This public demo should not be used for passwords, Aadhaar, bank documents, or other highly sensitive files.

## Future Improvements

- Persistent vector database such as ChromaDB, FAISS, or pgvector
- FastAPI backend with separate frontend
- User accounts and saved document collections
- Voice questions in Hindi/Marathi
- Answer feedback and retrieval evaluation dashboard
- Docker deployment

## Author

Rohit Choudhari — Final-year B.Tech Artificial Intelligence student, GH Raisoni College of Engineering and Management, Nagpur.
