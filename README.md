# 🧠 DocuMind RAG Agent

### Multi-Document Question Answering System with Citations & Streaming

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![LangChain](https://img.shields.io/badge/LangChain-latest-green)
![Streamlit](https://img.shields.io/badge/Streamlit-latest-red)
![FAISS](https://img.shields.io/badge/FAISS-CPU-orange)
![Groq](https://img.shields.io/badge/LLM-Groq%20LLaMA%203.1-purple)

## Overview

**DocuMind RAG Agent** is a Retrieval-Augmented Generation (RAG) web application built with Python, LangChain, FAISS, HuggingFace sentence embeddings, Groq LLaMA 3.1, and Streamlit. Upload one or more PDF documents, index them into a local vector store, and ask natural-language questions that receive streamed, context-grounded answers with page-level source citations.

---

## Features

- **Multi-PDF Ingestion** — Upload and index multiple PDF files in one session.
- **Semantic Vector Search** — Uses local `all-MiniLM-L6-v2` embeddings and FAISS similarity search to retrieve the most relevant passages.
- **Conversation Memory** — Retains the last 5 conversation turns for natural follow-up questions.
- **Source Citations** — Deduplicates and displays the document name, page number, and snippet used for each answer.
- **Streaming Responses** — Streams responses token-by-token in the Streamlit chat interface.
- **Persistent Vector Index** — Saves the FAISS index locally under `data/faiss_index/`.

---

## Architecture

```text
INGESTION PIPELINE:
  PDF Files -> PyPDFLoader -> RecursiveCharacterTextSplitter
            -> HuggingFace Embeddings (all-MiniLM-L6-v2) -> FAISS Index (saved locally)

QUERY PIPELINE:
  User Question -> Query Embedding -> FAISS Top-K Retrieval
                -> Prompt Builder (System Rules + Context + Memory)
                -> Groq LLaMA 3.1 (Streaming) -> Grounded Answer + Page Citations
```

---

## Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| **LLM** | Groq (`llama-3.1-8b-instant`) | Fast streaming answer generation |
| **Embeddings** | HuggingFace (`all-MiniLM-L6-v2`) | Local CPU text vectorization |
| **Vector Store** | FAISS (`faiss-cpu`) | Similarity search & index persistence |
| **PDF Loader** | `PyPDFLoader` | Page-by-page PDF extraction |
| **Chunking** | `RecursiveCharacterTextSplitter` | Context-preserving text splitting |
| **UI** | Streamlit | Interactive chat & document sidebar |

---

## Project Structure

```text
ragagent/
├── app.py                      # Streamlit UI entry point
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── .gitignore
├── LICENSE
├── README.md
├── core/
│   ├── __init__.py
│   ├── config.py               # Centralized app & model configuration
│   ├── document_processor.py   # PDF loading & text chunking
│   ├── embeddings.py           # HuggingFace local embedding wrapper
│   ├── vector_store.py         # FAISS build, save, load, and append
│   ├── retriever.py            # Top-K similarity search
│   ├── llm.py                  # Groq LLM provider wrapper
│   ├── llm_chain.py            # Prompt construction & streaming chain
│   └── memory.py               # Sliding-window conversation memory
├── utils/
│   ├── __init__.py
│   └── helpers.py              # Citation formatting & deduplication
└── tests/
    ├── __init__.py
    └── test_core.py            # Unit tests for chunking, memory, prompts, and helpers
```

---

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/amanpal-cmyk/ragagent.git
cd ragagent
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
Copy `.env.example` to `.env` and add your free Groq API key (from https://console.groq.com/keys):
```env
GROQ_API_KEY=gsk_your_groq_key_here
```

### 5. Run the application
```bash
streamlit run app.py
```
Then open **http://localhost:8501** in your browser.

---

## Running Tests

Run the unit test suite from the project root:
```bash
python -m unittest discover -s tests -v
```

---

## Configuration

All model, chunking, and retrieval parameters can be tuned in `core/config.py`:

| Setting | Default | Description |
|---|---|---|
| `LLM_MODEL` | `llama-3.1-8b-instant` | Groq model used for generation |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer embedding model |
| `CHUNK_SIZE` | `500` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlapping characters between chunks |
| `TOP_K_RESULTS` | `4` | Number of chunks retrieved per query |
| `MAX_HISTORY_TURNS` | `5` | Conversation turns kept in memory |

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
