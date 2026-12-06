"""PDF loading and text chunking utilities."""

import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.config import CHUNK_OVERLAP, CHUNK_SIZE


def load_pdf(file_path: str) -> List[Document]:
    """Load pages from a single PDF file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")

    loader = PyPDFLoader(file_path)
    pages = loader.load()
    print(f"[Loader] '{os.path.basename(file_path)}' -> {len(pages)} pages loaded")
    return pages


def load_multiple_pdfs(file_paths: List[str]) -> List[Document]:
    """Load and combine pages across multiple PDF files."""
    all_pages: List[Document] = []
    for path in file_paths:
        all_pages.extend(load_pdf(path))
    print(f"[Loader] Total pages across all docs: {len(all_pages)}")
    return all_pages


def chunk_documents(documents: List[Document]) -> List[Document]:
    """Split documents into overlapping text chunks for embedding."""
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    avg_len = sum(len(c.page_content) for c in chunks) // len(chunks) if chunks else 0
    print(f"[Chunker] {len(documents)} pages -> {len(chunks)} chunks (avg {avg_len} chars)")
    return chunks


def process_uploaded_pdfs(file_paths: List[str]) -> List[Document]:
    """Load multiple PDFs and split them into indexable chunks."""
    raw_documents = load_multiple_pdfs(file_paths)
    return chunk_documents(raw_documents)
