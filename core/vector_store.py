"""FAISS vector store management (build, save, load, update)."""

import os
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from core.config import FAISS_INDEX_PATH
from core.embeddings import get_embedding_model


def build_vector_store(chunks: List[Document]) -> FAISS:
    """Build a new FAISS index from document chunks."""
    if not chunks:
        raise ValueError("Cannot build vector store from an empty chunk list.")

    print(f"[VectorStore] Embedding {len(chunks)} chunks...")
    embedding_model = get_embedding_model()
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model,
    )
    print("[VectorStore] FAISS index built successfully.")
    return vector_store


def save_vector_store(vector_store: FAISS, index_path: str = FAISS_INDEX_PATH) -> None:
    """Persist the FAISS index to disk."""
    os.makedirs(index_path, exist_ok=True)
    vector_store.save_local(index_path)
    print(f"[VectorStore] Index saved to '{index_path}'")


def load_vector_store(index_path: str = FAISS_INDEX_PATH) -> Optional[FAISS]:
    """Load a persisted FAISS index from disk if it exists."""
    index_file = os.path.join(index_path, "index.faiss")
    if not os.path.exists(index_file):
        print("[VectorStore] No saved index found.")
        return None

    embedding_model = get_embedding_model()
    vector_store = FAISS.load_local(
        index_path,
        embeddings=embedding_model,
        allow_dangerous_deserialization=True,
    )
    print(f"[VectorStore] Index loaded from '{index_path}'")
    return vector_store


def add_documents_to_store(vector_store: FAISS, new_chunks: List[Document]) -> FAISS:
    """Append new document chunks to an existing FAISS index."""
    if not new_chunks:
        return vector_store

    print(f"[VectorStore] Adding {len(new_chunks)} new chunks...")
    vector_store.add_documents(new_chunks)
    print("[VectorStore] Chunks added successfully.")
    return vector_store
