"""Local embedding model configuration using HuggingFace."""

from langchain_huggingface import HuggingFaceEmbeddings

from core.config import EMBEDDING_MODEL


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Return a CPU-based HuggingFace sentence-transformer embedding model."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
