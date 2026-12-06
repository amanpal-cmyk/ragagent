"""LLM provider wrapper for DocuMind RAG Agent."""

from langchain_groq import ChatGroq

from core.config import GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE


def get_llm(streaming: bool = False) -> ChatGroq:
    """Return a configured Groq LLM instance."""
    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to your .env file before querying."
        )

    return ChatGroq(
        model=LLM_MODEL,
        groq_api_key=GROQ_API_KEY,
        temperature=LLM_TEMPERATURE,
        streaming=streaming,
    )
