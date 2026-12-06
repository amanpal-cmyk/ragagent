"""Centralized configuration for DocuMind RAG Agent."""

import os
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(dotenv_path=os.path.join(BASE_DIR, ".env"))

# Application identity
APP_NAME = "DocuMind RAG Agent"
APP_SHORT_NAME = "DocuMind"

# API keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Model configuration
LLM_PROVIDER = "groq"
LLM_MODEL = "llama-3.1-8b-instant"
LLM_TEMPERATURE = 0.3
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Text chunking parameters
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Retrieval & memory settings
TOP_K_RESULTS = 4
MAX_HISTORY_TURNS = 5

# Storage paths
FAISS_INDEX_PATH = "data/faiss_index"
