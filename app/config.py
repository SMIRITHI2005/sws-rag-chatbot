from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
QDRANT_PATH = Path(os.getenv("QDRANT_PATH", BASE_DIR / "data" / "qdrant")).resolve()
DOCS_PATH = Path(os.getenv("DOCS_PATH", BASE_DIR / "data" / "docs")).resolve()
CHAT_HISTORY_PATH = Path(os.getenv("CHAT_HISTORY_PATH", BASE_DIR / "data" / "chat_history.db")).resolve()
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "sws_company_docs")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/embedding-001")
GEMINI_EMBEDDING_DIM = int(os.getenv("GEMINI_EMBEDDING_DIM", "768"))
TOP_K = int(os.getenv("TOP_K", "4"))

# Keep chunking strategy explicit and aligned with the assessment requirement.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


for path in (QDRANT_PATH, DOCS_PATH):
    path.mkdir(parents=True, exist_ok=True)

CHAT_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
