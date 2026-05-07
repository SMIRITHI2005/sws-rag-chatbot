from __future__ import annotations

import atexit
import hashlib
import re
import struct
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import (
    COLLECTION_NAME,
    DOCS_PATH,
    OLLAMA_MODEL,
    QDRANT_PATH,
    TOP_K,
)
from app.ingest import TextChunk, extract_chunks_from_pdf


EMBEDDING_DIM = 384

STOP_WORDS = {
    "a",
    "about",
    "after",
    "all",
    "an",
    "and",
    "are",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "please",
    "policy",
    "show",
    "tell",
    "the",
    "their",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "would",
    "you",
}

QUESTION_SYNONYMS = {
    "annual": {"annual", "yearly", "vacation"},
    "benefits": {"benefits", "compensation", "salary", "bonus"},
    "leave": {"leave", "timeoff", "vacation", "holiday"},
    "resignation": {"resignation", "notice", "exit", "buyout"},
    "resign": {"resignation", "notice", "exit", "buyout"},
    "sick": {"sick", "medical", "illness", "absence"},
    "password": {"password", "passcode", "credentials", "security"},
    "security": {"security", "password", "access", "data"},
    "wfh": {"wfh", "remote", "work", "home"},
    "work": {"work", "remote", "office", "wfh"},
}


def _text_to_vector(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Deterministic hash-based embedding for demo/testing."""
    # Hash the text to get consistent seed
    hash_bytes = hashlib.sha256(text.encode()).digest()
    seed = struct.unpack(">I", hash_bytes[:4])[0]

    # Use seed to generate deterministic "random" vector
    import random

    random.seed(seed)
    return [random.gauss(0, 1.0 / dim) for _ in range(dim)]


class RAGService:
    def __init__(self) -> None:
        self.qdrant = QdrantClient(path=str(QDRANT_PATH))
        self._ensure_collection()
        atexit.register(self._safe_close)

    def _safe_close(self) -> None:
        try:
            self.qdrant.close()
        except Exception:
            pass

    def _ensure_collection(self) -> None:
        collections = self.qdrant.get_collections().collections
        existing = {item.name for item in collections}
        if COLLECTION_NAME in existing:
            return

        self.qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Use hash-based embeddings for lightweight demo."""
        return [_text_to_vector(text) for text in texts]

    def _tokenize(self, text: str) -> list[str]:
        tokens = re.findall(r"[a-z0-9']+", text.lower())
        return [token for token in tokens if token not in STOP_WORDS and len(token) > 2]

    def _expand_terms(self, question: str) -> list[str]:
        base_terms = self._tokenize(question)
        expanded: list[str] = []
        seen: set[str] = set()

        for term in base_terms:
            candidates = {term}
            candidates.update(QUESTION_SYNONYMS.get(term, set()))

            for candidate in candidates:
                if candidate not in seen:
                    seen.add(candidate)
                    expanded.append(candidate)

        return expanded

    def _is_history_question(self, question: str) -> bool:
        return any(
            phrase in question
            for phrase in (
                "previous question",
                "last question",
                "what did i ask",
                "chat history",
                "previous chat",
            )
        )

    def _split_sentences(self, text: str) -> list[str]:
        cleaned = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
        if not cleaned:
            return []
        parts = re.split(r"(?<=[.!?])\s+", cleaned)
        return [part.strip() for part in parts if part.strip()]

    def _sentence_score(self, sentence: str, terms: list[str], question: str) -> int:
        lowered = sentence.lower()
        score = 0

        for term in terms:
            if term in lowered:
                score += 3

        if "annual leave" in question and any(phrase in lowered for phrase in ("annual leave", "earned leave", "paid leave")):
            score += 6
        if "sick leave" in question and "sick leave" in lowered:
            score += 6
        if any(token in question for token in ("notice period", "resign", "resignation")) and any(
            phrase in lowered for phrase in ("notice period", "resignation", "buyout")
        ):
            score += 6
        if any(token in question for token in ("password", "security")) and any(
            phrase in lowered for phrase in ("password", "security", "access")
        ):
            score += 6

        if lowered.startswith("sws ai confidential") or "internal use only" in lowered:
            score -= 4

        return score

    def _load_all_contexts(self) -> list[dict]:
        try:
            scroll_results = self.qdrant.scroll(
                collection_name=COLLECTION_NAME,
                limit=2000,
                with_payload=True,
                with_vectors=False,
            )
        except Exception:
            return []

        points = scroll_results[0] if scroll_results else []
        contexts: list[dict] = []
        for point in points:
            payload = point.payload or {}
            text = str(payload.get("text", "")).strip()
            if not text:
                continue

            contexts.append(
                {
                    "text": text,
                    "source": str(payload.get("source", "Unknown")),
                    "page_number": int(payload.get("page_number", 0)),
                }
            )

        return contexts

    def ingest_directory(self, docs_path: Path | None = None) -> tuple[int, int]:
        target_dir = docs_path or DOCS_PATH
        pdf_files = sorted(target_dir.glob("*.pdf"))

        indexed_documents = 0
        indexed_chunks = 0

        for pdf_path in pdf_files:
            chunks = extract_chunks_from_pdf(pdf_path)
            if not chunks:
                continue

            self._upsert_chunks(chunks)
            indexed_documents += 1
            indexed_chunks += len(chunks)

        return indexed_documents, indexed_chunks

    def _upsert_chunks(self, chunks: list[TextChunk]) -> None:
        documents = [c.text for c in chunks]
        embeddings = self._embed_texts(documents)

        points: list[PointStruct] = []
        for chunk, vector in zip(chunks, embeddings):
            points.append(
                PointStruct(
                    id=chunk.id,
                    vector=vector,
                    payload={
                        "text": chunk.text,
                        "document_name": chunk.document_name,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                        "source": f"{chunk.document_name}.pdf",
                    },
                )
            )

        self.qdrant.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)

    def retrieve(self, question: str, k: int | None = None) -> dict:
        top_k = k or TOP_K
        question_terms = self._expand_terms(question)

        contexts = []
        for candidate in self._load_all_contexts():
            text = candidate["text"]
            lowered = text.lower()
            source = candidate["source"].lower()

            relevance_score = 0
            for term in question_terms:
                if term in lowered:
                    relevance_score += 3
                if term in source:
                    relevance_score += 1

            if question_terms and relevance_score == 0:
                continue

            contexts.append(
                {
                    "text": text,
                    "source": candidate["source"],
                    "page_number": candidate["page_number"],
                    "relevance_score": relevance_score,
                }
            )

        if not contexts:
            try:
                query_vector = _text_to_vector(question)
                results = self.qdrant.query_points(
                    collection_name=COLLECTION_NAME,
                    query=query_vector,
                    limit=top_k,
                    with_payload=True,
                ).points
                for hit in results:
                    meta = hit.payload or {}
                    text = str(meta.get("text", "")).strip()
                    if not text:
                        continue
                    contexts.append(
                        {
                            "text": text,
                            "source": str(meta.get("source", "Unknown")),
                            "page_number": int(meta.get("page_number", 0)),
                            "relevance_score": 1,
                        }
                    )
            except Exception:
                contexts = []

        contexts.sort(key=lambda item: (item["relevance_score"], len(item["text"])), reverse=True)
        contexts = contexts[:top_k]

        for ctx in contexts:
            ctx.pop("relevance_score", None)

        return {"contexts": contexts}
    
    def _extract_keywords(self, text: str) -> list[str]:
        """Extract important keywords from query."""
        return self._tokenize(text)

    def answer(self, question: str, history: list[dict] | None = None) -> dict:
        history = history or []
        question_lower = question.lower().strip()

        if self._is_history_question(question_lower):
            previous_user_questions = [
                str(message.get("content", "")).strip()
                for message in history
                if str(message.get("role", "")).lower() == "user" and str(message.get("content", "")).strip()
            ]
            previous_question = previous_user_questions[-1] if previous_user_questions else ""
            if previous_question:
                return {
                    "answer": f"Your previous question was: {previous_question}",
                    "sources": [],
                    "retrieved_chunks": 0,
                }

        retrieval = self.retrieve(question=question)
        contexts = retrieval["contexts"]
        unique_sources = sorted({c["source"] for c in contexts})

        if not contexts:
            return {
                "answer": "I don't have that information in the company documents.",
                "sources": [],
                "retrieved_chunks": 0,
            }

        answer = self._generate_answer_from_context(question, contexts, history=history)

        return {
            "answer": answer,
            "sources": unique_sources,
            "retrieved_chunks": len(contexts),
        }

    def _generate_answer_from_context(self, question: str, contexts: list, history: list[dict] | None = None) -> str:
        """Generate a comprehensive answer by extracting relevant information from contexts."""
        if not contexts:
            return "I don't have that information in the company documents."

        question_terms = self._expand_terms(question)
        ranked_sentences: list[tuple[int, str]] = []

        for context in contexts:
            for sentence in self._split_sentences(context["text"]):
                if len(sentence) < 20:
                    continue
                score = self._sentence_score(sentence, question_terms, question.lower())
                if score > 0:
                    ranked_sentences.append((score, sentence))

        ranked_sentences.sort(key=lambda item: item[0], reverse=True)

        selected: list[str] = []
        seen: set[str] = set()
        for _, sentence in ranked_sentences:
            normalized = sentence.strip()
            if normalized in seen:
                continue
            seen.add(normalized)
            selected.append(normalized)
            if len(selected) >= 4:
                break

        if selected:
            answer = " ".join(selected)
            if not answer.endswith((".", "!", "?")):
                answer += "."
            return answer

        top_text = contexts[0]["text"]
        fallback_sentences = [sentence for sentence in self._split_sentences(top_text) if len(sentence) > 20]
        if fallback_sentences:
            answer = fallback_sentences[0]
            if not answer.endswith((".", "!", "?")):
                answer += "."
            return answer

        return "I don't have specific information about that in the documents."


rag_service = RAGService()
