# SWS AI Document QA Chatbot (RAG)

A complete Retrieval-Augmented Generation (RAG) chatbot for the SWS AI assessment.

## What this project does

- Loads and parses company policy PDFs from `data/docs/`.
- Splits content using `RecursiveCharacterTextSplitter` with `chunk_size=500`, `chunk_overlap=50`.
- Generates embeddings with OpenAI `text-embedding-3-small`.
- Stores vectors + metadata in **Qdrant** (local persistent vector DB).
- Exposes a FastAPI backend with `POST /api/chat`.
- Retrieves top-k relevant chunks (default `k=4`) and sends context to OpenAI for grounded answers.
- Returns source document names in API responses.
- Serves a web chat UI at `/` using a white/blue style and Livvic font.

## Architecture decisions

- **Vector DB: Qdrant (local mode)**
  - Chosen for fast local setup on Python 3.14 with persistent storage and strong vector search APIs.
- **Embedding model: OpenAI text-embedding-3-small**
  - Strong semantic quality with minimal local setup and consistent production behavior.
- **Chunking strategy**
  - `chunk_size=500`, `chunk_overlap=50` to preserve context around policy clauses while keeping retrieval granularity.
- **Retrieval k**
  - Default `TOP_K=4` (configurable). Good balance between relevance and prompt size.
- **Prompt design**
  - LLM is instructed to answer only from retrieved context.
  - Fallback response when answer is missing:
    - `I don't have that information in the company documents.`

## Project structure

- `app/main.py` - FastAPI app and endpoints
- `app/ingest.py` - PDF parsing and chunking
- `app/rag.py` - Qdrant indexing, retrieval, and LLM answer generation
- `app/config.py` - Environment/config values
- `frontend/index.html` - Chat UI
- `scripts/ingest_and_test.py` - Ingestion + retrieval smoke test
- `data/docs/` - Place your 10 assessment PDFs here

## Setup

### 1. Create and activate virtual environment

```powershell
cd c:\Users\admin\OneDrive\Desktop\SWS
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables

```powershell
copy .env.example .env
```

Edit `.env` and set:

- `OPENAI_API_KEY` (required for embeddings and grounded answer generation)
- Optional: `OPENAI_MODEL`, `TOP_K`, paths

### 4. Add PDFs

Place all 10 provided SWS policy PDFs in:

- `data/docs/`

### 5. Run ingestion + retrieval test

```powershell
python -m scripts.ingest_and_test
```

This prints indexed document/chunk counts and top chunks for:

- `What is the leave policy?`

### 6. Start API + chat UI

```powershell
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open:

- `http://localhost:8000/`

## API contract

### `POST /api/chat`

Request:

```json
{ "question": "What is the annual leave policy at SWS AI?" }
```

Response:

```json
{
  "answer": "...",
  "sources": ["Leave Policy.pdf", "HR Policy.pdf"],
  "retrieved_chunks": 4
}
```

### `POST /api/ingest`

Indexes all PDFs from `data/docs/`.

### `POST /api/ingest/upload`

Accepts multipart PDF uploads, stores them in `data/docs/`, and re-indexes.

## Sample queries to demo

- What is the annual leave policy at SWS AI?
- How many days of sick leave do employees get?
- What is the notice period for resignation?
- What tools does SWS AI use for communication?
- What is the password policy for company systems?
- How are performance reviews conducted?
- What are the WFH guidelines?
- Does SWS AI offer health insurance?

## Notes

- If no relevant context exists, the assistant is prompted to reply:
  - `I don't have that information in the company documents.`
- If `OPENAI_API_KEY` is not set, ingestion and chat will return a configuration error.
