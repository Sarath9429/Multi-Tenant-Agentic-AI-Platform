# Multi-Tenant Agentic AI Platform — Phase 1: Agency Onboarding

## Overview

Phase 1 handles the complete **onboarding pipeline** for companies (tenants) joining the platform:

1. Tenant registers → gets JWT token
2. Tenant creates an AI Agent (system prompt + tools + optional LoRA adapter tag)
3. Tenant uploads documents (PDF / CSV / TXT)
4. System automatically: parses → chunks → embeds → indexes in Pinecone
5. Tenant can test semantic retrieval via the RAG query endpoint

Phase 2 (live voice/text inference) connects to this knowledge base.

---

## Project Structure

```
phase1/
├── app/
│   ├── main.py                  ← FastAPI app factory + router registration
│   ├── core/
│   │   ├── config.py            ← Settings (reads .env)
│   │   ├── database.py          ← SQLAlchemy engine + session factory
│   │   └── auth.py              ← JWT creation + tenant dependency
│   ├── models/
│   │   ├── models.py            ← SQLAlchemy ORM tables
│   │   └── schemas.py           ← Pydantic v2 request/response schemas
│   ├── ingestion/
│   │   ├── parsers.py           ← PDF / CSV / TXT text extraction
│   │   ├── chunker.py           ← Sliding window text chunker
│   │   ├── embedder.py          ← sentence-transformers embedding
│   │   └── indexer.py           ← Full pipeline orchestrator
│   ├── rag/
│   │   └── vector_store.py      ← Pinecone client (namespace-isolated)
│   └── api/
│       ├── tenants.py           ← POST/GET /tenants
│       ├── agents.py            ← CRUD /agents
│       ├── documents.py         ← Upload + background indexing
│       └── rag.py               ← Semantic query + stats
├── tests/
│   ├── test_ingestion.py        ← Unit tests (chunker, parser, embedder)
│   └── test_api.py              ← Integration tests (TestClient + SQLite)
├── scripts/
│   └── init_rls.sql             ← PostgreSQL Row Level Security policies
├── data/uploads/                ← Uploaded files (gitignored)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Quick Start

### 1. Prerequisites

- Python 3.11+
- PostgreSQL 15+ (or use Docker)
- Pinecone account (free tier works)

### 2. Setup

```bash
# Clone and enter directory
cd phase1

# Create virtual environment
python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env — add PINECONE_API_KEY and DATABASE_URL
```

### 3. Run with Docker (recommended)

```bash
# Add your Pinecone credentials to .env, then:
docker-compose up --build
```

API available at: http://localhost:8080
Swagger docs at:  http://localhost:8080/docs

### 4. Run locally

```bash
# Start PostgreSQL (or use Docker just for DB)
docker-compose up db -d

# Run the API
uvicorn app.main:app --reload --port 8080
```

---

## API Walkthrough

### Step 1 — Create a Tenant (get your JWT)

```bash
curl -X POST http://localhost:8080/api/v1/tenants/ \
  -H "Content-Type: application/json" \
  -d '{"name": "Heathrow Airport", "slug": "heathrow-airport"}'
```

Response:
```json
{
  "tenant": { "id": "abc-123", "name": "Heathrow Airport", ... },
  "access_token": "eyJhbGc...",
  "token_type": "bearer"
}
```

Save the `access_token`. Use it in all subsequent requests.

---

### Step 2 — Create an Agent

```bash
TOKEN="eyJhbGc..."

curl -X POST http://localhost:8080/api/v1/agents/ \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Terminal 5 Concierge",
    "system_prompt": "You are a helpful concierge for Heathrow Terminal 5. Answer passenger queries politely. Only answer questions about airport services, flights, and facilities.",
    "tools_config": []
  }'
```

Save the agent `id` from the response.

---

### Step 3 — Upload a Document

```bash
AGENT_ID="your-agent-id"

curl -X POST http://localhost:8080/api/v1/agents/$AGENT_ID/documents/upload \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@terminal5_guide.pdf"
```

Response: HTTP 202 with `status: "pending"`

---

### Step 4 — Poll Indexing Status

```bash
DOC_ID="your-doc-id"

curl http://localhost:8080/api/v1/agents/$AGENT_ID/documents/$DOC_ID \
  -H "Authorization: Bearer $TOKEN"
```

Watch `status` change: `pending` → `indexing` → `indexed`

---

### Step 5 — Test Semantic Retrieval

```bash
curl -X POST http://localhost:8080/api/v1/agents/$AGENT_ID/rag/query \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query": "What lounges are available in Terminal 5?", "top_k": 5}'
```

---

## Running Tests

```bash
# Unit tests (no external dependencies)
pytest tests/test_ingestion.py -v

# API integration tests (uses SQLite, mocks Pinecone)
pytest tests/test_api.py -v

# All tests with coverage
pytest --cov=app tests/ -v
```

---

## Architecture Decisions

| Decision | Choice | Reason |
|---|---|---|
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 | Local, no API cost, 384-dim, fast |
| Vector isolation | Pinecone namespaces per tenant | Structural isolation, not just filter |
| Auth | JWT HS256 with tenant_id claim | Stateless, scales horizontally |
| Background tasks | FastAPI BackgroundTasks | Simple, no Celery dependency for prototype |
| ORM | SQLAlchemy 2.0 | Mature, type-safe, RLS compatible |

---

## Next: Phase 2

Phase 2 adds the **real-time inference pipeline**:
- WebSocket endpoint for voice/text sessions
- Deepgram STT streaming
- Agent Manager (loads config from this Phase 1 data)
- vLLM / LoRAX for LLaMA inference with LoRA adapter hot-swap
- ElevenLabs TTS streaming
- Tool execution layer (booking APIs, flight APIs)
