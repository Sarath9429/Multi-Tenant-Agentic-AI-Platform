"""
main.py — FastAPI application factory and entry point.

Registers:
  - All API routers
  - Startup / shutdown lifecycle events
  - CORS middleware
  - Global exception handlers
  - Health check endpoint

Run with:
    uvicorn app.main:app --reload --port 8080
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
import traceback
import os

from app.core.config import settings
from app.core.database import init_db, check_db_connection
from app.models.schemas import HealthResponse

# ─── Routers ─────────────────────────────────────────────────────────────────────
from app.api.tenants   import router as tenants_router
from app.api.agents    import router as agents_router
from app.api.documents import router as documents_router
from app.api.rag       import router as rag_router
from app.api.chat      import router as chat_router        # Phase 2
from app.api.voice     import router as voice_router       # Phase 2 — Voice


# ─── Lifespan (replaces deprecated on_event) ─────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    # ── Startup ──────────────────────────────────────────────────────────────
    logger.info(f"Starting {settings.app_name} [{settings.app_env}]")
    init_db()                        # Create tables if not exist
    logger.info("Application ready.")
    yield
    # ── Shutdown ─────────────────────────────────────────────────────────────
    logger.info("Application shutting down.")


# ─── App factory ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="Multi-Tenant Agentic AI Platform — Phase 1 + 2",
    description="""
## Agency Onboarding API

This API handles **Phase 1** of the Multi-Tenant Agentic AI Platform:
- Tenant registration and JWT authentication
- AI agent configuration (system prompt, tools, LoRA adapter)
- Document upload (PDF, CSV, TXT)
- Automated RAG indexing pipeline (parse → chunk → embed → Pinecone)
- Semantic search testing

**Phase 2** (live voice/text inference) connects to this knowledge base.

### Authentication
All endpoints (except `POST /tenants/` and `GET /health`) require a Bearer JWT.
Get your token by creating a tenant via `POST /tenants/`.
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ─── CORS ────────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # Restrict to your frontend domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Global exception handler ─────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Catch-all handler for unhandled exceptions.
    Returns a generic 500 without leaking stack traces to the client.
    Logs full traceback server-side.
    """
    logger.error(f"Unhandled exception on {request.url}: {traceback.format_exc()}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check server logs."},
    )


# ─── Health check ────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """
    Liveness probe endpoint.
    Returns DB connectivity status — used by Docker / Kubernetes health checks.
    """
    db_ok = check_db_connection()
    return HealthResponse(
        status="healthy" if db_ok else "degraded",
        database=db_ok,
    )


# ─── Register routers ────────────────────────────────────────────────────────

app.include_router(tenants_router,   prefix="/api/v1")
app.include_router(agents_router,    prefix="/api/v1")
app.include_router(documents_router, prefix="/api/v1")
app.include_router(rag_router,       prefix="/api/v1")
app.include_router(chat_router,      prefix="/api/v2")    # Phase 2
app.include_router(voice_router,     prefix="/api/v2")    # Phase 2 — Voice

# ─── Serve Frontend Static Files ─────────────────────────────────────────────

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


# ─── Frontend Page Routes ────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
def serve_landing():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

@app.get("/login", include_in_schema=False)
def serve_login():
    return FileResponse(os.path.join(FRONTEND_DIR, "login.html"))

@app.get("/dashboard", include_in_schema=False)
def serve_dashboard():
    return FileResponse(os.path.join(FRONTEND_DIR, "dashboard.html"))

@app.get("/agent", include_in_schema=False)
def serve_agent():
    return FileResponse(os.path.join(FRONTEND_DIR, "agent.html"))

@app.get("/chat", include_in_schema=False)
def serve_chat():
    return FileResponse(os.path.join(FRONTEND_DIR, "chat.html"))

@app.get("/voice", include_in_schema=False)
def serve_voice_test():
    return FileResponse(os.path.join(FRONTEND_DIR, "voice_test.html"))
