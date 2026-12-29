"""
Main FastAPI entry point for EvidenceGuard.
Configures CORS, lifespan hooks, static assets, and API routes.
"""
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.database.db import init_db, SessionLocal
from backend.app.database.models import DocumentModel
from backend.app.ingestion.seed import seed_sample_corpora
from backend.app.api.routes import router

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle startup and shutdown hooks."""
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION} in {settings.APP_ENV} mode...")
    # Initialize SQLite tables
    init_db()
    logger.info("Database initialized successfully.")

    # Auto-seed reference corpora if database is fresh
    db = SessionLocal()
    try:
        doc_count = db.query(DocumentModel).count()
        if doc_count == 0:
            logger.info("Database is empty. Auto-seeding reference corpora from data/sample/...")
            seeded = seed_sample_corpora(db)
            logger.info(f"Auto-seeded {len(seeded)} reference corpora on startup.")
    except Exception as e:
        logger.warning(f"Could not auto-seed sample documents: {e}")
    finally:
        db.close()

    yield
    logger.info("EvidenceGuard backend shutting down gracefully.")


app = FastAPI(
    title="EvidenceGuard API",
    description="Evidence-Grounded Retrieval-Augmented Generation System with Claim-Level Hallucination Detection and Verification",
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS Middleware allowing local frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "*"  # In development, support any local port
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

# Mount static files for modern interactive dashboard
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def root(request: Request):
    """Serves the interactive research dashboard to web browsers, or API info to JSON clients."""
    index_file = STATIC_DIR / "index.html"
    accept_header = request.headers.get("accept", "")
    if "text/html" in accept_header and index_file.exists():
        return FileResponse(index_file)

    return {
        "project": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "description": "Evidence-Grounded RAG with Claim-Level Verification",
        "dashboard_url": "http://127.0.0.1:8000/",
        "docs_url": "/docs",
        "health_url": "/api/health",
    }


@app.get("/app")
@app.get("/dashboard")
def dashboard():
    """Explicit endpoint for opening the interactive web research dashboard."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "Static research dashboard assets not found."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host=settings.API_HOST, port=settings.API_PORT, reload=settings.DEBUG)
