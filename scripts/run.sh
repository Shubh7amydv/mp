#!/usr/bin/env bash
# EvidenceGuard Server Launch Script
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "=========================================================="
echo " Starting EvidenceGuard RAG & Hallucination Verifier"
echo "=========================================================="

if [ -d ".venv" ]; then
    echo "Activating virtual environment (.venv)..."
    source .venv/bin/activate
else
    echo "Virtual environment not found at .venv. Please create one with:"
    echo "  python3 -m venv .venv && source .venv/bin/activate && pip install -r backend/requirements.txt"
    exit 1
fi

HOST="${API_HOST:-127.0.0.1}"
PORT="${API_PORT:-8000}"

echo "Starting FastAPI server on http://${HOST}:${PORT} ..."
echo "  - Interactive Research Dashboard: http://${HOST}:${PORT}/"
echo "  - OpenAPI / Swagger UI:           http://${HOST}:${PORT}/docs"
echo "  - System Health Endpoint:         http://${HOST}:${PORT}/api/health"
echo "=========================================================="

exec uvicorn backend.app.main:app --host "$HOST" --port "$PORT" --reload
