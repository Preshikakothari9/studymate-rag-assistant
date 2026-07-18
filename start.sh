#!/bin/bash
set -e

echo ""
echo " ╔══════════════════════════════════════════╗"
echo " ║         StudyMate — Auto Setup            ║"
echo " ║     RAG-based document Q&A assistant      ║"
echo " ╚══════════════════════════════════════════╝"
echo ""

if ! command -v python3 &>/dev/null; then
    echo " [ERROR] python3 not found. Install from https://python.org"
    exit 1
fi
echo " [1/4] Python found ✓"

if [ ! -d "venv" ]; then
    echo " [2/4] Creating virtual environment..."
    python3 -m venv venv
else
    echo " [2/4] Virtual environment exists ✓"
fi

source venv/bin/activate
echo ""
echo " [3/4] Installing dependencies (first run downloads an embedding model, ~130MB)..."
pip install -r backend/requirements.txt -q

if [ ! -f ".env" ]; then
    cp .env.example .env
    echo " [INFO] Created .env — add your ANTHROPIC_API_KEY to enable LLM-generated answers."
fi

echo ""
echo " [4/4] Launching..."
echo ""
echo " ════════════════════════════════════════════"
echo "  App → http://localhost:7860"
echo " ════════════════════════════════════════════"
echo ""

set -a
source .env
set +a

cd backend
python app.py
