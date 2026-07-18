@echo off
echo.
echo  ============================================
echo           StudyMate - Auto Setup
echo      RAG-based document Q^&A assistant
echo  ============================================
echo.

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo  [ERROR] python not found. Install from https://python.org
    exit /b 1
)
echo  [1/4] Python found

if not exist venv (
    echo  [2/4] Creating virtual environment...
    python -m venv venv
) else (
    echo  [2/4] Virtual environment exists
)

call venv\Scripts\activate.bat
echo.
echo  [3/4] Installing dependencies...
pip install -r backend\requirements.txt -q

if not exist .env (
    copy .env.example .env
    echo  [INFO] Created .env - add your ANTHROPIC_API_KEY to enable LLM-generated answers.
)

echo.
echo  [4/4] Launching...
echo.
echo  ============================================
echo   App -^> http://localhost:7860
echo  ============================================
echo.

cd backend
python app.py
