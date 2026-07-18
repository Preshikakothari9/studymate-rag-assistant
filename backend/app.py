import os
import uuid
import time
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

from rag.chunking import chunk_text
from rag.extract import extract_text
from rag import store
from rag.generate import generate_answer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")
PERSIST_DIR = os.path.join(BASE_DIR, "chroma_store")
FRONTEND_DIR = os.path.join(os.path.dirname(BASE_DIR), "frontend")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(PERSIST_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_FILE_MB = 15

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_MB * 1024 * 1024
CORS(app)


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "llm_configured": bool(os.environ.get("ANTHROPIC_API_KEY")),
    })


@app.route("/api/documents", methods=["GET"])
def list_documents():
    return jsonify({"documents": store.list_documents(PERSIST_DIR)})


@app.route("/api/documents", methods=["POST"])
def upload_document():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f = request.files["file"]
    filename = secure_filename(f.filename or "")
    ext = os.path.splitext(filename)[1].lower()

    if not filename or ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"}), 400

    doc_id = uuid.uuid4().hex[:12]
    saved_path = os.path.join(UPLOAD_DIR, f"{doc_id}_{filename}")
    f.save(saved_path)

    try:
        raw_text = extract_text(saved_path)
        if not raw_text.strip():
            return jsonify({"error": "No extractable text found in this file (is the PDF scanned/image-only?)"}), 422

        chunks = chunk_text(raw_text)
        chunk_strings = [c.text for c in chunks]
        n = store.add_chunks(PERSIST_DIR, doc_id, filename, chunk_strings)

        return jsonify({
            "doc_id": doc_id,
            "doc_name": filename,
            "chunks_indexed": n,
        })
    except Exception as e:
        return jsonify({"error": f"Failed to process document: {e}"}), 500


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id):
    store.delete_document(PERSIST_DIR, doc_id)
    return jsonify({"deleted": doc_id})


@app.route("/api/query", methods=["POST"])
def query():
    body = request.json or {}
    question = (body.get("question") or "").strip()
    top_k = int(body.get("top_k", 4))

    if not question:
        return jsonify({"error": "question is required"}), 400

    t0 = time.time()
    hits = store.query(PERSIST_DIR, question, top_k=top_k)
    retrieval_ms = round((time.time() - t0) * 1000)

    t1 = time.time()
    result = generate_answer(question, hits)
    generation_ms = round((time.time() - t1) * 1000)

    return jsonify({
        "question": question,
        "answer": result["answer"],
        "mode": result["mode"],
        "sources": hits,
        "timing_ms": {"retrieval": retrieval_ms, "generation": generation_ms},
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    print(f"\n  [OK]  StudyMate RAG backend running -> http://0.0.0.0:{port}\n")
    print(f"  [INFO] LLM mode: {'enabled' if os.environ.get('ANTHROPIC_API_KEY') else 'DISABLED (extractive fallback only) — set ANTHROPIC_API_KEY to enable'}\n")
    app.run(debug=False, host="0.0.0.0", port=port, threaded=True)
