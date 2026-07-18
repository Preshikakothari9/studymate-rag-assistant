"""
Answer generation from retrieved context.

Two modes, chosen automatically:

  - LLM mode (ANTHROPIC_API_KEY set): retrieved chunks are placed in the
    system prompt as grounding context, and the model is instructed to
    answer only from that context and say so when it can't. This is the
    actual "generation" half of RAG.

  - Extractive fallback (no API key): the app still works without paying
    for API calls — it returns the most relevant retrieved chunk directly
    with a clear label, so the demo is never dead on arrival for someone
    testing it without credentials.
"""

import os
import requests

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")

SYSTEM_PROMPT = """You are a study assistant. Answer the user's question using ONLY the
context excerpts provided below. Each excerpt is labeled with a source number.

Rules:
- If the context does not contain the answer, say so plainly — do not guess or use outside knowledge.
- Cite which excerpt number(s) support each claim, like [1] or [1, 3].
- Keep answers concise and directly responsive to the question.

Context excerpts:
{context}
"""


def _build_context_block(hits: list[dict]) -> str:
    lines = []
    for i, h in enumerate(hits, start=1):
        lines.append(f"[{i}] (from \"{h['doc_name']}\", relevance {h['score']:.2f})\n{h['text']}")
    return "\n\n".join(lines)


def generate_answer(question: str, hits: list[dict]) -> dict:
    if not hits:
        return {
            "answer": "I couldn't find anything relevant in your uploaded documents for that question. "
                      "Try uploading a document that covers this topic, or rephrase your question.",
            "mode": "no_context",
        }

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        top = hits[0]
        return {
            "answer": (
                f"[No ANTHROPIC_API_KEY configured — showing the most relevant excerpt directly]\n\n"
                f"{top['text']}"
            ),
            "mode": "extractive_fallback",
        }

    try:
        response = requests.post(
            ANTHROPIC_URL,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": DEFAULT_MODEL,
                "max_tokens": 500,
                "system": SYSTEM_PROMPT.format(context=_build_context_block(hits)),
                "messages": [{"role": "user", "content": question}],
            },
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        text = "".join(block.get("text", "") for block in data.get("content", []) if block.get("type") == "text")
        return {"answer": text.strip(), "mode": "llm"}
    except requests.exceptions.RequestException as e:
        print(f"[LLM ERROR] {e} | response body: {getattr(e.response, 'text', 'no response')}")
        top = hits[0]
        return {
            "answer": (
                f"[LLM request failed ({e.__class__.__name__}) — showing the most relevant excerpt instead]\n\n"
                f"{top['text']}"
            ),
            "mode": "extractive_fallback_error",
        }
