from __future__ import annotations

import os
from textwrap import shorten


def _build_context(hits: list[dict], max_chunks: int = 5) -> str:
    blocks = []
    for i, hit in enumerate(hits[:max_chunks], start=1):
        snippet = shorten(hit["text"], width=700, placeholder="...")
        blocks.append(
            f"[{i}] chunk_id={hit['chunk_id']} source={hit['source']}\n"
            f"snippet: {snippet}"
        )
    return "\n\n".join(blocks)


def _system_prompt() -> str:
    return (
        "You are a consulting knowledge assistant. Answer ONLY from provided context. "
        "If context is insufficient, say what is missing. Keep answer concise and factual. "
        "Cite evidence inline using [1], [2] corresponding to provided chunks."
    )


def _user_prompt(question: str, hits: list[dict]) -> str:
    context = _build_context(hits)
    return (
        f"Question:\n{question}\n\n"
        f"Context chunks:\n{context}\n\n"
        "Return: 1) direct answer 2) short bullet list of key evidence with citations."
    )


def _call_openai(question: str, hits: list[dict], model: str, temperature: float) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY")

    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    resp = client.responses.create(
        model=model,
        temperature=temperature,
        input=[
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": _user_prompt(question, hits)},
        ],
    )
    return (resp.output_text or "").strip()


def _call_anthropic(question: str, hits: list[dict], model: str, temperature: float) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("Missing ANTHROPIC_API_KEY")

    from anthropic import Anthropic

    client = Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=700,
        temperature=temperature,
        system=_system_prompt(),
        messages=[{"role": "user", "content": _user_prompt(question, hits)}],
    )
    parts = []
    for block in resp.content:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts).strip()


def _call_gemini(question: str, hits: list[dict], model: str, temperature: float) -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model,
        config=types.GenerateContentConfig(
            system_instruction=_system_prompt(),
            temperature=temperature,
        ),
        contents=_user_prompt(question, hits),
    )
    return (resp.text or "").strip()


def generate_llm_answer(
    question: str,
    hits: list[dict],
    provider: str,
    model: str | None = None,
    temperature: float = 0.2,
) -> tuple[str | None, str]:
    provider = (provider or "extractive").lower()
    if provider in {"extractive", "none", "local"}:
        return None, "extractive"

    try:
        if provider == "openai":
            answer = _call_openai(question, hits, model or "gpt-4o-mini", temperature)
            return answer, "openai"
        if provider == "anthropic":
            answer = _call_anthropic(question, hits, model or "claude-3-5-haiku-latest", temperature)
            return answer, "anthropic"
        if provider == "gemini":
            answer = _call_gemini(question, hits, model or "gemini-1.5-flash", temperature)
            return answer, "gemini"
        return None, "extractive"
    except Exception:
        return None, "extractive-fallback"
