from __future__ import annotations

import math
from textwrap import shorten

from app.llm import generate_llm_answer


def _extractive_answer(question: str, hits: list[dict]) -> str:
    snippets = [shorten(hit["text"], width=260, placeholder="...") for hit in hits[:3]]
    return (
        f"Question: {question}\n\n"
        "Evidence-based draft answer:\n"
        + "\n".join([f"- {s}" for s in snippets])
        + "\n\n"
        "This answer is grounded in retrieved internal sources; review cited chunks before final use."
    )


def _estimate_confidence(hits: list[dict]) -> float:
    top_scores = [max(0.0, hit["score"]) for hit in hits[:3]]
    avg_score = sum(top_scores) / max(1, len(top_scores))
    confidence = 1 / (1 + math.exp(-4 * (avg_score - 0.45)))
    return float(round(confidence, 3))


def build_answer_with_mode(
    question: str,
    hits: list[dict],
    provider: str = "extractive",
    model: str | None = None,
    temperature: float = 0.2,
) -> tuple[str, float, str]:
    if not hits:
        return "I could not find enough evidence in the indexed sources.", 0.0, "empty"

    llm_answer, mode = generate_llm_answer(
        question=question,
        hits=hits,
        provider=provider,
        model=model,
        temperature=temperature,
    )
    answer = llm_answer if llm_answer else _extractive_answer(question, hits)
    confidence = _estimate_confidence(hits)
    return answer, confidence, mode


def build_answer(question: str, hits: list[dict]) -> tuple[str, float]:
    answer, confidence, _ = build_answer_with_mode(question=question, hits=hits)
    return answer, confidence
