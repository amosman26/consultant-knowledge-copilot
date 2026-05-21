from __future__ import annotations

import math
import re
from textwrap import shorten

from app.llm import generate_llm_answer


_LIST_TRIGGER_WORDS = {
    "what",
    "which",
    "list",
    "listed",
    "show",
    "name",
}

_FRAMEWORK_HINTS = {
    "react",
    "react.js",
    "next",
    "next.js",
    "vue",
    "vue.js",
    "angular",
    "svelte",
    "nuxt",
    "nuxt.js",
}

_CLOUD_HINTS = {
    "aws": "AWS",
    "amazon web services": "AWS",
    "azure": "Microsoft Azure",
    "microsoft azure": "Microsoft Azure",
    "gcp": "GCP",
    "google cloud": "GCP",
}


def _tokenize_csv_items(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r",|\||/", text) if p.strip()]
    return parts


def _normalize_item(item: str) -> str:
    cleaned = re.sub(r"\s+", " ", item.strip())
    return cleaned.rstrip(".")


def _is_list_question(question: str) -> bool:
    q = question.lower()
    return any(word in q for word in _LIST_TRIGGER_WORDS)


def _extract_candidate_items(hits: list[dict]) -> list[str]:
    candidates: list[str] = []
    for hit in hits[:3]:
        text = hit["text"]
        for key in ["Frontend:", "TECHNICAL SKILLS", "Technical Skills"]:
            if key in text:
                snippet = text[text.find(key) :]
                candidates.extend(_tokenize_csv_items(snippet))
                break
        else:
            candidates.extend(_tokenize_csv_items(text))
    return [_normalize_item(c) for c in candidates if len(c) > 1]


def _filter_items_for_question(question: str, items: list[str]) -> list[str]:
    q = question.lower()
    normalized = []
    seen = set()

    is_framework_q = "javascript framework" in q or "framework" in q
    is_cloud_q = "cloud" in q or "platform" in q

    if is_cloud_q:
        cloud_seen = set()
        cloud_items = []
        for item in items:
            low = item.lower()
            for hint, canonical in _CLOUD_HINTS.items():
                if hint in low and canonical.lower() not in cloud_seen:
                    cloud_seen.add(canonical.lower())
                    cloud_items.append(canonical)
        if cloud_items:
            return cloud_items

    for item in items:
        low = item.lower()
        if is_framework_q:
            if not any(h in low for h in _FRAMEWORK_HINTS):
                continue
            if len(item) > 28:
                continue
            if any(token in low for token in ["●", "|", "served", "users", "platform", "united", "costa"]):
                continue
            if not re.fullmatch(r"[a-zA-Z0-9.+\-\s]+", item):
                continue
        if low in seen:
            continue
        seen.add(low)
        normalized.append(item)

    return normalized


def _extractive_answer(question: str, hits: list[dict]) -> str:
    if _is_list_question(question):
        candidates = _extract_candidate_items(hits)
        filtered = _filter_items_for_question(question, candidates)
        top_items = filtered[:10]
        if top_items:
            return (
                f"Question: {question}\n\n"
                "Evidence-based list:\n"
                + "\n".join([f"- {item}" for item in top_items])
                + "\n\n"
                "Grounded in retrieved sources; verify using citations below."
            )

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
