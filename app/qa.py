from __future__ import annotations

import math
from textwrap import shorten


def build_answer(question: str, hits: list[dict]) -> tuple[str, float]:
    if not hits:
        return "I could not find enough evidence in the indexed sources.", 0.0

    # Simple extractive baseline: concatenate strongest evidence snippets.
    snippets = [shorten(hit["text"], width=260, placeholder="...") for hit in hits[:3]]
    answer = (
        f"Question: {question}\n\n"
        "Evidence-based draft answer:\n"
        + "\n".join([f"- {s}" for s in snippets])
        + "\n\n"
        "This answer is grounded in retrieved internal sources; review cited chunks before final use."
    )

    top_scores = [max(0.0, hit["score"]) for hit in hits[:3]]
    avg_score = sum(top_scores) / max(1, len(top_scores))
    confidence = 1 / (1 + math.exp(-4 * (avg_score - 0.45)))
    return answer, float(round(confidence, 3))
