from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.config import METRICS_DIR


@dataclass
class EvalResult:
    question: str
    expected_source_contains: str
    found_in_top_k: bool
    top_score: float
    confidence: float


def run_eval(index, ask_fn, eval_file: str, top_k: int = 6) -> dict:
    dataset = Path(eval_file)
    if not dataset.exists():
        raise FileNotFoundError(f"Eval file not found: {eval_file}")

    rows = []
    for line in dataset.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))

    results: list[EvalResult] = []
    for row in rows:
        question = row["question"]
        expected = row.get("expected_source_contains", "")

        hits = index.search(question=question, top_k=top_k)
        answer, confidence = ask_fn(question, hits)
        _ = answer

        found = any(expected.lower() in hit["source"].lower() for hit in hits)
        top_score = hits[0]["score"] if hits else 0.0

        results.append(
            EvalResult(
                question=question,
                expected_source_contains=expected,
                found_in_top_k=found,
                top_score=float(top_score),
                confidence=float(confidence),
            )
        )

    total = len(results) or 1
    retrieval_recall_at_k = sum(1 for r in results if r.found_in_top_k) / total
    avg_confidence = sum(r.confidence for r in results) / total
    avg_top_score = sum(r.top_score for r in results) / total

    payload = {
        "samples": len(results),
        "retrieval_recall_at_k": round(retrieval_recall_at_k, 4),
        "avg_confidence": round(avg_confidence, 4),
        "avg_top_score": round(avg_top_score, 4),
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r.__dict__ for r in results]).to_csv(METRICS_DIR / "eval_rows.csv", index=False)
    (METRICS_DIR / "eval_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload
