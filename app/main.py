from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException

from app.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_TOP_K, INDEX_FILE
from app.evaluation import run_eval
from app.ingestion import build_chunks
from app.index_store import HybridIndex
from app.kpi import kpi_summary, record_kpi_run
from app.models import (
    AskRequest,
    AskResponse,
    Citation,
    EvalRequest,
    IngestRequest,
    KpiRunRequest,
    KpiSummaryResponse,
)
from app.qa import build_answer, build_answer_with_mode

app = FastAPI(title="Consultant Knowledge Copilot")


def load_index_or_fail() -> HybridIndex:
    if not INDEX_FILE.exists():
        raise HTTPException(status_code=400, detail="Index not found. Run /ingest first.")
    return HybridIndex.load(INDEX_FILE)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "index_exists": INDEX_FILE.exists()}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    paths = req.paths or [str(Path("data/raw").resolve())]
    docs = build_chunks(
        paths=paths,
        chunk_size=req.chunk_size or DEFAULT_CHUNK_SIZE,
        chunk_overlap=req.chunk_overlap or DEFAULT_CHUNK_OVERLAP,
    )
    if not docs:
        raise HTTPException(status_code=400, detail="No supported files found to ingest.")

    idx = HybridIndex()
    idx.build(docs)
    idx.save(INDEX_FILE)

    unique_sources = len({d["source"] for d in docs})
    return {"indexed_chunks": len(docs), "indexed_sources": unique_sources, "index_file": str(INDEX_FILE)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    idx = load_index_or_fail()
    hits = idx.search(question=req.question, top_k=req.top_k or DEFAULT_TOP_K)
    answer, confidence, mode = build_answer_with_mode(
        question=req.question,
        hits=hits,
        provider=req.provider,
        model=req.model,
        temperature=req.temperature,
    )

    citations = [
        Citation(
            source=h["source"],
            chunk_id=h["chunk_id"],
            score=round(h["score"], 4),
            snippet=h["text"][:220] + ("..." if len(h["text"]) > 220 else ""),
        )
        for h in hits
    ]

    return AskResponse(
        answer=answer,
        confidence=confidence,
        generation_mode=mode,
        citations=citations,
    )


@app.post("/evaluate")
def evaluate(req: EvalRequest) -> dict:
    idx = load_index_or_fail()
    summary = run_eval(
        index=idx,
        ask_fn=lambda q, h: build_answer(q, h),
        eval_file=req.eval_file,
        top_k=req.top_k,
    )
    return summary


@app.post("/kpi/run")
def add_kpi_run(req: KpiRunRequest) -> dict:
    try:
        return record_kpi_run(
            task_id=req.task_id,
            mode=req.mode,
            duration_sec=req.duration_sec,
            notes=req.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/kpi/summary", response_model=KpiSummaryResponse)
def get_kpi_summary(task_id: str | None = None) -> KpiSummaryResponse:
    summary = kpi_summary(task_id=task_id)
    return KpiSummaryResponse(**summary)
