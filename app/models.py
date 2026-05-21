from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    paths: list[str] = Field(default_factory=list)
    chunk_size: int = 900
    chunk_overlap: int = 120


class AskRequest(BaseModel):
    question: str
    top_k: int = 6
    provider: str = "extractive"
    model: str | None = None
    temperature: float = 0.2


class Citation(BaseModel):
    source: str
    chunk_id: str
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    confidence: float
    generation_mode: str
    citations: list[Citation]


class EvalRequest(BaseModel):
    eval_file: str
    top_k: int = 6
