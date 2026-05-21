# Consultant Knowledge Copilot (RAG + Citations)

A production-style starter project for consulting teams to query internal content with hybrid retrieval and grounded citations.

## What this project demonstrates

- Ingestion for `.pptx`, `.pdf`, `.docx`, `.txt`, `.md`
- Hybrid retrieval: BM25 + vector similarity
- Answer generation with citations and confidence score
- Optional LLM generation with OpenAI, Anthropic, or Gemini
- Retrieval evaluation with a Streamlit dashboard

## Architecture

```mermaid
flowchart LR
A[Raw files: PDF/DOCX/PPTX/Notes] --> B[Ingestion + Chunking]
B --> C[Hybrid Index]
C --> D[BM25 Index]
C --> E[Vector Embeddings]
F[User Question] --> G[Hybrid Retriever]
D --> G
E --> G
G --> H[Answer Composer]
H --> I[Answer + Citations + Confidence]
G --> J[Evaluation Metrics]
J --> K[Streamlit Dashboard]
```

## Quickstart

1. Create and activate environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Put files in `data/raw/` or point to any folder.

3. Ingest documents:

```bash
PYTHONPATH=. python scripts/ingest.py data/raw
```

4. Ask a question from CLI:

```bash
PYTHONPATH=. python scripts/ask.py "What are Almonzer's core backend skills?"
```

Provider-based generation examples:

```bash
# Extractive mode (default, no API key needed)
PYTHONPATH=. python scripts/ask.py "Summarize cloud experience"

# OpenAI mode
export OPENAI_API_KEY="..."
PYTHONPATH=. python scripts/ask.py "Summarize cloud experience" --provider openai --model gpt-4o-mini

# Anthropic mode
export ANTHROPIC_API_KEY="..."
PYTHONPATH=. python scripts/ask.py "Summarize cloud experience" --provider anthropic --model claude-3-5-haiku-latest

# Gemini mode
export GEMINI_API_KEY="..."
PYTHONPATH=. python scripts/ask.py "Summarize cloud experience" --provider gemini --model gemini-1.5-flash
```

5. Run API server:

```bash
PYTHONPATH=. uvicorn app.main:app --reload
```

Then open `http://127.0.0.1:8000/docs`.

6. Run evaluation:

```bash
PYTHONPATH=. python scripts/evaluate.py data/eval_sample.jsonl
streamlit run dashboard/app.py
```

7. Record business KPI (manual vs copilot timing):

```bash
# Log one manual run
PYTHONPATH=. python scripts/kpi.py add --task-id prep_brief --mode manual --duration-sec 520

# Log one copilot-assisted run
PYTHONPATH=. python scripts/kpi.py add --task-id prep_brief --mode copilot --duration-sec 240

# View summary
PYTHONPATH=. python scripts/kpi.py summary --task-id prep_brief
```

## API endpoints

- `POST /ingest`
- `POST /ask`
- `POST /evaluate`
- `POST /kpi/run`
- `GET /kpi/summary`
- `GET /health`

## KPI framing for interviews

Track and report:

- Analyst prep-time reduction (baseline vs copilot-assisted)
- Retrieval recall@k on target document sets
- Average answer confidence and human acceptance rate

Tip: report KPI as a percent reduction using:

time_saved_pct = (manual_avg_sec - copilot_avg_sec) / manual_avg_sec

## Ask API payload with provider selection

```json
{
	"question": "What cloud platforms are listed?",
	"top_k": 6,
	"provider": "openai",
	"model": "gpt-4o-mini",
	"temperature": 0.2
}
```

## Next upgrades

- Add LLM provider abstraction for Claude/GPT/Gemini generation
- Add reranker and metadata filtering
- Add user feedback loop for continuous retrieval tuning
