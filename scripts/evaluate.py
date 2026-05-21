from __future__ import annotations

import argparse

from app.config import INDEX_FILE
from app.evaluation import run_eval
from app.index_store import HybridIndex
from app.qa import build_answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run custom retrieval evaluation")
    parser.add_argument("eval_file", type=str, help="Path to JSONL eval file")
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    idx = HybridIndex.load(INDEX_FILE)
    summary = run_eval(
        index=idx,
        ask_fn=lambda q, h: build_answer(q, h),
        eval_file=args.eval_file,
        top_k=args.top_k,
    )
    print(summary)


if __name__ == "__main__":
    main()
