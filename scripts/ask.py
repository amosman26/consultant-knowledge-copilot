from __future__ import annotations

import argparse

from app.config import INDEX_FILE
from app.index_store import HybridIndex
from app.qa import build_answer_with_mode


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the consultant knowledge copilot")
    parser.add_argument("question", type=str)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--provider", type=str, default="extractive")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()

    idx = HybridIndex.load(INDEX_FILE)
    hits = idx.search(args.question, top_k=args.top_k)
    answer, confidence, mode = build_answer_with_mode(
        question=args.question,
        hits=hits,
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
    )

    print("\nANSWER\n")
    print(answer)
    print(f"\nGeneration mode: {mode}")
    print(f"\nConfidence: {confidence}")
    print("\nCITATIONS\n")
    for i, hit in enumerate(hits, start=1):
        print(f"{i}. {hit['source']} | {hit['chunk_id']} | score={hit['score']:.4f}")


if __name__ == "__main__":
    main()
