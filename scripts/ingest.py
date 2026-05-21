from __future__ import annotations

import argparse

from app.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, INDEX_FILE
from app.ingestion import build_chunks
from app.index_store import HybridIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest files into hybrid index")
    parser.add_argument("paths", nargs="+", help="Files or directories to ingest")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    args = parser.parse_args()

    docs = build_chunks(args.paths, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    if not docs:
        raise SystemExit("No supported files found.")

    idx = HybridIndex()
    idx.build(docs)
    idx.save(INDEX_FILE)

    print(f"Indexed {len(docs)} chunks from {len({d['source'] for d in docs})} sources.")
    print(f"Saved index to: {INDEX_FILE}")


if __name__ == "__main__":
    main()
