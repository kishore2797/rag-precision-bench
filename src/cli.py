from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from src.rag_bench import (
    HybridPageRetriever,
    NaiveFixedChunker,
    PageStructureChunker,
    TfidfRetriever,
    evaluate_chunker,
    export_markdown_report,
    sample_corpus,
)


def run_benchmark() -> list[dict]:
    pages, queries = sample_corpus()
    return [
        evaluate_chunker(
            NaiveFixedChunker(window_words=24, overlap_words=3),
            pages,
            queries,
            top_k=2,
            retriever_cls=TfidfRetriever,
            strategy_name="NaiveFixedChunker (TF-IDF)",
        ),
        evaluate_chunker(
            PageStructureChunker(),
            pages,
            queries,
            top_k=2,
            retriever_cls=TfidfRetriever,
            strategy_name="PageStructureChunker (TF-IDF)",
        ),
        evaluate_chunker(
            PageStructureChunker(),
            pages,
            queries,
            top_k=2,
            retriever_cls=HybridPageRetriever,
            strategy_name="PageStructureChunker (BM25 Hybrid)",
        ),
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark chunking and retrieval strategies on precision, citations, and table integrity."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write the Markdown benchmark report.",
    )
    args = parser.parse_args(argv)

    results = run_benchmark()
    report = export_markdown_report(results, top_k=2)
    print(report)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
