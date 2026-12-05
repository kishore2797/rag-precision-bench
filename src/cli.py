from src.rag_bench import NaiveFixedChunker, PageStructureChunker, evaluate_chunker, sample_corpus


def main() -> None:
    pages, queries = sample_corpus()
    naive = evaluate_chunker(NaiveFixedChunker(window_words=24, overlap_words=3), pages, queries, top_k=2)
    page_aware = evaluate_chunker(PageStructureChunker(), pages, queries, top_k=2)

    print("| Strategy | Chunks | Recall@2 | MRR | Exact Page Citation | Table Integrity |")
    print("|---|---:|---:|---:|---:|---:|")
    print(
        f"| NaiveFixedChunker | {naive['chunks']} | {naive['recall_at_k']:.2f} | "
        f"{naive['mrr']:.2f} | {naive['exact_page_citation']:.2f} | {naive['table_integrity']:.2f} |"
    )
    print(
        f"| PageStructureChunker | {page_aware['chunks']} | {page_aware['recall_at_k']:.2f} | "
        f"{page_aware['mrr']:.2f} | {page_aware['exact_page_citation']:.2f} | {page_aware['table_integrity']:.2f} |"
    )


if __name__ == "__main__":
    main()
