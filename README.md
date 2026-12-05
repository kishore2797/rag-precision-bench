# rag-precision-bench

[![CI](https://github.com/kishore2797/rag-precision-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/kishore2797/rag-precision-bench/actions/workflows/ci.yml)

Zero-dependency **Python 3** evaluation harness comparing **blind fixed-window chunking** vs **page- and section-preserving indexing** (inspired by [`page_index`](https://github.com/kishore2797/page_index)) across **TF-IDF**, **Okapi BM25 (`BM25Retriever`)**, and **section-boosted BM25 (`HybridPageRetriever`)** on retrieval accuracy, exact page citations, and table integrity.

---

### Why This Exists
When a RAG assistant fails on 100-page PDFs or SLA tables, 80% of the issue is **retrieval fragmentation**, not the LLM:
- Fixed token windows slice tables in half (`table_broken=True`)
- Chunks cross page boundaries, blurring exact page citations

### Run the Benchmark & Tests
```bash
python3 -m src.cli
python3 -m src.cli --out reports/benchmark.md
python3 -m unittest discover -s tests
```

### Sample Output
| Strategy | Chunks | Recall@2 | MRR | Exact Page Citation | Table Integrity |
|---|---:|---:|---:|---:|---:|
| NaiveFixedChunker (TF-IDF) | 7 | 0.75 | 0.75 | 0.75 | 0.00 |
| PageStructureChunker (TF-IDF) | 6 | 1.00 | 1.00 | 1.00 | 1.00 |
| PageStructureChunker (BM25 Hybrid) | 6 | 1.00 | 1.00 | 1.00 | 1.00 |

### Programmatic Usage
```python
from src.rag_bench import (
    HybridPageRetriever,
    PageStructureChunker,
    evaluate_chunker,
    export_markdown_report,
    sample_corpus,
)

pages, queries = sample_corpus()
metrics = evaluate_chunker(
    PageStructureChunker(),
    pages,
    queries,
    top_k=2,
    retriever_cls=HybridPageRetriever,
    strategy_name="PageStructureChunker (BM25 Hybrid)",
)
print(export_markdown_report([metrics]))
```

---

*Built by [Kishore K](https://kishore2797.github.io) · [GitHub](https://github.com/kishore2797) · `kishorek1127@gmail.com`*
