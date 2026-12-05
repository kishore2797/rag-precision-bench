# rag-precision-bench

Zero-dependency **Python 3** evaluation harness comparing **blind fixed-window chunking** vs **page- and section-preserving indexing** (inspired by [`page_index`](https://github.com/kishore2797/page_index)) on retrieval accuracy, exact page citations, and table integrity.

---

### Why This Exists
When a RAG assistant fails on 100-page PDFs or SLA tables, 80% of the issue is **retrieval fragmentation**, not the LLM:
- Fixed token windows slice tables in half (`table_broken=True`)
- Chunks cross page boundaries, blurring exact page citations

### Run the Benchmark
```bash
python3 -m src.cli
python3 -m unittest discover -s tests
```

### Sample Output
| Strategy | Chunks | Recall@2 | MRR | Exact Page Citation | Table Integrity |
|---|---:|---:|---:|---:|---:|
| `NaiveFixedChunker` | 7 | 0.75 | 0.75 | 0.75 | 0.00 |
| `PageStructureChunker` | 6 | 1.00 | 1.00 | 1.00 | 1.00 |

---

*Built by [Kishore K](https://kishore2797.github.io) · [GitHub](https://github.com/kishore2797) · `kishorek1127@gmail.com`*
