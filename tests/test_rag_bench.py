import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from src.cli import main as cli_main
from src.rag_bench import (
    BM25Retriever,
    Chunk,
    HybridPageRetriever,
    NaiveFixedChunker,
    Page,
    PageStructureChunker,
    evaluate_chunker,
    export_markdown_report,
    sample_corpus,
)


class RagBenchTest(unittest.TestCase):
    def test_page_structure_outperforms_naive_chunking(self) -> None:
        pages, queries = sample_corpus()
        naive = evaluate_chunker(NaiveFixedChunker(window_words=24, overlap_words=3), pages, queries, top_k=2)
        page_aware = evaluate_chunker(PageStructureChunker(), pages, queries, top_k=2)
        hybrid = evaluate_chunker(
            PageStructureChunker(),
            pages,
            queries,
            top_k=2,
            retriever_cls=HybridPageRetriever,
            strategy_name="PageStructureChunker (BM25 Hybrid)",
        )

        self.assertEqual(page_aware["recall_at_k"], 1.0)
        self.assertEqual(page_aware["exact_page_citation"], 1.0)
        self.assertEqual(page_aware["table_integrity"], 1.0)
        self.assertEqual(hybrid["recall_at_k"], 1.0)
        self.assertEqual(hybrid["mrr"], 1.0)
        self.assertEqual(hybrid["exact_page_citation"], 1.0)
        self.assertEqual(hybrid["table_integrity"], 1.0)
        self.assertGreaterEqual(page_aware["table_integrity"], naive["table_integrity"])
        self.assertGreaterEqual(page_aware["exact_page_citation"], naive["exact_page_citation"])

    def test_bm25_retriever_ranking_and_parameter_validation(self) -> None:
        chunks = [
            Chunk("c1", "General deployment guidelines for worker pools.", (1,), "Ops"),
            Chunk("c2", "Vector namespace isolation prevents tenant data leaks.", (2,), "Security"),
            Chunk("c3", "Tenant encryption keys rotate every 90 days with dual keys.", (3,), "Audit"),
        ]
        retriever = BM25Retriever(chunks, k1=1.5, b=0.75)

        results = retriever.search("tenant encryption keys rotate", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].chunk_id, "c3")

        with self.assertRaises(ValueError):
            BM25Retriever(chunks, k1=-0.1)
        with self.assertRaises(ValueError):
            BM25Retriever(chunks, b=1.2)
        with self.assertRaises(ValueError):
            BM25Retriever(chunks, b=-0.1)

    def test_hybrid_page_retriever_section_header_boost_and_unknown_guard(self) -> None:
        chunks = [
            Chunk(
                "c-body-only",
                "Latency threshold is 250ms under normal traffic.",
                (1,),
                "Appendix Notes",
            ),
            Chunk(
                "c-section-match",
                "Latency threshold is 250ms under normal traffic.",
                (2,),
                "SLA Latency Commitments",
            ),
            Chunk(
                "c-unknown-section",
                "Unstructured chunk text.",
                (3,),
                "unknown",
            ),
        ]
        retriever = HybridPageRetriever(chunks, section_boost=0.5)
        ranked = retriever.search("SLA latency commitments 250ms", top_k=2)
        self.assertEqual(ranked[0].chunk_id, "c-section-match")

        # "unknown" placeholder section should not receive a section boost for query "unknown"
        scores = retriever.score_all("unknown")
        self.assertEqual(scores[2], 0.0)

        with self.assertRaises(ValueError):
            HybridPageRetriever(chunks, section_boost=-0.5)

    def test_edge_cases_empty_query_empty_corpus_and_single_page_doc(self) -> None:
        single_page = [
            Page(
                page_num=1,
                section="1. Single Page Policy",
                content="All API requests require TLS 1.3 transport encryption.",
            )
        ]
        chunks = PageStructureChunker().chunk(single_page)
        self.assertEqual(len(chunks), 1)

        bm25 = BM25Retriever(chunks)
        hybrid = HybridPageRetriever(chunks)

        # Single-page corpus still gets non-negative IDF and positive match score
        self.assertGreater(bm25.score_all("TLS encryption")[0], 0.0)
        self.assertEqual(bm25.search("TLS encryption", top_k=2)[0].page_nums, (1,))
        self.assertEqual(hybrid.search("policy TLS", top_k=2)[0].page_nums, (1,))

        # Empty / whitespace queries and non-positive top_k return empty list
        self.assertEqual(bm25.search(""), [])
        self.assertEqual(bm25.search("   \n\t "), [])
        self.assertEqual(hybrid.search(""), [])
        self.assertEqual(bm25.search("TLS", top_k=0), [])
        self.assertEqual(hybrid.search("TLS", top_k=-1), [])

        # Empty chunk list is handled without division-by-zero
        empty_bm25 = BM25Retriever([])
        empty_hybrid = HybridPageRetriever([])
        self.assertEqual(empty_bm25.search("anything"), [])
        self.assertEqual(empty_hybrid.search("anything"), [])

    def test_export_markdown_report_and_cli_out(self) -> None:
        md = export_markdown_report(
            [
                {
                    "strategy": "Alpha | One",
                    "top_k": 3,
                    "chunks": 5,
                    "recall_at_k": 0.8,
                    "mrr": 0.75,
                    "exact_page_citation": 0.6,
                    "table_integrity": 1.0,
                }
            ]
        )
        self.assertIn("| Strategy | Chunks | Recall@3 | MRR | Exact Page Citation | Table Integrity |", md)
        self.assertIn("| Alpha \\| One | 5 | 0.80 | 0.75 | 0.60 | 1.00 |", md)

        mapping_md = export_markdown_report(
            {
                "MappedStrategy": {
                    "chunks": 4,
                    "recall_at_k": 1.0,
                    "mrr": 1.0,
                    "exact_page_citation": 1.0,
                    "table_integrity": 1.0,
                }
            },
            top_k=2,
        )
        self.assertIn("| MappedStrategy | 4 | 1.00 | 1.00 | 1.00 | 1.00 |", mapping_md)

        empty_md = export_markdown_report([])
        self.assertEqual(
            empty_md,
            "| Strategy | Chunks | Recall@2 | MRR | Exact Page Citation | Table Integrity |\n|---|---:|---:|---:|---:|---:|",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "reports" / "bench.md"
            buf = io.StringIO()
            with redirect_stdout(buf):
                cli_main(["--out", str(out_file)])
            stdout_text = buf.getvalue()
            written_text = out_file.read_text(encoding="utf-8")
            self.assertEqual(stdout_text, written_text)
            self.assertIn("NaiveFixedChunker (TF-IDF)", written_text)
            self.assertIn("PageStructureChunker (TF-IDF)", written_text)
            self.assertIn("PageStructureChunker (BM25 Hybrid)", written_text)


if __name__ == "__main__":
    unittest.main()
