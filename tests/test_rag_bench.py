import unittest

from src.rag_bench import NaiveFixedChunker, PageStructureChunker, evaluate_chunker, sample_corpus


class RagBenchTest(unittest.TestCase):
    def test_page_structure_outperforms_naive_chunking(self) -> None:
        pages, queries = sample_corpus()
        naive = evaluate_chunker(NaiveFixedChunker(window_words=24, overlap_words=3), pages, queries, top_k=2)
        page_aware = evaluate_chunker(PageStructureChunker(), pages, queries, top_k=2)

        self.assertEqual(page_aware["recall_at_k"], 1.0)
        self.assertEqual(page_aware["exact_page_citation"], 1.0)
        self.assertEqual(page_aware["table_integrity"], 1.0)
        self.assertGreaterEqual(page_aware["table_integrity"], naive["table_integrity"])
        self.assertGreaterEqual(page_aware["exact_page_citation"], naive["exact_page_citation"])


if __name__ == "__main__":
    unittest.main()
