from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class Page:
    page_num: int
    section: str
    content: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    page_nums: tuple[int, ...]
    section: str
    table_broken: bool = False


@dataclass(frozen=True)
class EvalQuery:
    query: str
    expected_page: int
    expected_keyword: str
    requires_intact_table: bool = False


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class NaiveFixedChunker:
    """Blind fixed-word window chunker that ignores page boundaries and tables."""

    def __init__(self, window_words: int = 28, overlap_words: int = 4) -> None:
        self.window_words = window_words
        self.overlap_words = overlap_words

    def chunk(self, pages: Iterable[Page]) -> list[Chunk]:
        stream: list[tuple[str, int]] = []
        for page in pages:
            for word in page.content.split():
                stream.append((word, page.page_num))

        chunks: list[Chunk] = []
        step = max(1, self.window_words - self.overlap_words)
        idx = 0
        cid = 0
        while idx < len(stream):
            window = stream[idx : idx + self.window_words]
            text = " ".join(w for w, _ in window)
            page_nums = tuple(sorted({p for _, p in window}))
            table_broken = ("|---" in text or "TABLE:" in text) and ("END_TABLE" not in text or "TABLE:" not in text)
            chunks.append(
                Chunk(
                    chunk_id=f"naive-{cid}",
                    text=text,
                    page_nums=page_nums,
                    section="unknown",
                    table_broken=table_broken,
                )
            )
            cid += 1
            if idx + self.window_words >= len(stream):
                break
            idx += step
        return chunks


class PageStructureChunker:
    """Page- and section-preserving chunker inspired by PageIndex."""

    def chunk(self, pages: Iterable[Page]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in pages:
            blocks = [b.strip() for b in page.content.split("\n\n") if b.strip()]
            for b_idx, block in enumerate(blocks):
                chunks.append(
                    Chunk(
                        chunk_id=f"page-{page.page_num}-{b_idx}",
                        text=f"[{page.section} | Page {page.page_num}]\n{block}",
                        page_nums=(page.page_num,),
                        section=page.section,
                        table_broken=False,
                    )
                )
        return chunks


class TfidfRetriever:
    """Pure-stdlib TF-IDF cosine similarity retriever."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        n_docs = max(1, len(chunks))
        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        self.idf = {term: math.log((1 + n_docs) / (1 + freq)) + 1.0 for term, freq in df.items()}
        self.doc_vecs = [self._vectorize(toks) for toks in self.doc_tokens]

    def _vectorize(self, toks: list[str]) -> dict[str, float]:
        tf = Counter(toks)
        total = max(1, len(toks))
        return {t: (cnt / total) * self.idf.get(t, 1.0) for t, cnt in tf.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(val * b.get(term, 0.0) for term, val in a.items())
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query: str, top_k: int = 3) -> list[Chunk]:
        if top_k <= 0 or not self.chunks:
            return []
        q_vec = self._vectorize(tokenize(query))
        scored = sorted(
            zip(self.chunks, self.doc_vecs),
            key=lambda pair: self._cosine(q_vec, pair[1]),
            reverse=True,
        )
        return [c for c, _ in scored[:top_k]]


class BM25Retriever:
    """Pure-stdlib Okapi BM25 retriever with configurable k1 and b parameters."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not (0.0 <= b <= 1.0):
            raise ValueError("b must be between 0.0 and 1.0")

        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(c.text) for c in self.chunks]
        self.doc_tf = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = (sum(self.doc_lens) / len(self.chunks)) if self.chunks else 0.0

        n_docs = len(self.chunks)
        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))

        # Non-negative Okapi IDF variant avoids negative weights on tiny/single-page corpora.
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return [0.0] * len(self.chunks)

        scores: list[float] = []
        for tf_map, dl in zip(self.doc_tf, self.doc_lens):
            norm = (1.0 - self.b + self.b * (dl / self.avgdl)) if self.avgdl > 0 else 1.0
            total = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * norm
                if denom > 0:
                    total += idf * ((tf * (self.k1 + 1.0)) / denom)
            scores.append(total)
        return scores

    def search(self, query: str, top_k: int = 3) -> list[Chunk]:
        if top_k <= 0 or not self.chunks or not tokenize(query):
            return []
        scores = self.score_all(query)
        ranked = sorted(
            zip(self.chunks, scores),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [c for c, _ in ranked[:top_k]]


class HybridPageRetriever:
    """Hybrid retriever combining Okapi BM25 lexical scoring with page-section header boost."""

    def __init__(
        self,
        chunks: list[Chunk],
        k1: float = 1.5,
        b: float = 0.75,
        section_boost: float = 0.35,
    ) -> None:
        if section_boost < 0:
            raise ValueError("section_boost must be non-negative")
        self.chunks = list(chunks)
        self.section_boost = section_boost
        self.bm25 = BM25Retriever(self.chunks, k1=k1, b=b)
        self.section_tokens = [
            set() if c.section.strip().lower() == "unknown" else set(tokenize(c.section))
            for c in self.chunks
        ]

    def score_all(self, query: str) -> list[float]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return [0.0] * len(self.chunks)

        q_set = set(q_tokens)
        bm25_scores = self.bm25.score_all(query)
        max_bm25 = max(bm25_scores, default=0.0)

        combined: list[float] = []
        for bm25_raw, sec_toks in zip(bm25_scores, self.section_tokens):
            norm_bm25 = (bm25_raw / max_bm25) if max_bm25 > 0 else 0.0
            sec_overlap = (len(q_set & sec_toks) / len(q_set)) if sec_toks else 0.0
            combined.append(norm_bm25 + self.section_boost * sec_overlap)
        return combined

    def search(self, query: str, top_k: int = 3) -> list[Chunk]:
        if top_k <= 0 or not self.chunks or not tokenize(query):
            return []
        scores = self.score_all(query)
        ranked = sorted(
            zip(self.chunks, scores),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [c for c, _ in ranked[:top_k]]


def sample_corpus() -> tuple[list[Page], list[EvalQuery]]:
    pages = [
        Page(
            page_num=1,
            section="1. Master Services Agreement — Liability",
            content=(
                "Section 1.1 Indemnification Scope. Provider liability under this Master Services "
                "Agreement shall not exceed twelve months of recurring platform fees paid prior to the claim.\n\n"
                "Section 1.2 Exclusion of Consequential Damages. Neither party is liable for indirect "
                "or consequential revenue losses except in cases of willful data breach."
            ),
        ),
        Page(
            page_num=2,
            section="2. SLA & Latency Tiers",
            content=(
                "Section 2.1 Production Latency Commitments. All tenant vector queries execute inside "
                "isolated customer namespaces with zero cross-tenant fallback.\n\n"
                "TABLE: SLA Tiers\n"
                "| Tier | p95 Latency | Uptime | Isolation |\n"
                "|---|---:|---:|---|\n"
                "| Starter | 850ms | 99.5% | Namespace |\n"
                "| Enterprise | 380ms | 99.95% | Dedicated Index |\n"
                "END_TABLE"
            ),
        ),
        Page(
            page_num=3,
            section="3. Data Retention & Audit",
            content=(
                "Section 3.1 Immutable Audit Log. Every tool invocation is validated against JSON schemas "
                "and persisted to an append-only event sink for 365 days.\n\n"
                "Section 3.2 Key Rotation Schedule. Tenant encryption keys rotate every 90 days with "
                "zero-downtime dual-key verification."
            ),
        ),
    ]

    queries = [
        EvalQuery("What is the Enterprise p95 latency and uptime SLA tier?", expected_page=2, expected_keyword="380ms", requires_intact_table=True),
        EvalQuery("How long are JSON schema tool invocation logs retained?", expected_page=3, expected_keyword="365 days"),
        EvalQuery("What is the cap on indemnification liability in months?", expected_page=1, expected_keyword="twelve months"),
        EvalQuery("How often do tenant encryption keys rotate?", expected_page=3, expected_keyword="90 days"),
    ]
    return pages, queries


def evaluate_chunker(
    chunker,
    pages: list[Page],
    queries: list[EvalQuery],
    top_k: int = 2,
    retriever_cls: type = TfidfRetriever,
    strategy_name: str | None = None,
) -> dict[str, Any]:
    chunks = chunker.chunk(pages)
    retriever = retriever_cls(chunks)

    hits_at_k = 0
    citation_exact = 0
    mrr_sum = 0.0
    table_checks = 0
    table_intact = 0

    for q in queries:
        results = retriever.search(q.query, top_k=top_k)
        matched_rank = None
        for rank, ch in enumerate(results, start=1):
            if q.expected_keyword.lower() in ch.text.lower() and q.expected_page in ch.page_nums:
                matched_rank = rank
                break

        if matched_rank is not None:
            hits_at_k += 1
            mrr_sum += 1.0 / matched_rank
            if results[0].page_nums == (q.expected_page,) and q.expected_keyword.lower() in results[0].text.lower():
                citation_exact += 1

        if q.requires_intact_table:
            table_checks += 1
            if results and not results[0].table_broken and "Enterprise" in results[0].text and "Starter" in results[0].text:
                table_intact += 1

    n = max(1, len(queries))
    label = strategy_name or f"{type(chunker).__name__} ({retriever_cls.__name__})"
    return {
        "strategy": label,
        "top_k": top_k,
        "chunks": len(chunks),
        "recall_at_k": round(hits_at_k / n, 3),
        "mrr": round(mrr_sum / n, 3),
        "exact_page_citation": round(citation_exact / n, 3),
        "table_integrity": round(table_intact / max(1, table_checks), 3),
    }


def export_markdown_report(
    results: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    top_k: int | None = None,
) -> str:
    """Format benchmark result rows into a GitHub-Flavored Markdown comparison table."""
    rows: list[dict[str, Any]] = []
    if isinstance(results, Mapping):
        for name, metrics in results.items():
            row = dict(metrics)
            row.setdefault("strategy", name)
            rows.append(row)
    else:
        for item in results:
            rows.append(dict(item))

    resolved_k = top_k
    if resolved_k is None:
        resolved_k = int(rows[0].get("top_k", 2)) if rows else 2

    lines = [
        f"| Strategy | Chunks | Recall@{resolved_k} | MRR | Exact Page Citation | Table Integrity |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        strategy = str(row.get("strategy") or row.get("name") or "Unknown").replace("|", "\\|")
        chunks = int(row.get("chunks", 0))
        recall = float(row.get("recall_at_k", 0.0))
        mrr = float(row.get("mrr", 0.0))
        citation = float(row.get("exact_page_citation", 0.0))
        table_integrity = float(row.get("table_integrity", 0.0))
        lines.append(
            f"| {strategy} | {chunks} | {recall:.2f} | {mrr:.2f} | {citation:.2f} | {table_integrity:.2f} |"
        )
    return "\n".join(lines)
