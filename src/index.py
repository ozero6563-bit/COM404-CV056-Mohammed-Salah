"""TF-IDF visual word weighting, inverted index, and cosine similarity search."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np


class InvertedIndex:
    """TF-IDF weighted inverted index supporting exact L2-normalized cosine similarity."""

    def __init__(self, vocab_size: int, num_docs: int) -> None:
        self.vocab_size = int(vocab_size)
        self.num_docs = int(num_docs)
        self.idf = np.zeros(self.vocab_size, dtype=np.float32)
        self.postings_doc_ids: List[np.ndarray] = [
            np.zeros(0, dtype=np.int32) for _ in range(self.vocab_size)
        ]
        self.postings_weights: List[np.ndarray] = [
            np.zeros(0, dtype=np.float32) for _ in range(self.vocab_size)
        ]
        self.doc_norms = np.zeros(self.num_docs, dtype=np.float32)
        self.total_postings = 0

    @classmethod
    def build_from_flat_words(
        cls,
        flat_words: np.ndarray,
        offsets: np.ndarray,
        vocab_size: int,
    ) -> "InvertedIndex":
        """Build an L2-normalized TF-IDF inverted index from flat word IDs and doc offsets."""
        num_docs = len(offsets) - 1
        index = cls(vocab_size=vocab_size, num_docs=num_docs)

        # First pass: term frequencies per doc and document frequencies per word
        doc_words: List[np.ndarray] = []
        doc_tfs: List[np.ndarray] = []
        df = np.zeros(vocab_size, dtype=np.int32)

        for doc_id in range(num_docs):
            s = int(offsets[doc_id])
            e = int(offsets[doc_id + 1])
            w_arr = flat_words[s:e]
            if len(w_arr) == 0:
                doc_words.append(np.zeros(0, dtype=np.int32))
                doc_tfs.append(np.zeros(0, dtype=np.float32))
                continue
            unique_w, counts = np.unique(w_arr, return_counts=True)
            df[unique_w] += 1
            tf = counts.astype(np.float32) / float(len(w_arr))
            doc_words.append(unique_w.astype(np.int32))
            doc_tfs.append(tf)

        # Standard IDF: log(N / df_w) for words present in at least 1 doc
        nonzero = df > 0
        index.idf[nonzero] = np.log(float(num_docs) / df[nonzero].astype(np.float32))

        # Second pass: compute L2-normalized TF-IDF weights and populate posting lists
        posting_docs_acc: List[List[int]] = [[] for _ in range(vocab_size)]
        posting_w_acc: List[List[float]] = [[] for _ in range(vocab_size)]

        for doc_id in range(num_docs):
            u_w = doc_words[doc_id]
            if len(u_w) == 0:
                continue
            weights = doc_tfs[doc_id] * index.idf[u_w]
            norm = float(np.linalg.norm(weights))
            index.doc_norms[doc_id] = norm
            if norm > 0.0:
                weights = weights / norm
            for w_id, w_val in zip(u_w.tolist(), weights.tolist()):
                if w_val > 0.0:
                    posting_docs_acc[w_id].append(doc_id)
                    posting_w_acc[w_id].append(w_val)

        total_postings = 0
        for w_id in range(vocab_size):
            if posting_docs_acc[w_id]:
                d_arr = np.asarray(posting_docs_acc[w_id], dtype=np.int32)
                w_arr = np.asarray(posting_w_acc[w_id], dtype=np.float32)
                index.postings_doc_ids[w_id] = d_arr
                index.postings_weights[w_id] = w_arr
                total_postings += len(d_arr)

        index.total_postings = total_postings
        return index

    def encode_query(self, query_words: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (unique_word_ids, L2_normalized_tfidf_weights) for a query."""
        if len(query_words) == 0:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
        unique_w, counts = np.unique(query_words, return_counts=True)
        tf = counts.astype(np.float32) / float(len(query_words))
        weights = tf * self.idf[unique_w]
        norm = float(np.linalg.norm(weights))
        if norm > 0.0:
            weights = weights / norm
        nonzero = weights > 0.0
        return unique_w[nonzero].astype(np.int32), weights[nonzero].astype(np.float32)

    def query(self, query_words: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Score all database images via inverted-index cosine similarity.

        Returns:
            (sorted_doc_ids [num_docs], sorted_scores [num_docs]) descending by score.
        """
        q_words, q_weights = self.encode_query(query_words)
        scores = np.zeros(self.num_docs, dtype=np.float32)

        for w_id, q_val in zip(q_words.tolist(), q_weights.tolist()):
            d_ids = self.postings_doc_ids[w_id]
            if len(d_ids) > 0:
                scores[d_ids] += q_val * self.postings_weights[w_id]

        order = np.argsort(-scores, kind="mergesort")
        return order.astype(np.int32), scores[order]

    def stats(self) -> Dict[str, float]:
        """Return summary statistics on index sparsity and posting lists."""
        lengths = np.asarray([len(arr) for arr in self.postings_doc_ids], dtype=np.int32)
        active_words = int(np.sum(lengths > 0))
        density = float(self.total_postings) / float(max(1, self.vocab_size * self.num_docs))
        return {
            "vocab_size": float(self.vocab_size),
            "num_docs": float(self.num_docs),
            "active_words": float(active_words),
            "total_postings": float(self.total_postings),
            "mean_posting_len": float(np.mean(lengths)) if len(lengths) else 0.0,
            "max_posting_len": float(np.max(lengths)) if len(lengths) else 0.0,
            "matrix_density": density,
        }
