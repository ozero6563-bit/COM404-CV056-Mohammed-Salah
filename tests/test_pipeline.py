"""Unit tests for AP evaluation, inverted-index cosine similarity, quantization, and RANSAC."""

from __future__ import annotations

import numpy as np

from src.evaluation import compute_ap
from src.index import InvertedIndex
from src.rerank import verify_pair_ransac
from src.vocabulary import fit_minibatch_kmeans, quantize_descriptors


def test_compute_ap_matches_oxford_protocol() -> None:
    pos = {"img_a", "img_b"}
    junk = {"img_junk"}

    # Perfect ranking ignoring junk in the middle
    ap_perfect = compute_ap(pos, junk, ["img_a", "img_junk", "img_b", "img_neg"])
    assert abs(ap_perfect - 1.0) < 1e-6

    # First hit at rank 1, miss at rank 2, second hit at rank 3
    # j=0: r=0.5, p=1.0 -> +0.5 * (1+1)/2 = 0.5
    # j=1: r=0.5, p=0.5 -> +0
    # j=2: r=1.0, p=2/3 -> +0.5 * (0.5 + 2/3)/2 = 7/24 = 0.2916667
    ap_mixed = compute_ap(pos, junk, ["img_a", "img_neg", "img_b"])
    assert abs(ap_mixed - (0.5 + 7.0 / 24.0)) < 1e-6


def test_inverted_index_exact_cosine_similarity() -> None:
    # 4 documents, vocabulary size 5
    doc_words = [
        np.array([0, 0, 1, 2], dtype=np.int32),
        np.array([1, 2, 3], dtype=np.int32),
        np.array([4, 4, 4], dtype=np.int32),
        np.array([], dtype=np.int32),
    ]
    flat_words = np.concatenate(doc_words)
    offsets = np.array([0, 4, 7, 10, 10], dtype=np.int64)
    index = InvertedIndex.build_from_flat_words(flat_words, offsets, vocab_size=5)

    # Dense reference matrix
    n_docs = 4
    vocab_size = 5
    dense = np.zeros((n_docs, vocab_size), dtype=np.float32)
    df = np.array([1, 2, 2, 1, 1], dtype=np.float32)
    idf = np.log(n_docs / df)
    for d, words in enumerate(doc_words):
        if len(words) == 0:
            continue
        u, c = np.unique(words, return_counts=True)
        vec = (c / float(len(words))) * idf[u]
        dense[d, u] = vec / np.linalg.norm(vec)

    query = np.array([0, 2, 2], dtype=np.int32)
    q_u, q_c = np.unique(query, return_counts=True)
    q_dense = np.zeros(vocab_size, dtype=np.float32)
    q_dense[q_u] = (q_c / float(len(query))) * idf[q_u]
    q_dense /= np.linalg.norm(q_dense)

    expected_scores = dense @ q_dense
    ranked_ids, ranked_scores = index.query(query)

    reconstructed = np.zeros(n_docs, dtype=np.float32)
    reconstructed[ranked_ids] = ranked_scores
    assert np.allclose(reconstructed, expected_scores, atol=1e-5)


def test_minibatch_kmeans_and_quantization() -> None:
    rng = np.random.default_rng(7)
    centers_true = rng.normal(0.0, 20.0, size=(6, 128)).astype(np.float32)
    samples = np.vstack([centers_true[i] + rng.normal(0.0, 0.5, size=(40, 128)) for i in range(6)]).astype(np.float32)
    learned = fit_minibatch_kmeans(samples, k=6, n_iters=60, batch_size=128, seed=7, verbose=False)
    words = quantize_descriptors(samples, learned, use_flann=False)
    # Each block of 40 samples should map consistently to the same cluster
    for i in range(6):
        block = words[i * 40 : (i + 1) * 40]
        assert len(np.unique(block)) == 1


def test_ransac_homography_inliers_synthetic() -> None:
    rng = np.random.default_rng(123)
    # Create 25 keypoints & descriptors with planar affine+translation shift
    q_kpts = rng.uniform(20.0, 300.0, size=(25, 2)).astype(np.float32)
    q_descs = rng.uniform(0.0, 255.0, size=(25, 128)).astype(np.float32)
    q_descs = (q_descs / np.linalg.norm(q_descs, axis=1, keepdims=True) * 512.0).astype(np.float32)

    # First 15 keypoints follow a clean similarity transform; 10 are outliers
    theta = 0.25
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    d_kpts = q_kpts.copy()
    d_kpts[:15] = (q_kpts[:15] @ rot.T) + np.array([35.0, -18.0], dtype=np.float32)
    d_kpts[15:] = rng.uniform(0.0, 400.0, size=(10, 2)).astype(np.float32)

    d_descs = q_descs.copy()
    d_descs[15:] = rng.uniform(0.0, 255.0, size=(10, 128)).astype(np.float32)

    inliers = verify_pair_ransac(q_kpts, q_descs, d_kpts, d_descs, ratio_thresh=0.75, ransac_thresh=3.0)
    assert inliers >= 12
