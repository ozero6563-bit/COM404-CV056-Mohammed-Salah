"""K-means visual vocabulary learning and fast descriptor quantization."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from .features import FeatureStore


def _exact_nearest_centroids(
    x: np.ndarray,
    centers: np.ndarray,
    center_norms: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact nearest centroid IDs and squared L2 distances using BLAS sgemm."""
    if center_norms is None:
        center_norms = np.einsum("ij,ij->i", centers, centers)
    x_norms = np.einsum("ij,ij->i", x, x)[:, None]
    dists_sq = x_norms + center_norms[None, :] - 2.0 * (x @ centers.T)
    np.maximum(dists_sq, 0.0, out=dists_sq)
    assign = np.argmin(dists_sq, axis=1).astype(np.int32)
    min_dists = dists_sq[np.arange(len(x)), assign]
    return assign, min_dists


def _kmeans_pp_init(samples: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Initialize K centroids using k-means++ on a representative subset."""
    n = len(samples)
    if n <= k:
        idx = rng.choice(n, size=k, replace=True)
        return samples[idx].copy()

    pool_size = min(n, max(20000, 4 * k))
    if pool_size < n:
        pool_idx = rng.choice(n, size=pool_size, replace=False)
        pool = samples[pool_idx]
    else:
        pool = samples

    pool_n = len(pool)
    centers = np.empty((k, pool.shape[1]), dtype=np.float32)
    first = int(rng.integers(0, pool_n))
    centers[0] = pool[first]

    pool_norms = np.einsum("ij,ij->i", pool, pool)
    min_dist_sq = np.full(pool_n, np.inf, dtype=np.float32)

    for i in range(1, k):
        c = centers[i - 1]
        c_norm = float(np.dot(c, c))
        d_sq = pool_norms + c_norm - 2.0 * (pool @ c)
        np.maximum(d_sq, 0.0, out=d_sq)
        np.minimum(min_dist_sq, d_sq, out=min_dist_sq)

        total = float(min_dist_sq.sum())
        if total <= 0.0 or not np.isfinite(total):
            next_idx = int(rng.integers(0, pool_n))
        else:
            probs = min_dist_sq / total
            next_idx = int(rng.choice(pool_n, p=probs))
        centers[i] = pool[next_idx]

    return centers


def fit_minibatch_kmeans(
    descriptors: np.ndarray,
    k: int,
    n_iters: int = 120,
    batch_size: int | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> np.ndarray:
    """Train a K-word visual vocabulary via vectorized MiniBatch K-Means."""
    rng = np.random.default_rng(seed)
    x = np.ascontiguousarray(descriptors, dtype=np.float32)
    n = len(x)

    if batch_size is None:
        batch_size = min(n, max(4096, min(32768, 4 * k)))

    centers = _kmeans_pp_init(x, k, rng)
    counts = np.zeros(k, dtype=np.float64)

    iterator = range(n_iters)
    if verbose:
        iterator = tqdm(iterator, desc=f"MiniBatch K-Means (K={k})")

    for it in iterator:
        batch_idx = rng.integers(0, n, size=batch_size)
        batch = x[batch_idx]
        center_norms = np.einsum("ij,ij->i", centers, centers)
        assign, min_dists = _exact_nearest_centroids(batch, centers, center_norms)

        # Accumulate batch assignments per cluster
        unique_ids, inverse, cluster_sizes = np.unique(
            assign, return_inverse=True, return_counts=True
        )
        batch_sums = np.zeros((len(unique_ids), batch.shape[1]), dtype=np.float64)
        np.add.at(batch_sums, inverse, batch)

        for idx_u, cid in enumerate(unique_ids):
            c_size = float(cluster_sizes[idx_u])
            counts[cid] += c_size
            eta = c_size / counts[cid]
            batch_mean = (batch_sums[idx_u] / c_size).astype(np.float32)
            centers[cid] = (1.0 - eta) * centers[cid] + eta * batch_mean

        # Re-seed dead clusters early so all visual words remain active
        if it < max(10, n_iters // 3):
            dead = np.flatnonzero(counts == 0)
            if len(dead) > 0:
                worst_order = np.argsort(min_dists)[::-1]
                n_reseed = min(len(dead), len(worst_order))
                centers[dead[:n_reseed]] = batch[worst_order[:n_reseed]]
                counts[dead[:n_reseed]] = 1.0

    return centers


def quantize_descriptors(
    descriptors: np.ndarray,
    centers: np.ndarray,
    chunk_size: int = 16384,
    use_flann: bool | None = None,
) -> np.ndarray:
    """Assign each descriptor row to its nearest visual word index [0, K-1]."""
    if len(descriptors) == 0:
        return np.zeros(0, dtype=np.int32)

    x = np.ascontiguousarray(descriptors, dtype=np.float32)
    c = np.ascontiguousarray(centers, dtype=np.float32)
    k = len(c)

    if use_flann is None:
        use_flann = k >= 10000 and len(x) >= 50000

    if use_flann:
        index_params = dict(algorithm=1, trees=4)  # FLANN_INDEX_KDTREE = 1
        search_params = dict(checks=64)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        flann.add([c])
        flann.train()

        word_ids = np.empty(len(x), dtype=np.int32)
        for start in range(0, len(x), chunk_size):
            end = min(start + chunk_size, len(x))
            matches = flann.match(x[start:end])
            word_ids[start:end] = [m.trainIdx for m in matches]
        return word_ids

    center_norms = np.einsum("ij,ij->i", c, c)
    word_ids = np.empty(len(x), dtype=np.int32)
    for start in range(0, len(x), chunk_size):
        end = min(start + chunk_size, len(x))
        assign, _ = _exact_nearest_centroids(x[start:end], c, center_norms)
        word_ids[start:end] = assign
    return word_ids


def build_or_load_vocabulary_and_words(
    store: FeatureStore,
    k: int,
    cache_dir: Path,
    sample_per_image: int = 120,
    n_iters: int = 120,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train or load a K-word vocabulary and quantize all database descriptors.

    Returns:
        (centers [K, 128] float32, flat_word_ids [total_features] int32)
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    centers_path = cache_dir / f"vocab_k{k}.npy"
    words_path = cache_dir / f"words_k{k}.npy"

    if centers_path.exists() and words_path.exists():
        centers = np.load(centers_path)
        words = np.load(words_path)
        if len(centers) == k and len(words) == store.total_features:
            return centers, words

    samples = store.sample_descriptors(max_per_image=sample_per_image, seed=seed)
    centers = fit_minibatch_kmeans(samples, k=k, n_iters=n_iters, seed=seed, verbose=True)

    total = store.total_features
    words = np.empty(total, dtype=np.int32)
    chunk_size = 65536
    use_flann = k >= 10000

    if use_flann:
        index_params = dict(algorithm=1, trees=4)
        search_params = dict(checks=64)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        flann.add([np.ascontiguousarray(centers, dtype=np.float32)])
        flann.train()

        for start in tqdm(range(0, total, chunk_size), desc=f"Quantizing K={k} (FLANN)"):
            end = min(start + chunk_size, total)
            chunk = store.get_descriptors_slice(start, end)
            matches = flann.match(chunk)
            words[start:end] = [m.trainIdx for m in matches]
    else:
        center_norms = np.einsum("ij,ij->i", centers, centers)
        for start in tqdm(range(0, total, chunk_size), desc=f"Quantizing K={k} (exact)"):
            end = min(start + chunk_size, total)
            chunk = store.get_descriptors_slice(start, end)
            assign, _ = _exact_nearest_centroids(chunk, centers, center_norms)
            words[start:end] = assign

    np.save(centers_path, centers)
    np.save(words_path, words)
    return centers, words
