"""End-to-end Oxford 5k Visual Vocabulary Landmark Retrieval Pipeline (CV-056)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.dataset import OxfordQuery, discover_images, ensure_dataset, load_queries
from src.evaluation import compute_ap, evaluate_rankings
from src.features import (
    FeatureStore,
    QueryFeatures,
    build_or_load_feature_store,
    extract_or_load_query_features,
)
from src.index import InvertedIndex
from src.rerank import rerank_top_m_ransac
from src.vocabulary import build_or_load_vocabulary_and_words, quantize_descriptors
from src.visualize import (
    plot_per_landmark_rerank,
    plot_top5_queries,
    plot_vocab_size_effect,
)

DEFAULT_K_VALUES = [250, 500, 1000, 2000, 5000, 10000, 20000]
DEFAULT_DEMO_QUERIES = ["all_souls_1", "christ_church_1", "radcliffe_camera_1"]


def evaluate_vocabulary_size(
    k: int,
    store: FeatureStore,
    queries: Sequence[OxfordQuery],
    query_feats: Dict[str, QueryFeatures],
    cache_dir: Path,
    top_m: int = 100,
    ratio_thresh: float = 0.78,
    ransac_thresh: float = 6.0,
    min_inliers: int = 6,
    ransac_model: str = "homography",
    sample_per_image: int = 120,
    n_iters: int = 120,
    seed: int = 42,
) -> Dict[str, object]:
    """Build vocabulary K, inverted index, evaluate BoW cosine mAP and RANSAC re-ranked mAP."""
    t0 = time.perf_counter()
    centers, flat_words = build_or_load_vocabulary_and_words(
        store=store,
        k=k,
        cache_dir=cache_dir,
        sample_per_image=sample_per_image,
        n_iters=n_iters,
        seed=seed,
    )
    vocab_time_s = time.perf_counter() - t0

    t_idx = time.perf_counter()
    index = InvertedIndex.build_from_flat_words(
        flat_words=flat_words,
        offsets=store.offsets,
        vocab_size=k,
    )
    index_time_s = time.perf_counter() - t_idx

    rankings_before: Dict[str, List[str]] = {}
    rankings_after: Dict[str, List[str]] = {}
    raw_before: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    raw_after: Dict[str, Tuple[np.ndarray, np.ndarray, Dict[int, int]]] = {}

    bow_query_times_ms: List[float] = []
    rerank_times_ms: List[float] = []

    use_flann_q = False  # Query ROI typically has <3,000 features; exact L2 is <2 ms

    for q in queries:
        qf = query_feats[q.query_id]
        t_q0 = time.perf_counter()
        q_words = quantize_descriptors(qf.descriptors, centers, use_flann=use_flann_q)
        ranked_ids, ranked_scores = index.query(q_words)
        bow_query_times_ms.append((time.perf_counter() - t_q0) * 1000.0)

        rankings_before[q.query_id] = [store.image_names[int(doc_id)] for doc_id in ranked_ids]
        raw_before[q.query_id] = (ranked_ids, ranked_scores)

        t_r0 = time.perf_counter()
        rr = rerank_top_m_ransac(
            q_kpts=qf.keypoints,
            q_descs=qf.descriptors,
            ranked_doc_ids=ranked_ids,
            ranked_scores=ranked_scores,
            store=store,
            top_m=top_m,
            ratio_thresh=ratio_thresh,
            ransac_thresh=ransac_thresh,
            min_inliers=min_inliers,
            model=ransac_model,
        )
        rerank_times_ms.append((time.perf_counter() - t_r0) * 1000.0)

        rankings_after[q.query_id] = [
            store.image_names[int(doc_id)] for doc_id in rr.ranked_doc_ids
        ]
        raw_after[q.query_id] = (rr.ranked_doc_ids, rr.rerank_scores, rr.inlier_counts)

    eval_before = evaluate_rankings(queries, rankings_before)
    eval_after = evaluate_rankings(queries, rankings_after)
    idx_stats = index.stats()

    return {
        "k": k,
        "mAP_before": eval_before["mAP"],
        "mAP_after": eval_after["mAP"],
        "mAP_gain": float(eval_after["mAP"]) - float(eval_before["mAP"]),
        "eval_before": eval_before,
        "eval_after": eval_after,
        "raw_before": raw_before,
        "raw_after": raw_after,
        "vocab_time_s": vocab_time_s,
        "index_time_s": index_time_s,
        "mean_query_ms": float(np.mean(bow_query_times_ms)),
        "mean_rerank_ms": float(np.mean(rerank_times_ms)),
        **idx_stats,
    }


def select_three_queries(
    queries: Sequence[OxfordQuery],
    eval_before: Dict[str, object],
    eval_after: Dict[str, object],
) -> List[OxfordQuery]:
    """Select three diverse landmark queries (prioritizing clear default landmarks)."""
    q_by_id = {q.query_id: q for q in queries}
    ap_b: Dict[str, float] = eval_before["per_query_ap"]  # type: ignore[assignment]
    ap_a: Dict[str, float] = eval_after["per_query_ap"]  # type: ignore[assignment]

    # Pick the best representative query from 3 distinct prominent landmarks where RANSAC helps or preserves quality
    selected: List[OxfordQuery] = []
    used_landmarks = set()

    # First, look for strong positive-gain queries on distinct landmarks
    gains = sorted(
        queries,
        key=lambda q: (ap_a[q.query_id] - ap_b[q.query_id], ap_a[q.query_id]),
        reverse=True,
    )
    for q in gains:
        if q.landmark not in used_landmarks and ap_a[q.query_id] > 0.35:
            selected.append(q)
            used_landmarks.add(q.landmark)
        if len(selected) == 2:
            break

    # Add a third iconic landmark (e.g. radcliffe_camera or christ_church) if not yet included
    for preferred_id in DEFAULT_DEMO_QUERIES:
        if preferred_id in q_by_id:
            cand = q_by_id[preferred_id]
            if cand.landmark not in used_landmarks:
                selected.append(cand)
                used_landmarks.add(cand.landmark)
                break

    for q in queries:
        if len(selected) >= 3:
            break
        if q.landmark not in used_landmarks:
            selected.append(q)
            used_landmarks.add(q.landmark)

    return selected[:3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Oxford 5k Visual Vocabulary Landmark Retrieval")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-features", type=int, default=2500)
    parser.add_argument(
        "--vocab-sizes",
        type=int,
        nargs="+",
        default=DEFAULT_K_VALUES,
        help="List of K vocabulary sizes to evaluate.",
    )
    parser.add_argument("--top-m", type=int, default=100, help="Candidates to re-rank with RANSAC.")
    parser.add_argument("--ratio-thresh", type=float, default=0.78)
    parser.add_argument("--ransac-thresh", type=float, default=6.0)
    parser.add_argument("--min-inliers", type=int, default=6)
    parser.add_argument(
        "--ransac-model",
        type=str,
        choices=["homography", "affine"],
        default="homography",
    )
    parser.add_argument("--sample-per-image", type=int, default=120)
    parser.add_argument("--kmeans-iters", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extract-only", action="store_true", help="Only extract/cache SIFT features and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir: Path = args.data_dir
    results_dir: Path = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = data_dir / "cache"

    print("[1/5] Ensuring Oxford 5k dataset and 55 ground-truth queries...")
    images_dir, gt_dir = ensure_dataset(data_dir)
    image_map = discover_images(images_dir)
    queries = load_queries(gt_dir, available_images=set(image_map.keys()))
    print(f"Loaded {len(image_map)} database images and {len(queries)} queries across 11 landmarks.")

    print("[2/5] Extracting/loading database & query SIFT features...")
    t_feat = time.perf_counter()
    store = build_or_load_feature_store(
        image_map=image_map,
        cache_dir=cache_dir / f"sift_max{args.max_features}",
        max_features=args.max_features,
    )
    query_feats = extract_or_load_query_features(
        queries=queries,
        image_map=image_map,
        cache_path=cache_dir / "query_roi_sift.npz",
    )
    feat_time_s = time.perf_counter() - t_feat
    print(
        f"Feature store ready: {store.total_features:,} descriptors "
        f"(mean {store.meta['mean_features_per_image']:.1f}/img) in {feat_time_s:.1f}s."
    )
    q_counts = [len(query_feats[q.query_id].descriptors) for q in queries]
    print(
        f"Query ROI features: min={min(q_counts)}, median={sorted(q_counts)[len(q_counts)//2]}, max={max(q_counts)}"
    )
    if args.extract_only:
        return

    print("[3/5] Evaluating vocabulary sizes, TF-IDF inverted index, and RANSAC re-ranking...")
    all_runs: List[Dict[str, object]] = []
    for k in sorted(args.vocab_sizes):
        print(f"\n--- Running K = {k:,} ---")
        res = evaluate_vocabulary_size(
            k=k,
            store=store,
            queries=queries,
            query_feats=query_feats,
            cache_dir=cache_dir / f"vocab_sift_max{args.max_features}",
            top_m=args.top_m,
            ratio_thresh=args.ratio_thresh,
            ransac_thresh=args.ransac_thresh,
            min_inliers=args.min_inliers,
            ransac_model=args.ransac_model,
            sample_per_image=args.sample_per_image,
            n_iters=args.kmeans_iters,
            seed=args.seed,
        )
        all_runs.append(res)
        print(
            f"K={k:,} | mAP before RANSAC = {res['mAP_before'] * 100:.2f}% | "
            f"mAP after RANSAC = {res['mAP_after'] * 100:.2f}% | "
            f"gain = {res['mAP_gain'] * 100:+.2f}% | "
            f"BoW query = {res['mean_query_ms']:.2f} ms | "
            f"RANSAC = {res['mean_rerank_ms']:.1f} ms"
        )

    # Identify best vocabulary by mAP after RANSAC (and report best before RANSAC too)
    best_run = max(all_runs, key=lambda r: float(r["mAP_after"]))
    best_k = int(best_run["k"])
    print(
        f"\n[4/5] Best configuration: K={best_k:,} | "
        f"mAP before={best_run['mAP_before'] * 100:.2f}% -> "
        f"mAP after={best_run['mAP_after'] * 100:.2f}%"
    )

    # Save vocabulary comparison CSV
    vocab_rows = [
        {
            "k": int(r["k"]),
            "mAP_before": float(r["mAP_before"]),
            "mAP_after": float(r["mAP_after"]),
            "mAP_gain": float(r["mAP_gain"]),
            "active_words": int(r["active_words"]),
            "total_postings": int(r["total_postings"]),
            "mean_posting_len": float(r["mean_posting_len"]),
            "matrix_density": float(r["matrix_density"]),
            "mean_query_ms": float(r["mean_query_ms"]),
            "mean_rerank_ms": float(r["mean_rerank_ms"]),
            "vocab_time_s": float(r["vocab_time_s"]),
            "index_time_s": float(r["index_time_s"]),
        }
        for r in all_runs
    ]
    pd.DataFrame(vocab_rows).to_csv(results_dir / "vocab_comparison.csv", index=False)

    # Save per-landmark & per-query results for best K
    eval_b: Dict[str, object] = best_run["eval_before"]  # type: ignore[assignment]
    eval_a: Dict[str, object] = best_run["eval_after"]  # type: ignore[assignment]
    lm_b: Dict[str, float] = eval_b["per_landmark_mAP"]  # type: ignore[assignment]
    lm_a: Dict[str, float] = eval_a["per_landmark_mAP"]  # type: ignore[assignment]
    q_b: Dict[str, float] = eval_b["per_query_ap"]  # type: ignore[assignment]
    q_a: Dict[str, float] = eval_a["per_query_ap"]  # type: ignore[assignment]

    lm_rows = [
        {
            "landmark": lm,
            "mAP_before": lm_b[lm],
            "mAP_after": lm_a[lm],
            "gain": lm_a[lm] - lm_b[lm],
        }
        for lm in sorted(lm_b.keys())
    ]
    pd.DataFrame(lm_rows).to_csv(results_dir / "per_landmark_results.csv", index=False)

    q_rows = [
        {
            "query_id": q.query_id,
            "landmark": q.landmark,
            "query_image": q.image_name,
            "num_query_kpts": len(query_feats[q.query_id].descriptors),
            "num_positives": len(q.positives),
            "ap_before": q_b[q.query_id],
            "ap_after": q_a[q.query_id],
            "gain": q_a[q.query_id] - q_b[q.query_id],
        }
        for q in queries
    ]
    pd.DataFrame(q_rows).to_csv(results_dir / "per_query_results.csv", index=False)

    # Select three queries and save Top-5 table + visualization
    selected_queries = select_three_queries(queries, eval_b, eval_a)
    raw_b: Dict[str, Tuple[np.ndarray, np.ndarray]] = best_run["raw_before"]  # type: ignore[assignment]
    raw_a: Dict[str, Tuple[np.ndarray, np.ndarray, Dict[int, int]]] = best_run["raw_after"]  # type: ignore[assignment]

    top5_rows = []
    before_viz = {}
    after_viz = {}
    for q in selected_queries:
        r_ids_b, sc_b = raw_b[q.query_id]
        r_ids_a, sc_a, inl_a = raw_a[q.query_id]
        before_viz[q.query_id] = (r_ids_b, sc_b, q_b[q.query_id])
        after_viz[q.query_id] = (r_ids_a, sc_a, inl_a, q_a[q.query_id])

        for rank in range(5):
            doc_b = int(r_ids_b[rank])
            img_b = store.image_names[doc_b]
            doc_a = int(r_ids_a[rank])
            img_a = store.image_names[doc_a]
            top5_rows.append(
                {
                    "query_id": q.query_id,
                    "rank": rank + 1,
                    "before_image": img_b,
                    "before_label": q.label_for(img_b),
                    "before_cosine": float(sc_b[rank]),
                    "after_image": img_a,
                    "after_label": q.label_for(img_a),
                    "after_inliers": int(inl_a.get(doc_a, 0)),
                }
            )
    pd.DataFrame(top5_rows).to_csv(results_dir / "top5_three_queries.csv", index=False)

    print("[5/5] Generating figures and metrics summary...")
    plot_vocab_size_effect(vocab_rows, results_dir / "vocab_size_effect.png")
    plot_per_landmark_rerank(
        per_landmark_before=lm_b,
        per_landmark_after=lm_a,
        overall_before=float(best_run["mAP_before"]),
        overall_after=float(best_run["mAP_after"]),
        vocab_k=best_k,
        output_path=results_dir / "per_landmark_rerank.png",
    )
    plot_top5_queries(
        selected_queries=selected_queries,
        image_map=image_map,
        image_names=store.image_names,
        before_results=before_viz,
        after_results=after_viz,
        output_path=results_dir / "top5_queries.png",
    )

    summary = {
        "dataset": "Oxford Buildings (5k)",
        "num_images": len(image_map),
        "num_queries": len(queries),
        "total_sift_descriptors": int(store.total_features),
        "mean_descriptors_per_image": float(store.meta["mean_features_per_image"]),
        "max_features_per_image": int(args.max_features),
        "ransac_config": {
            "top_m": args.top_m,
            "ratio_thresh": args.ratio_thresh,
            "ransac_thresh": args.ransac_thresh,
            "min_inliers": args.min_inliers,
            "model": args.ransac_model,
        },
        "best_k": best_k,
        "best_mAP_before_reranking": float(best_run["mAP_before"]),
        "best_mAP_after_reranking": float(best_run["mAP_after"]),
        "best_mAP_gain": float(best_run["mAP_gain"]),
        "selected_demo_queries": [q.query_id for q in selected_queries],
        "vocab_sweep": vocab_rows,
        "per_landmark_best_k": lm_rows,
    }
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"All outputs written to {results_dir.resolve()}")


if __name__ == "__main__":
    main()
