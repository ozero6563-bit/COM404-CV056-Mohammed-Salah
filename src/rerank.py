"""Spatial verification and RANSAC re-ranking of top-M retrieved candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .features import FeatureStore


@dataclass
class RerankResult:
    """Re-ranked candidate order and per-candidate RANSAC diagnostics."""

    ranked_doc_ids: np.ndarray
    rerank_scores: np.ndarray
    inlier_counts: Dict[int, int]  # doc_id -> RANSAC inlier count for verified top-M


def verify_pair_ransac(
    q_kpts: np.ndarray,
    q_descs: np.ndarray,
    d_kpts: np.ndarray,
    d_descs: np.ndarray,
    ratio_thresh: float = 0.78,
    ransac_thresh: float = 6.0,
    model: str = "homography",
) -> int:
    """Match SIFT descriptors with Lowe's ratio test and count geometric RANSAC inliers."""
    if len(q_descs) < 4 or len(d_descs) < 4:
        return 0

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    q_f32 = np.ascontiguousarray(q_descs, dtype=np.float32)
    d_f32 = np.ascontiguousarray(d_descs, dtype=np.float32)

    raw_matches = matcher.knnMatch(q_f32, d_f32, k=2)
    src_pts: List[np.ndarray] = []
    dst_pts: List[np.ndarray] = []

    for pair in raw_matches:
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if m.distance < ratio_thresh * n.distance:
            src_pts.append(q_kpts[m.queryIdx])
            dst_pts.append(d_kpts[m.trainIdx])

    min_pts = 4 if model == "homography" else 3
    if len(src_pts) < min_pts:
        return 0

    pts_q = np.asarray(src_pts, dtype=np.float32).reshape(-1, 1, 2)
    pts_d = np.asarray(dst_pts, dtype=np.float32).reshape(-1, 1, 2)

    if model == "homography":
        H, mask = cv2.findHomography(
            pts_q,
            pts_d,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_thresh,
            maxIters=2000,
            confidence=0.995,
        )
        if H is None or mask is None:
            return 0
        # Reject degenerate homographies with extreme determinant collapse/inversion
        det = float(np.linalg.det(H[:2, :2]))
        if not np.isfinite(det) or det <= 1e-4 or det >= 1e4:
            return 0
        return int(mask.ravel().sum())

    if model == "affine":
        M, mask = cv2.estimateAffine2D(
            pts_q,
            pts_d,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_thresh,
            maxIters=2000,
            confidence=0.995,
        )
        if M is None or mask is None:
            return 0
        return int(mask.ravel().sum())

    raise ValueError(f"Unsupported geometric model: {model}")


def rerank_top_m_ransac(
    q_kpts: np.ndarray,
    q_descs: np.ndarray,
    ranked_doc_ids: np.ndarray,
    ranked_scores: np.ndarray,
    store: FeatureStore,
    top_m: int = 100,
    ratio_thresh: float = 0.78,
    ransac_thresh: float = 6.0,
    min_inliers: int = 6,
    model: str = "homography",
) -> RerankResult:
    """Spatially re-rank the top-M candidates using RANSAC geometric verification."""
    m = min(top_m, len(ranked_doc_ids))
    top_ids = ranked_doc_ids[:m]
    top_cos = ranked_scores[:m]

    inlier_counts: Dict[int, int] = {}
    new_top_scores = np.empty(m, dtype=np.float64)

    for idx in range(m):
        doc_id = int(top_ids[idx])
        cos_sim = float(top_cos[idx])
        d_kpts, d_descs = store.get_image_features(doc_id)
        inliers = verify_pair_ransac(
            q_kpts=q_kpts,
            q_descs=q_descs,
            d_kpts=d_kpts,
            d_descs=d_descs,
            ratio_thresh=ratio_thresh,
            ransac_thresh=ransac_thresh,
            model=model,
        )
        inlier_counts[doc_id] = inliers
        verified_inliers = float(inliers) if inliers >= min_inliers else 0.0
        new_top_scores[idx] = verified_inliers + cos_sim

    # Stable sort of top-M descending by (verified_inliers + cosine_sim)
    top_order = np.argsort(-new_top_scores, kind="mergesort")
    reranked_ids = ranked_doc_ids.copy()
    reranked_scores = ranked_scores.astype(np.float64).copy()

    reranked_ids[:m] = top_ids[top_order]
    reranked_scores[:m] = new_top_scores[top_order]

    return RerankResult(
        ranked_doc_ids=reranked_ids,
        rerank_scores=reranked_scores,
        inlier_counts=inlier_counts,
    )
