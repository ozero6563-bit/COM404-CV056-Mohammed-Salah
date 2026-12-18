"""Average Precision (AP) and Mean Average Precision (mAP) evaluation matching compute_ap.cpp."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Set

import numpy as np

from .dataset import OxfordQuery


def compute_ap(pos_set: Set[str], junk_set: Set[str], ranked_list: Sequence[str]) -> float:
    """Compute trapezoidal Average Precision following Oxford's official compute_ap.cpp."""
    if not pos_set:
        return 0.0

    old_recall = 0.0
    old_precision = 1.0
    ap = 0.0
    intersect_size = 0
    j = 0
    num_pos = float(len(pos_set))

    for image_name in ranked_list:
        if image_name in junk_set:
            continue
        if image_name in pos_set:
            intersect_size += 1

        recall = intersect_size / num_pos
        precision = intersect_size / float(j + 1)
        ap += (recall - old_recall) * ((old_precision + precision) / 2.0)

        old_recall = recall
        old_precision = precision
        j += 1

    return float(ap)


def evaluate_rankings(
    queries: Sequence[OxfordQuery],
    rankings: Dict[str, Sequence[str]],
) -> Dict[str, object]:
    """Evaluate all 55 queries and summarize overall mAP, per-landmark mAP, and per-query AP."""
    per_query_ap: Dict[str, float] = {}
    landmark_aps: Dict[str, List[float]] = defaultdict(list)

    for q in queries:
        ranked_list = rankings[q.query_id]
        ap = compute_ap(q.positives, q.junk, ranked_list)
        per_query_ap[q.query_id] = ap
        landmark_aps[q.landmark].append(ap)

    per_landmark_map = {
        landmark: float(np.mean(aps)) for landmark, aps in sorted(landmark_aps.items())
    }
    mean_ap = float(np.mean(list(per_query_ap.values()))) if per_query_ap else 0.0

    return {
        "mAP": mean_ap,
        "per_landmark_mAP": per_landmark_map,
        "per_query_ap": per_query_ap,
        "num_queries": len(queries),
    }
