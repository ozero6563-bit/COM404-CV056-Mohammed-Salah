"""Publication-quality visualizations for Oxford 5k retrieval experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from .dataset import OxfordQuery

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)


LABEL_COLORS = {
    "Good": "#16a34a",
    "OK": "#0284c7",
    "Junk": "#64748b",
    "Bad": "#dc2626",
}


def plot_vocab_size_effect(
    vocab_results: Sequence[Mapping[str, float]],
    output_path: Path,
) -> None:
    """Plot mAP and index sparsity/query latency across vocabulary sizes K."""
    ks = [int(r["k"]) for r in vocab_results]
    map_bow = [float(r["mAP_before"]) * 100.0 for r in vocab_results]
    has_rerank = all("mAP_after" in r and r["mAP_after"] is not None for r in vocab_results)
    map_ransac = (
        [float(r["mAP_after"]) * 100.0 for r in vocab_results] if has_rerank else None
    )
    mean_postings = [float(r["mean_posting_len"]) for r in vocab_results]
    query_ms = [float(r["mean_query_ms"]) for r in vocab_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax1.plot(
        ks,
        map_bow,
        marker="o",
        linewidth=2.4,
        markersize=7,
        color="#1d4ed8",
        label="TF-IDF + Cosine (Before Re-ranking)",
    )
    if map_ransac is not None:
        ax1.plot(
            ks,
            map_ransac,
            marker="s",
            linewidth=2.4,
            markersize=7,
            color="#0f766e",
            label="+ RANSAC Spatial Re-ranking",
        )

    for x, y in zip(ks, map_bow):
        ax1.annotate(
            f"{y:.1f}%",
            (x, y),
            textcoords="offset points",
            xytext=(0, -14 if map_ransac else 8),
            ha="center",
            fontsize=8.5,
            color="#1e3a8a",
        )
    if map_ransac is not None:
        for x, y in zip(ks, map_ransac):
            ax1.annotate(
                f"{y:.1f}%",
                (x, y),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.5,
                color="#115e59",
            )

    ax1.set_xscale("log")
    ax1.set_xticks(ks)
    ax1.set_xticklabels([f"{k:,}" for k in ks], rotation=25)
    ax1.set_xlabel("Vocabulary Size (K visual words, log scale)", fontsize=10.5)
    ax1.set_ylabel("Mean Average Precision (mAP %)", fontsize=10.5)
    ax1.set_title("Effect of Visual Vocabulary Size on Retrieval mAP", fontsize=11.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9)

    color_left = "#7c3aed"
    color_right = "#ea580c"
    ax2.plot(
        ks,
        mean_postings,
        marker="^",
        linewidth=2.2,
        color=color_left,
        label="Mean Posting List Length",
    )
    ax2.set_xscale("log")
    ax2.set_xticks(ks)
    ax2.set_xticklabels([f"{k:,}" for k in ks], rotation=25)
    ax2.set_xlabel("Vocabulary Size (K visual words, log scale)", fontsize=10.5)
    ax2.set_ylabel("Mean Posting List Length (docs / word)", fontsize=10.5, color=color_left)
    ax2.tick_params(axis="y", labelcolor=color_left)
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(
        ks,
        query_ms,
        marker="D",
        linestyle="--",
        linewidth=2.0,
        color=color_right,
        label="Inverted-Index Query Time (ms)",
    )
    ax2_r.set_ylabel("Mean BoW Query Latency (ms)", fontsize=10.5, color=color_right)
    ax2_r.tick_params(axis="y", labelcolor=color_right)
    ax2.set_title("Index Sparsity & Query Latency vs. Vocabulary Size", fontsize=11.5, fontweight="bold")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, facecolor="white")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_per_landmark_rerank(
    per_landmark_before: Mapping[str, float],
    per_landmark_after: Mapping[str, float],
    overall_before: float,
    overall_after: float,
    vocab_k: int,
    output_path: Path,
) -> None:
    """Plot per-landmark mAP before and after RANSAC spatial re-ranking."""
    landmarks = list(per_landmark_before.keys())
    before_vals = [per_landmark_before[lm] * 100.0 for lm in landmarks]
    after_vals = [per_landmark_after[lm] * 100.0 for lm in landmarks]
    pretty_names = [lm.replace("_", " ").title() for lm in landmarks]

    x = np.arange(len(landmarks))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 5.2))
    bars1 = ax.bar(
        x - width / 2,
        before_vals,
        width,
        label=f"Before RANSAC (mAP = {overall_before * 100:.2f}%)",
        color="#3b82f6",
        edgecolor="#1e40af",
        linewidth=0.6,
    )
    bars2 = ax.bar(
        x + width / 2,
        after_vals,
        width,
        label=f"After RANSAC Re-ranking (mAP = {overall_after * 100:.2f}%)",
        color="#10b981",
        edgecolor="#047857",
        linewidth=0.6,
    )

    for b in bars1:
        h = b.get_height()
        ax.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
    for b in bars2:
        h = b.get_height()
        ax.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)

    ax.axhline(overall_before * 100.0, color="#1d4ed8", linestyle=":", linewidth=1.3, alpha=0.8)
    ax.axhline(overall_after * 100.0, color="#047857", linestyle="--", linewidth=1.3, alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(pretty_names, rotation=28, ha="right", fontsize=9.5)
    ax.set_ylabel("Mean Average Precision (%)", fontsize=10.5)
    ax.set_ylim(0, min(105.0, max(after_vals + before_vals) + 12.0))
    ax.set_title(
        f"Oxford 5k Per-Landmark mAP Before vs. After RANSAC Re-ranking (K = {vocab_k:,})",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def _load_rgb_thumb(img_path: Path, max_side: int = 360) -> Tuple[np.ndarray, float]:
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return np.zeros((240, 240, 3), dtype=np.uint8), 1.0
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return rgb, scale


def plot_top5_queries(
    selected_queries: Sequence[OxfordQuery],
    image_map: Mapping[str, Path],
    image_names: Sequence[str],
    before_results: Mapping[str, Tuple[np.ndarray, np.ndarray, float]],
    after_results: Mapping[str, Tuple[np.ndarray, np.ndarray, Dict[int, int], float]],
    output_path: Path,
) -> None:
    """Visualize Top-5 retrieved results before and after RANSAC for 3 queries.

    before_results[qid] = (ranked_doc_ids, ranked_scores, ap_before)
    after_results[qid]  = (ranked_doc_ids, rerank_scores, inlier_counts, ap_after)
    """
    n_q = len(selected_queries)
    fig, axes = plt.subplots(n_q * 2, 6, figsize=(16.5, 4.8 * n_q))
    if n_q == 1:
        axes = axes.reshape(2, 6)

    for q_idx, q in enumerate(selected_queries):
        r_before = q_idx * 2
        r_after = q_idx * 2 + 1

        q_rgb, q_scale = _load_rgb_thumb(image_map[q.image_name], max_side=380)
        x1, y1, x2, y2 = [coord * q_scale for coord in q.bbox]

        ranked_b, scores_b, ap_b = before_results[q.query_id]
        ranked_a, scores_a, inliers_a, ap_a = after_results[q.query_id]

        # Left column: query image + bounding box
        for row_idx, subtitle in [(r_before, f"Before RANSAC\nAP = {ap_b * 100:.1f}%"), (r_after, f"After RANSAC\nAP = {ap_a * 100:.1f}%")]:
            ax_q = axes[row_idx, 0]
            ax_q.imshow(q_rgb)
            rect = patches.Rectangle(
                (x1, y1),
                max(1.0, x2 - x1),
                max(1.0, y2 - y1),
                linewidth=2.2,
                edgecolor="#facc15",
                facecolor="none",
            )
            ax_q.add_patch(rect)
            ax_q.set_title(
                f"Query: {q.query_id}\n{subtitle}",
                fontsize=9,
                fontweight="bold",
                color="#0f172a",
            )
            ax_q.set_xticks([])
            ax_q.set_yticks([])
            for sp in ax_q.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#f59e0b")
                sp.set_linewidth(2.0)

        # Top-5 Before RANSAC
        for rank in range(5):
            ax = axes[r_before, rank + 1]
            doc_id = int(ranked_b[rank])
            img_name = image_names[doc_id]
            label = q.label_for(img_name)
            color = LABEL_COLORS[label]
            thumb, _ = _load_rgb_thumb(image_map[img_name], max_side=320)
            ax.imshow(thumb)
            ax.set_title(
                f"#{rank + 1} [{label}] cos={float(scores_b[rank]):.3f}\n{img_name}",
                fontsize=8.2,
                color=color,
                fontweight="bold",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(color)
                sp.set_linewidth(2.5)

        # Top-5 After RANSAC
        for rank in range(5):
            ax = axes[r_after, rank + 1]
            doc_id = int(ranked_a[rank])
            img_name = image_names[doc_id]
            label = q.label_for(img_name)
            color = LABEL_COLORS[label]
            inl = inliers_a.get(doc_id, 0)
            thumb, _ = _load_rgb_thumb(image_map[img_name], max_side=320)
            ax.imshow(thumb)
            ax.set_title(
                f"#{rank + 1} [{label}] inliers={inl}\n{img_name}",
                fontsize=8.2,
                color=color,
                fontweight="bold",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(color)
                sp.set_linewidth(2.5)

    fig.suptitle(
        "Top-5 Retrieval Results for Three Oxford 5k Queries (Before vs. After RANSAC Spatial Re-ranking)",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
