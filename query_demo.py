"""Tourist-app demo script: retrieve Top-5 matching Oxford landmark photos for any query."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from src.dataset import discover_images, load_queries
from src.features import FeatureStore, extract_or_load_query_features
from src.index import InvertedIndex
from src.rerank import rerank_top_m_ransac
from src.vocabulary import quantize_descriptors
from src.visualize import LABEL_COLORS, _load_rgb_thumb


def extract_custom_query(
    img_path: Path,
    bbox: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    sift = cv2.SIFT_create(nfeatures=0)
    kps, des = sift.detectAndCompute(img, None)
    if des is None or len(kps) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 128), dtype=np.uint8)
    kpt_xy = np.asarray([kp.pt for kp in kps], dtype=np.float32)
    desc_u8 = np.clip(np.rint(des), 0, 255).astype(np.uint8)
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        mask = (
            (kpt_xy[:, 0] >= x1)
            & (kpt_xy[:, 0] <= x2)
            & (kpt_xy[:, 1] >= y1)
            & (kpt_xy[:, 1] <= y2)
        )
        kpt_xy = kpt_xy[mask]
        desc_u8 = desc_u8[mask]
    return kpt_xy, desc_u8


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Tourist Landmark Retrieval Demo")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--k", type=int, default=10000, help="Vocabulary size to load from cache")
    parser.add_argument("--max-features", type=int, default=2500)
    parser.add_argument("--query-id", type=str, default=None, help="Oxford query ID, e.g. radcliffe_camera_1")
    parser.add_argument("--image", type=Path, default=None, help="Path to a custom query image")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--top-m", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("results/demo_query_result.png"))
    args = parser.parse_args()

    if not args.query_id and not args.image:
        args.query_id = "radcliffe_camera_1"

    cache_dir = args.data_dir / "cache"
    store = FeatureStore(cache_dir / f"sift_max{args.max_features}")
    vocab_dir = cache_dir / f"vocab_sift_max{args.max_features}"
    centers = np.load(vocab_dir / f"vocab_k{args.k}.npy")
    flat_words = np.load(vocab_dir / f"words_k{args.k}.npy")
    index = InvertedIndex.build_from_flat_words(flat_words, store.offsets, vocab_size=args.k)
    image_map = discover_images(args.data_dir / "images")

    gt_query = None
    if args.query_id:
        queries = load_queries(args.data_dir / "gt", available_images=set(image_map.keys()))
        q_lookup = {q.query_id: q for q in queries}
        if args.query_id not in q_lookup:
            raise ValueError(f"Unknown query ID '{args.query_id}'. Example: radcliffe_camera_1")
        gt_query = q_lookup[args.query_id]
        q_feats = extract_or_load_query_features(queries, image_map, cache_dir / "query_roi_sift.npz")
        qf = q_feats[args.query_id]
        q_kpts, q_descs = qf.keypoints, qf.descriptors
        q_img_path = image_map[gt_query.image_name]
        bbox = gt_query.bbox
        title_str = f"Query: {gt_query.query_id}"
    else:
        q_img_path = args.image
        q_kpts, q_descs = extract_custom_query(q_img_path)
        bbox = None
        title_str = f"Custom Query: {q_img_path.name}"

    q_words = quantize_descriptors(q_descs, centers, use_flann=False)
    ranked_ids, ranked_scores = index.query(q_words)
    rr = rerank_top_m_ransac(
        q_kpts=q_kpts,
        q_descs=q_descs,
        ranked_doc_ids=ranked_ids,
        ranked_scores=ranked_scores,
        store=store,
        top_m=args.top_m,
    )

    print(f"\n=== {title_str} (K={args.k:,}) ===")
    for rank in range(args.top_k):
        doc_id = int(rr.ranked_doc_ids[rank])
        name = store.image_names[doc_id]
        inl = rr.inlier_counts.get(doc_id, 0)
        label_str = f" [{gt_query.label_for(name)}]" if gt_query else ""
        print(f"#{rank + 1}: {name}{label_str} | inliers={inl} | score={rr.rerank_scores[rank]:.4f}")

    fig, axes = plt.subplots(1, args.top_k + 1, figsize=(3.0 * (args.top_k + 1), 3.4))
    q_rgb, scale = _load_rgb_thumb(q_img_path, max_side=380)
    axes[0].imshow(q_rgb)
    if bbox is not None:
        x1, y1, x2, y2 = [c * scale for c in bbox]
        axes[0].add_patch(
            patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="#facc15", facecolor="none")
        )
    axes[0].set_title(title_str, fontsize=9.5, fontweight="bold")
    axes[0].axis("off")

    for rank in range(args.top_k):
        ax = axes[rank + 1]
        doc_id = int(rr.ranked_doc_ids[rank])
        name = store.image_names[doc_id]
        inl = rr.inlier_counts.get(doc_id, 0)
        thumb, _ = _load_rgb_thumb(image_map[name], max_side=340)
        ax.imshow(thumb)
        if gt_query:
            lbl = gt_query.label_for(name)
            color = LABEL_COLORS[lbl]
            ax.set_title(f"#{rank + 1} [{lbl}] inl={inl}\n{name}", fontsize=8.5, color=color, fontweight="bold")
        else:
            ax.set_title(f"#{rank + 1} inl={inl}\n{name}", fontsize=8.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"Saved visual result to {args.output}")


if __name__ == "__main__":
    main()
