"""Multiprocess OpenCV SIFT feature extraction and flat memmap cache."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from .dataset import OxfordQuery


def _extract_single_image(args: Tuple[str, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Worker function to extract SIFT keypoints (x, y) and uint8 descriptors."""
    img_path_str, max_features = args
    img = cv2.imread(img_path_str, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {img_path_str}")

    sift = cv2.SIFT_create(nfeatures=max_features)
    keypoints, descriptors = sift.detectAndCompute(img, None)
    if descriptors is None or len(keypoints) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 128), dtype=np.uint8)

    kpt_xy = np.asarray([kp.pt for kp in keypoints], dtype=np.float32)
    desc_u8 = np.clip(np.rint(descriptors), 0, 255).astype(np.uint8)
    return kpt_xy, desc_u8


class FeatureStore:
    """Memory-mapped storage for SIFT keypoints and descriptors across all dataset images."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Feature cache metadata not found at {meta_path}")

        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.image_names: List[str] = self.meta["image_names"]
        self.name_to_id: Dict[str, int] = {name: i for i, name in enumerate(self.image_names)}
        self.offsets: np.ndarray = np.load(self.cache_dir / "offsets.npy")
        self.total_features: int = int(self.offsets[-1])

        self._keypoints = np.memmap(
            self.cache_dir / "keypoints.bin",
            dtype=np.float32,
            mode="r",
            shape=(self.total_features, 2),
        )
        self._descriptors = np.memmap(
            self.cache_dir / "descriptors.bin",
            dtype=np.uint8,
            mode="r",
            shape=(self.total_features, 128),
        )

    @property
    def num_images(self) -> int:
        return len(self.image_names)

    def get_image_features(self, doc_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (keypoints_xy [N,2] float32, descriptors [N,128] uint8) for doc_id."""
        start = int(self.offsets[doc_id])
        end = int(self.offsets[doc_id + 1])
        return np.asarray(self._keypoints[start:end]), np.asarray(self._descriptors[start:end])

    def get_descriptors_slice(self, start: int, end: int) -> np.ndarray:
        """Return contiguous descriptor chunk [end-start, 128] as float32."""
        return np.asarray(self._descriptors[start:end], dtype=np.float32)

    def sample_descriptors(self, max_per_image: int = 120, seed: int = 42) -> np.ndarray:
        """Sample descriptors evenly across all database images for k-means training."""
        rng = np.random.default_rng(seed)
        chunks: List[np.ndarray] = []
        for doc_id in range(self.num_images):
            start = int(self.offsets[doc_id])
            end = int(self.offsets[doc_id + 1])
            count = end - start
            if count == 0:
                continue
            if count <= max_per_image:
                chunks.append(np.asarray(self._descriptors[start:end], dtype=np.float32))
            else:
                idx = rng.choice(count, size=max_per_image, replace=False)
                chunks.append(np.asarray(self._descriptors[start + idx], dtype=np.float32))
        return np.vstack(chunks)


def build_or_load_feature_store(
    image_map: Dict[str, Path],
    cache_dir: Path,
    max_features: int = 2500,
    num_workers: Optional[int] = None,
) -> FeatureStore:
    """Extract SIFT features for all dataset images into a flat memmap store, or load if cached."""
    cache_dir = Path(cache_dir)
    meta_path = cache_dir / "metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("max_features") == max_features and meta.get("num_images") == len(image_map):
            return FeatureStore(cache_dir)

    cache_dir.mkdir(parents=True, exist_ok=True)
    image_names = list(image_map.keys())
    tasks = [(str(image_map[name]), max_features) for name in image_names]

    kpt_tmp_path = cache_dir / "keypoints.bin"
    desc_tmp_path = cache_dir / "descriptors.bin"

    offsets = [0]
    counts: List[int] = []

    with (
        open(kpt_tmp_path, "wb") as kf,
        open(desc_tmp_path, "wb") as df,
        ProcessPoolExecutor(max_workers=num_workers) as executor,
    ):
        for kpt_xy, desc_u8 in tqdm(
            executor.map(_extract_single_image, tasks, chunksize=16),
            total=len(tasks),
            desc=f"Extracting SIFT (max_features={max_features})",
        ):
            n = len(desc_u8)
            counts.append(n)
            offsets.append(offsets[-1] + n)
            if n > 0:
                kf.write(np.ascontiguousarray(kpt_xy, dtype=np.float32).tobytes())
                df.write(np.ascontiguousarray(desc_u8, dtype=np.uint8).tobytes())

    offsets_arr = np.asarray(offsets, dtype=np.int64)
    np.save(cache_dir / "offsets.npy", offsets_arr)

    meta = {
        "image_names": image_names,
        "num_images": len(image_names),
        "max_features": max_features,
        "total_features": int(offsets_arr[-1]),
        "mean_features_per_image": float(np.mean(counts)) if counts else 0.0,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return FeatureStore(cache_dir)


@dataclass
class QueryFeatures:
    """Uncapped SIFT features restricted to a query bounding box."""

    query_id: str
    keypoints: np.ndarray  # [N, 2] float32 in full-image coordinates
    descriptors: np.ndarray  # [N, 128] uint8


def extract_or_load_query_features(
    queries: Sequence[OxfordQuery],
    image_map: Dict[str, Path],
    cache_path: Path,
) -> Dict[str, QueryFeatures]:
    """Extract uncapped SIFT inside each query's bounding box, caching to disk."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        result: Dict[str, QueryFeatures] = {}
        for q in queries:
            result[q.query_id] = QueryFeatures(
                query_id=q.query_id,
                keypoints=data[f"{q.query_id}__kpts"],
                descriptors=data[f"{q.query_id}__descs"],
            )
        return result

    sift = cv2.SIFT_create(nfeatures=0)
    arrays: Dict[str, np.ndarray] = {}
    result = {}

    for q in tqdm(queries, desc="Extracting query ROI SIFT"):
        img = cv2.imread(str(image_map[q.image_name]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Failed to read query image: {q.image_name}")
        h, w = img.shape[:2]
        x1, y1, x2, y2 = q.bbox

        keypoints, descriptors = sift.detectAndCompute(img, None)
        if descriptors is not None and len(keypoints) > 0:
            kpt_xy = np.asarray([kp.pt for kp in keypoints], dtype=np.float32)
            desc_u8 = np.clip(np.rint(descriptors), 0, 255).astype(np.uint8)
            mask = (
                (kpt_xy[:, 0] >= x1)
                & (kpt_xy[:, 0] <= x2)
                & (kpt_xy[:, 1] >= y1)
                & (kpt_xy[:, 1] <= y2)
            )
            roi_kpts = kpt_xy[mask]
            roi_descs = desc_u8[mask]
        else:
            roi_kpts = np.zeros((0, 2), dtype=np.float32)
            roi_descs = np.zeros((0, 128), dtype=np.uint8)

        # Fallback to direct crop if bounding box yielded very few keypoints
        if len(roi_descs) < 15:
            ix1 = max(0, int(np.floor(x1)))
            iy1 = max(0, int(np.floor(y1)))
            ix2 = min(w, int(np.ceil(x2)))
            iy2 = min(h, int(np.ceil(y2)))
            crop = img[iy1:iy2, ix1:ix2]
            ckp, cdes = sift.detectAndCompute(crop, None)
            if cdes is not None and len(ckp) > len(roi_descs):
                roi_kpts = np.asarray([kp.pt for kp in ckp], dtype=np.float32)
                roi_kpts[:, 0] += float(ix1)
                roi_kpts[:, 1] += float(iy1)
                roi_descs = np.clip(np.rint(cdes), 0, 255).astype(np.uint8)

        arrays[f"{q.query_id}__kpts"] = roi_kpts
        arrays[f"{q.query_id}__descs"] = roi_descs
        result[q.query_id] = QueryFeatures(
            query_id=q.query_id,
            keypoints=roi_kpts,
            descriptors=roi_descs,
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **arrays)
    return result
