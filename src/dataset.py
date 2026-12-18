"""Dataset download, extraction, and 55-query ground-truth loading for Oxford 5k."""

from __future__ import annotations

import os
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import requests
from tqdm import tqdm

GT_URL = "https://thor.robots.ox.ac.uk/oxbuildings/gt_files_170407.tgz"
COMPUTE_AP_URL = "https://thor.robots.ox.ac.uk/oxbuildings/compute_ap.cpp"
IMAGES_URL = "https://thor.robots.ox.ac.uk/oxbuildings/oxbuild_images-v1.tgz"


@dataclass(frozen=True)
class OxfordQuery:
    """Represents one of the 55 Oxford Buildings retrieval queries."""

    query_id: str
    landmark: str
    image_name: str
    bbox: Tuple[float, float, float, float]
    good: Set[str]
    ok: Set[str]
    junk: Set[str]

    @property
    def positives(self) -> Set[str]:
        """Good and OK images count as relevant positives per Oxford5k protocol."""
        return self.good | self.ok

    def label_for(self, image_name: str) -> str:
        """Return the ground-truth relevance label ('Good', 'OK', 'Junk', or 'Bad')."""
        if image_name in self.good:
            return "Good"
        if image_name in self.ok:
            return "OK"
        if image_name in self.junk:
            return "Junk"
        return "Bad"


def _download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(tmp_dest, "wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=f"Downloading {dest.name}",
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    os.replace(tmp_dest, dest)
    return dest


def _safe_extract_tar(archive_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tar:
        members = tar.getmembers()
        for member in tqdm(members, desc=f"Extracting {archive_path.name}"):
            dest_path = (target_dir / member.name).resolve()
            if not str(dest_path).startswith(str(target_resolved)):
                raise ValueError(f"Unsafe tar member path: {member.name}")
        tar.extractall(path=target_dir)


def ensure_dataset(data_dir: Path) -> Tuple[Path, Path]:
    """Ensure Oxford 5k images and 55-query ground truth exist under ``data_dir``.

    Returns:
        (images_dir, gt_dir)
    """
    raw_dir = data_dir / "raw"
    gt_dir = data_dir / "gt"
    images_dir = data_dir / "images"

    gt_archive = _download_file(GT_URL, raw_dir / "gt_files_170407.tgz")
    _download_file(COMPUTE_AP_URL, raw_dir / "compute_ap.cpp")

    if not any(gt_dir.glob("*_query.txt")):
        _safe_extract_tar(gt_archive, gt_dir)

    existing_images = list(images_dir.rglob("*.jpg")) if images_dir.exists() else []
    if len(existing_images) < 5062:
        img_archive = _download_file(IMAGES_URL, raw_dir / "oxbuild_images-v1.tgz")
        _safe_extract_tar(img_archive, images_dir)

    return images_dir, gt_dir


def discover_images(images_dir: Path) -> Dict[str, Path]:
    """Scan ``images_dir`` recursively and return ``{image_stem: Path}`` sorted by name."""
    mapping: Dict[str, Path] = {}
    for p in images_dir.rglob("*.jpg"):
        mapping[p.stem] = p
    return dict(sorted(mapping.items()))


def _read_lines(path: Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_queries(gt_dir: Path, available_images: Optional[Set[str]] = None) -> List[OxfordQuery]:
    """Parse all 55 Oxford Buildings ground-truth queries from ``gt_dir``."""
    query_files = sorted(gt_dir.glob("*_query.txt"))
    if not query_files:
        raise FileNotFoundError(f"No *_query.txt files found in {gt_dir}")

    queries: List[OxfordQuery] = []
    for q_path in query_files:
        query_id = q_path.name[: -len("_query.txt")]
        landmark = query_id.rsplit("_", 1)[0]
        parts = _read_lines(q_path)[0].split()
        raw_img_name = parts[0]
        image_name = raw_img_name[5:] if raw_img_name.startswith("oxc1_") else raw_img_name
        if available_images is not None and image_name not in available_images:
            raise FileNotFoundError(f"Query image '{image_name}' for {query_id} not found in dataset.")

        x1, y1, x2, y2 = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        good = set(_read_lines(gt_dir / f"{query_id}_good.txt"))
        ok = set(_read_lines(gt_dir / f"{query_id}_ok.txt"))
        junk = set(_read_lines(gt_dir / f"{query_id}_junk.txt"))

        queries.append(
            OxfordQuery(
                query_id=query_id,
                landmark=landmark,
                image_name=image_name,
                bbox=(x1, y1, x2, y2),
                good=good,
                ok=ok,
                junk=junk,
            )
        )
    return queries
