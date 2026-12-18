# Landmark Image Retrieval with a Visual Vocabulary (Oxford Buildings 5k)

An end-to-end **Bag-of-Visual-Words (BoVW)** image retrieval pipeline evaluated on the **Oxford Buildings (5k)** dataset (`5,063` images, `55` queries across `11` landmarks). The system extracts **SIFT** local descriptors, clusters them into a visual vocabulary via **MiniBatch K-Means**, retrieves candidate images using an **L2-normalized TF-IDF inverted index** with cosine similarity, and applies **RANSAC geometric verification (homography)** to spatially re-rank the top-$M$ candidates.

---

## Features

- **Automated Dataset Management (`src/dataset.py`)**: Downloads, safely extracts, and parses the Oxford 5k images and 55-query ground-truth annotations (`good`, `ok`, `junk`).
- **Multiprocess SIFT Extraction & Memmap Storage (`src/features.py`)**: Extracts SIFT keypoints and descriptors in parallel using `ProcessPoolExecutor` and stores them in flat binary memory-mapped files (`keypoints.bin`, `descriptors.bin`) for fast I/O. Extracts uncapped SIFT features within each query's Region of Interest (ROI) bounding box.
- **Visual Vocabulary & Quantization (`src/vocabulary.py`)**: Trains a $K$-word visual vocabulary using vectorized **MiniBatch K-Means** with **k-means++** initialization and dead-cluster re-seeding. Supports exact BLAS-accelerated nearest-centroid assignment and **FLANN** KD-tree search for large vocabularies ($K \ge 10,000$).
- **TF-IDF Inverted Index (`src/index.py`)**: Builds a sparse inverted index with standard IDF weighting ($\log(N / \text{df}_w)$) and L2-normalized document/query vectors for exact cosine similarity search.
- **RANSAC Spatial Verification (`src/rerank.py`)**: Re-ranks the top-$M$ retrieved candidates using Lowe's ratio test and geometric inlier counting via `cv2.findHomography` (with degenerate determinant filtering) or `cv2.estimateAffine2D`.
- **Official Evaluation Protocol (`src/evaluation.py`)**: Computes trapezoidal Average Precision (AP) and Mean Average Precision (mAP) matching Oxford's official `compute_ap.cpp`, treating `Good` and `OK` as positives and ignoring `Junk`.
- **Publication-Quality Visualizations (`src/visualize.py`)**: Generates plots for vocabulary size sweeps, per-landmark mAP gains, and qualitative Top-5 retrieval comparisons before and after RANSAC re-ranking.

---

## Experimental Results (Oxford 5k, $K = 2,000$)

The pipeline was evaluated on all **5,063** database images and **55** queries (`10,375,621` total SIFT descriptors, averaging `2,049.3` descriptors/image with `max_features = 2,500`).

### Overall Performance & Latency

| Metric | Value |
| :--- | :---: |
| **Vocabulary Size ($K$)** | `2,000` (`1,993` active words) |
| **Total Postings / Matrix Density** | `4,742,284` / `46.83%` |
| **Mean Posting List Length** | `2,371.14` docs/word |
| **mAP (Before RANSAC)** | **23.05%** (`0.2305`) |
| **mAP (After RANSAC)** | **35.21%** (`0.3521`) |
| **Overall mAP Gain** | **+12.16%** (`+0.1216`) |
| **Mean BoW Query Latency** | `38.32 ms` |
| **Mean RANSAC Re-rank Latency** | `3,597.56 ms` |
| **Vocabulary Training Time** | `105.65 s` |
| **Inverted Index Build Time** | `1.82 s` |

**RANSAC Configuration:** `top_m = 100`, `ratio_thresh = 0.78`, `ransac_thresh = 6.0`, `min_inliers = 6`, `model = homography`.

### Per-Landmark mAP Breakdown

| Landmark | mAP Before RANSAC | mAP After RANSAC | Gain |
| :--- | :---: | :---: | :---: |
| `keble` | 35.52% | 91.64% | **+56.12%** |
| `hertford` | 25.95% | 44.91% | **+18.96%** |
| `balliol` | 15.13% | 27.75% | **+12.63%** |
| `cornmarket` | 14.35% | 24.79% | **+10.44%** |
| `pitt_rivers` | 30.73% | 40.20% | **+9.47%** |
| `bodleian` | 14.16% | 21.56% | **+7.39%** |
| `all_souls` | 32.99% | 38.81% | **+5.81%** |
| `ashmolean` | 13.00% | 18.73% | **+5.73%** |
| `christ_church` | 18.42% | 23.80% | **+5.38%** |
| `radcliffe_camera` | 48.71% | 50.15% | **+1.44%** |
| `magdalen` | 4.57% | 4.93% | **+0.36%** |

---

## Visualizations

### Per-Landmark mAP Before vs. After RANSAC Re-ranking
![Per-Landmark mAP](results/per_landmark_rerank.png)

### Top-5 Qualitative Retrieval Comparison (`keble_4`, `balliol_1`, `all_souls_1`)
![Top-5 Queries](results/top5_queries.jpg)

### Vocabulary Size Effect
![Vocabulary Size Effect](results/vocab_size_effect.png)

---

## Repository Structure

```text
├── src/
│   ├── __init__.py          # Package exports
│   ├── dataset.py           # Oxford 5k downloader and ground-truth parser
│   ├── evaluation.py        # Official trapezoidal AP & mAP evaluation
│   ├── features.py          # Multiprocess SIFT extraction & memmap store
│   ├── vocabulary.py        # MiniBatch K-Means & descriptor quantization
│   ├── index.py             # TF-IDF inverted index & cosine similarity search
│   ├── rerank.py            # RANSAC geometric verification & re-ranking
│   └── visualize.py         # Matplotlib/OpenCV visualization utilities
├── results/
│   ├── metrics.json
│   ├── per_landmark_rerank.png
│   ├── per_landmark_results.csv
│   ├── per_query_results.csv
│   ├── top5_queries.jpg
│   ├── top5_three_queries.csv
│   ├── vocab_comparison.csv
│   └── vocab_size_effect.png
├── .gitignore
├── requirements.txt
└── README.md
```

> **Note:** Raw images (`data/images/`), ground-truth archives (`data/raw/`), extracted feature caches (`keypoints.bin`, `descriptors.bin`), and compiled bytecode (`*.pyc` / `__pycache__/`) are excluded from this repository due to GitHub file size limits. They are automatically downloaded and cached when running the pipeline.

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

Core dependencies:
- `numpy`
- `opencv-python`
- `matplotlib`
- `requests`
- `tqdm`

### 3. Run the Pipeline

Execute your main pipeline script to automatically download the Oxford 5k dataset, extract SIFT features, build the visual vocabulary, index the database, and evaluate retrieval:

```bash
python run_pipeline.py
```

To evaluate the effect of multiple vocabulary sizes $K$ (e.g., `250, 500, 1000, 2000, 5000, 10000, 20000`):

```bash
python run_pipeline.py --vocab-sizes 250 500 1000 2000 5000 10000 20000
```

---

## Dataset Attribution

This project uses the **Oxford Buildings Dataset (Oxford 5k)** created by the Visual Geometry Group (VGG), University of Oxford:
- [Oxford Buildings Dataset](https://www.robots.ox.ac.uk/~vgg/data/oxbuildings/)

---

## License

This project is intended for educational and research purposes.