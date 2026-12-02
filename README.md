# TSAD

## Thin-structure-aware densification for 3D Gaussian Splatting

Research code accompanying **Thin-structure-aware densification for 3D Gaussian Splatting (TSAD)**.

TSAD extends the densification stage of 3D Gaussian Splatting with per-Gaussian gradient thresholds, thin-structure-aware threshold modulation, directional splitting, and short-axis scale preservation. A configurable fraction cap limits the population receiving thin-structure threshold modulation.

**Release status:** source-code preparation. The supplied archive contains implementation and experiment utilities, but does not include datasets, trained checkpoints, raw experiment results, or an exact environment lockfile. The original upstream 3DGS revision and paper bibliographic metadata have not yet been supplied. End-to-end reproduction has not been verified for this release.

## Contributors

| Name | Affiliation | Email |
| --- | --- | --- |
| Kewei Yang (杨可薇) | Shanghai University | [914273062@qq.com](mailto:914273062@qq.com) |
| Longshuo Ma (马龙硕) | Shanghai University | [mls_0220@qq.com](mailto:mls_0220@qq.com) |
| Xin Liu (刘欣) | Shanghai University | [3255809266@qq.com](mailto:3255809266@qq.com) |
| Weizhun Li (李唯准) | Shanghai University | [bjingnlwz@163.com](mailto:bjingnlwz@163.com) |
| Fuyi Zhang (张福怡) | Shanghai University | [2431354092@qq.com](mailto:2431354092@qq.com) |

## Repository layout

```text
TSAD/
├── src/                      # Original research implementation and utilities
│   ├── train_combined.py     # TSAD and unmodified upstream baseline entry point
│   ├── thin_combined.py      # Combined densification patch
│   ├── thin_gs.py            # Thin-axis geometry and splitting helpers
│   ├── adaptive_density.py   # Adaptive gradient thresholds
│   ├── run_experiments.py    # A0–A5 experiment orchestration
│   ├── train_las.py          # Local LAS comparator wrapper
│   ├── long_axis_split.py    # Local comparator implementation
│   ├── batch_masks.py        # Thin-structure mask preparation
│   └── eval_masked.py        # Whole-image and patch-based regional metrics
├── docs/                     # Installation and reproducibility notes
└── requirements-analysis.txt # Additional analysis dependencies (not a lockfile)
```

The original source filenames and internal comments are retained to preserve traceability. English documentation describes the primary workflow. Additional pose, diagnostic, and exploratory scripts are included; they are not all required for the core TSAD experiments.

## Installation

A CUDA-capable NVIDIA GPU and the upstream 3DGS build dependencies are required for training. CPU-only and Apple Metal training are not supported by the supplied entry points.

1. Clone this repository and enter its root:

   ```bash
   git clone https://github.com/Malong-max/TSAD.git
   cd TSAD
   ```

2. Install the official [3D Gaussian Splatting implementation](https://github.com/graphdeco-inria/gaussian-splatting) at the exact location expected by the wrappers:

   ```bash
   git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git gaussian-splatting
   ```

3. Follow the upstream installation instructions for its Python environment, PyTorch/CUDA stack, rasterizer, and nearest-neighbor extensions. Activate that environment, then install the additional analysis packages:

   ```bash
   python -m pip install -r requirements-analysis.txt
   ```

The upstream checkout is an external dependency and is not bundled here. Its current default branch is not a validated substitute for the original experimental revision. See [installation notes](docs/INSTALLATION.md) before claiming reproduction.

## Data preparation

Obtain datasets from their original providers, observe their terms, and prepare COLMAP-compatible scene directories:

```text
data/
├── m360/
│   └── bicycle/
│       ├── images_4/
│       └── sparse/0/
└── tandt/
    └── truck/
        ├── images/
        └── sparse/0/
```

The configured experiment suite uses `bicycle`, `garden`, `kitchen`, `room`, `counter`, `bonsai`, and `truck`. Mip-NeRF 360 outdoor scenes use `images_4`; indoor scenes use `images_2`. Tanks and Temples uses `images`. Match source paths, image folders, resolution, evaluation split, and training iterations across compared methods. Do not add extra downsampling when reporting comparisons under the original image-folder protocol.

## Training

Run commands from the TSAD repository root. These examples use the bicycle outdoor image-folder protocol.

**Baseline (A0):**

```bash
python src/train_combined.py -s data/m360/bicycle -m output/A0_bicycle \
  -i images_4 --eval --iterations 30000
```

**TSAD (A3 in `run_experiments.py`):**

```bash
python src/train_combined.py -s data/m360/bicycle -m output/A3_bicycle \
  -i images_4 --ours_thin --eval --iterations 30000
```

Without `--ours_thin`, the wrapper invokes the upstream baseline. The TSAD wrapper installs its patch after scene initialization and records densification activity in `thin_combined_log.json` inside the output directory. Check that `installed` is true, split events are present, and the recorded iteration is consistent with the intended run. A successful process exit alone does not prove that TSAD was active.

A short run (for example, `--iterations 700`) can check initial activation, but cannot establish full-run memory requirements, convergence, or final quality.

## Ablation studies

| Variant | Configuration relative to the baseline |
| --- | --- |
| A0 | No TSAD flags |
| A1 | `--ours_thin --thin_grad_scale 1.0 --no_directional --no_keep_short` |
| A2 | `--ours_thin --ad_gamma 0` |
| A3 | `--ours_thin` |
| A4 | `--ours_thin --thin_grad_scale 1.0 --no_directional --no_keep_short --ad_two_sided` |
| A5 | `--ours_thin --thin_frac_cap 0` |

Preview the orchestrated experiment plan:

```bash
python src/run_experiments.py --scenes bicycle --variants A0 A3 --dry-run
```

Remove `--dry-run` to execute training and the configured evaluation stages after preparing data and masks. Variant labels in older exploratory scripts can differ; identify a result by its actual flags and saved configuration, not by its folder label alone.

## Evaluation

Use the same image folder and resolution as training. Generate masks before running regional evaluation:

```bash
python src/batch_masks.py --scenes bicycle --from-data
python src/eval_masked.py -m output/A3_bicycle -s data/m360/bicycle \
  -i images_4 --masks results/masks/bicycle --split test \
  --iteration 30000 --patch 64 --n-patch 64 --seed 0 \
  --out results/A3_bicycle_metrics.json
```

The evaluator provides whole-image metrics and fixed-size patch metrics for thin-structure, control, and background regions. Regional patch metrics are a separate protocol from whole-image metrics; report the mask generation settings, patch size, sample count, and seed. See [reproducibility guidance](docs/REPRODUCIBILITY.md).

The repository also includes a local LAS comparator. Its implementation and bibliographic provenance must be checked against the intended reference before presenting it as an official reproduction.

## Results and citation

No benchmark scores or pretrained models are claimed by this repository release. Historical observations in source comments have not been independently verified during packaging.

The paper title is **Thin-structure-aware densification for 3D Gaussian Splatting**. The contributors and their affiliation are listed above. The formal paper author list, venue, publication year, and paper URL/DOI are pending confirmation. A formal BibTeX entry will be added once these fields are confirmed; no placeholder author list or publication claim is provided.

## Acknowledgments and licensing

This work depends on the official [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) implementation and its dependencies. Their licenses and dataset terms continue to apply independently. No license grant for the TSAD-specific source is included in this release; licensing must be confirmed by the rights holders before redistribution or reuse permissions are stated.

For reproducible bug reports and proposed changes, see [CONTRIBUTING.md](CONTRIBUTING.md).
