# DiST: 10X Breast Cancer Reproducibility Example

This directory contains the minimal end-to-end code used to reproduce the corrected DiST result on the 10X breast cancer spatial transcriptomics dataset. It contains one fixed configuration, one random seed, and one clustering method. Parameter searches, alternative clustering backends, ablations, and intermediate tuning scripts are intentionally excluded.

## Reported configuration

- Random seed: `2031`
- Clustering: Leiden only
- Expected result: ARI `0.6166326`, boundary F1 `0.6477360`
- Leiden output: 16 clusters
- Ground-truth annotations: 20 classes from `fine_annot_type`

Small numerical variation may occur with different CUDA, PyTorch, Scanpy, Leiden, or igraph versions. The package pins the versions used on the experiment server.

## Files

```text
DiST_10X_Breast_Cancer/
├── config.json
├── dist_data.py
├── dist_tensor.py
├── dist_model.py
├── run_dist_10x_breast_cancer.py
├── run.sh
├── environment.yml
├── requirements.txt
├── reference/dist_latent_seed2031.npy
├── reference/SHA256SUMS
├── VALIDATION.md
└── data/README.md
```

`run_dist_10x_breast_cancer.py` is the only public Python entry point. Its default `reproduce` stage reruns Leiden clustering and evaluation from the released seed-2031 DiST latent representation and asserts the reported metrics. The `all` stage runs preprocessing, DiST tensor feature extraction, spatial representation learning, Leiden clustering, and evaluation from raw counts.

## One-command run

After placing the data in the documented layout, run:

```bash
chmod +x run.sh
./run.sh
```

`run.sh` creates a single project-local Conda environment at `.conda-env` on its first invocation and reproduces the reported seed-2031 Leiden result. The command succeeds only when ARI is `0.6166325985535727`, boundary F1 is `0.6477359938603223`, and 16 clusters are recovered. The original experimental scripts used separate environments for feature extraction and downstream analysis; this release removes that split. Tensor construction no longer requires PyTorch Geometric, and the single retained Leiden backend has no R dependency.

Optional environment variables are `DIST_DATA_DIR`, `DIST_OUTPUT_DIR`, and `DIST_DEVICE`. For example:

```bash
DIST_DATA_DIR=/path/to/breast_cancer DIST_DEVICE=cuda:1 ./run.sh
```

Run the complete method from the raw count matrix with:

```bash
./run.sh --stage all
```

The reference latent array is the direct output of the fully trained DiST model for the reported seed, not a cluster-label file. The default reproduction command reconstructs the latent-neighbor graph, reruns Leiden, and independently recomputes ARI and boundary F1. CUDA sparse operations can introduce small latent-value variation during a full retraining run; because Leiden is discrete, this can change the final partition even when the latent differences are small. The released latent representation therefore provides an exact, auditable check of the reported result, while `--stage all` provides the full training path.

See `VALIDATION.md` for the server-side installation, numerical-equivalence, full-pipeline, and metric checks performed for this release.

## Manual environment setup

The reported run used Python 3.9, PyTorch 2.0.1, Scanpy 1.10.3, scikit-learn 1.6.1, CUDA, and the package versions listed in `requirements.txt`.

```bash
conda create -n dist-10x python=3.9 -y
conda activate dist-10x
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended for local tensor decomposition. CPU execution is supported but slow.

## Data

Prepare the three files described in `data/README.md`, or pass their parent directory using `--data-dir`.

```text
breast_cancer/
├── 51654728_filtered_feature_bc_matrix.h5
├── 51654650_metadata.tsv
└── spatial/51654668_tissue_positions_list.csv
```

## Run

Run the exact result check manually:

```bash
python run_dist_10x_breast_cancer.py \
  --data-dir data/breast_cancer \
  --output-dir outputs \
  --device cuda:0
```

Add `--stage all` to run the full fixed pipeline from raw counts.

The three stages can also be run separately:

```bash
python run_dist_10x_breast_cancer.py --stage preprocess --data-dir data/breast_cancer
python run_dist_10x_breast_cancer.py --stage features --data-dir data/breast_cancer --device cuda:0
python run_dist_10x_breast_cancer.py --stage train --data-dir data/breast_cancer --device cuda:0
```

To verify training and clustering directly from a previously generated corrected DiST feature matrix:

```bash
python run_dist_10x_breast_cancer.py \
  --stage train \
  --data-dir data/breast_cancer \
  --feature-file /path/to/dist_features.npy \
  --device cuda:0
```

## Reproducibility details

### Preprocessing

Genes are retained when they occur in at least 50 spots and have at least 10 total counts. Counts are normalized to a library size of `1e6`; no log transformation is applied. The 2,000 highly variable genes are selected with the Seurat v3 method from the count layer and then scaled. PCA uses 200 components and seed 42. The exact selected genes are written to `outputs/preprocessed/selected_genes.txt`.

### DiST tensor features

A symmetrized Euclidean 12-nearest-neighbor spatial graph is constructed from physical coordinates. Self-loops are added once before computing the three views `X`, `AX`, and `A2X`. For each spot, six semantic anchors are selected by cosine similarity. A one-hop spatial patch is collected for each anchor and view, and shorter patches are zero-padded.

The local tensor is decomposed using the manuscript-consistent ADMM update. The sparse proximal operator is the signed soft threshold

```text
sign(x) * max(abs(x) - tau, 0).
```

The sparse weight is `1 / sqrt(max(n1, n2) * n3)`. The ADMM penalty starts at `0.01`, grows by `1.1`, and is capped at `1e10`. Optimization stops after at most 100 iterations when both the normalized reconstruction residual and normalized maximum iterate change are below `1e-5`. The recovered center feature is normalized first by row and then by column.

### Spatial representation learning and clustering

DiST features are standardized and reduced to 200 dimensions using PCA with seed 2031. The training graph is a symmetrized Euclidean 30-nearest-neighbor graph with self-loops for graph normalization. The encoder uses feature dimensions `200-64-16` and graph dimensions `16-64-16`, dropout `0.2`, 200 pretraining epochs, and 200 DEC epochs with an update interval of 20. Adam uses learning rate `0.01` and weight decay `0.01`. Loss weights are 10.0 for feature reconstruction, 0.1 for graph reconstruction, 1.0 for self reconstruction, and 1.0 for DEC KL divergence.

The final latent representation is clustered only with Leiden using 18 latent-space neighbors, resolution `0.75`, and seed 2031. Leiden does not receive the ground-truth cluster count; the selected run returns 16 clusters. The dataset contains 20 annotated biological classes, which are used only to compute ARI and boundary F1.

Boundary F1 uses a fixed Euclidean six-nearest-neighbor spatial graph. A spot is a boundary spot when at least one of its six neighbors has a different label.

## Outputs

```text
outputs/
├── preprocessed/
│   ├── selected_genes.txt
│   ├── spot_annotations.csv
│   └── *.npy
├── features/
│   ├── dist_features.npy
│   └── admm_convergence.npz
└── results/
    ├── dist_latent.npy
    ├── cluster_assignments.csv
    └── metrics.json
```
