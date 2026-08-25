"""Data preprocessing and spatial graph utilities for the DiST example."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors


def set_seed(seed: int) -> None:
    """Set all random generators used by this reproducibility example."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_breast_cancer(data_dir: Path) -> sc.AnnData:
    """Load expression, spatial coordinates, and manual annotations."""
    adata = sc.read_10x_h5(data_dir / "51654728_filtered_feature_bc_matrix.h5")
    adata.var_names_make_unique()

    positions = pd.read_csv(
        data_dir / "spatial/51654668_tissue_positions_list.csv",
        header=None,
        index_col=0,
    )
    positions.columns = [
        "in_tissue",
        "array_row",
        "array_col",
        "pixel_row",
        "pixel_col",
    ]
    shared = adata.obs_names.intersection(positions.index)
    adata = adata[shared].copy()
    adata.obsm["spatial"] = positions.loc[
        adata.obs_names, ["pixel_row", "pixel_col"]
    ].to_numpy(dtype=float)

    metadata = pd.read_csv(data_dir / "51654650_metadata.tsv", sep="\t", index_col=0)
    shared = adata.obs_names.intersection(metadata.index)
    adata = adata[shared].copy()
    adata.obs["ground_truth"] = metadata.loc[shared, "fine_annot_type"].astype(str)
    return adata


def preprocess(adata: sc.AnnData, settings: dict) -> sc.AnnData:
    """Apply the fixed preprocessing used in the reported experiment."""
    sc.pp.filter_genes(adata, min_cells=settings["min_cells"])
    sc.pp.filter_genes(adata, min_counts=settings["min_counts"])
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=settings["normalize_target_sum"])
    if settings["log1p"]:
        sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(
        adata,
        flavor=settings["hvg_flavor"],
        layer="counts",
        n_top_genes=settings["n_hvg"],
    )
    adata = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata)
    adata.obsm["X_pca"] = PCA(
        n_components=settings["pca_components"],
        random_state=settings["pca_seed"],
    ).fit_transform(np.asarray(adata.X))
    return adata


def spatial_knn_adjacency(coordinates: np.ndarray, n_neighbors: int) -> sp.csr_matrix:
    """Build the symmetrized Euclidean KNN graph used by the experiment."""
    distances = pairwise_distances(coordinates, metric="euclidean")
    adjacency = np.zeros((coordinates.shape[0], coordinates.shape[0]), dtype=np.float32)
    for index in range(coordinates.shape[0]):
        neighbors = np.argsort(distances[index])[: n_neighbors + 1]
        adjacency[index, neighbors] = 1.0
    np.fill_diagonal(adjacency, 0.0)
    adjacency = ((adjacency + adjacency.T) > 0).astype(np.float32)
    return sp.csr_matrix(adjacency)


def normalized_graph(adjacency: sp.csr_matrix) -> dict[str, torch.Tensor | float]:
    """Prepare graph tensors for the DiST spatial encoder."""
    adjacency = adjacency.copy().tocsr()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    adjacency_with_self = adjacency + sp.eye(adjacency.shape[0], dtype=np.float32)
    degree = np.asarray(adjacency_with_self.sum(axis=1)).ravel()
    inv_sqrt = sp.diags(np.power(degree, -0.5))
    adjacency_norm = (inv_sqrt @ adjacency_with_self @ inv_sqrt).tocoo()
    adjacency_label = adjacency_with_self.tocoo()

    def to_torch(matrix: sp.coo_matrix) -> torch.Tensor:
        indices = torch.from_numpy(np.vstack([matrix.row, matrix.col]).astype(np.int64))
        values = torch.from_numpy(matrix.data.astype(np.float32))
        return torch.sparse_coo_tensor(indices, values, matrix.shape).coalesce()

    node_count = adjacency.shape[0]
    norm = node_count * node_count / float(
        (node_count * node_count - adjacency_with_self.sum()) * 2
    )
    return {
        "adj_norm": to_torch(adjacency_norm),
        "adj_label": to_torch(adjacency_label),
        "norm_value": float(norm),
    }


def save_preprocessed(adata: sc.AnnData, output_dir: Path, tensor_neighbors: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    features = np.asarray(adata.X, dtype=np.float32)
    coordinates = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    adjacency = spatial_knn_adjacency(coordinates, tensor_neighbors).tocoo()
    edge_index = np.vstack([adjacency.row, adjacency.col]).astype(np.int64)
    self_edges = np.arange(adata.n_obs, dtype=np.int64)
    edge_index = np.hstack([edge_index, np.vstack([self_edges, self_edges])])

    np.save(output_dir / "features_hvg.npy", features)
    np.save(output_dir / "features_pca.npy", np.asarray(adata.obsm["X_pca"], dtype=np.float32))
    np.save(output_dir / "spatial_coordinates.npy", coordinates)
    np.save(output_dir / "edge_index.npy", edge_index)
    adata.obs[["ground_truth"]].to_csv(output_dir / "spot_annotations.csv")
    (output_dir / "barcodes.txt").write_text(
        "\n".join(adata.obs_names.astype(str)) + "\n", encoding="utf-8"
    )
    (output_dir / "selected_genes.txt").write_text(
        "\n".join(adata.var_names.astype(str)) + "\n", encoding="utf-8"
    )


def boundary_f1(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    coordinates: np.ndarray,
    n_neighbors: int,
) -> dict[str, float | int]:
    neighbor_indices = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(coordinates).kneighbors(
        coordinates, return_distance=False
    )[:, 1:]

    def boundary_mask(labels: np.ndarray) -> np.ndarray:
        return np.asarray(
            [np.any(labels[neighbors] != labels[index]) for index, neighbors in enumerate(neighbor_indices)]
        )

    true_boundary = boundary_mask(np.asarray(ground_truth))
    predicted_boundary = boundary_mask(np.asarray(prediction))
    intersection = int(np.sum(true_boundary & predicted_boundary))
    true_count = int(np.sum(true_boundary))
    predicted_count = int(np.sum(predicted_boundary))
    precision = intersection / predicted_count if predicted_count else 0.0
    recall = intersection / true_count if true_count else 0.0
    score = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "boundary_f1": score,
        "boundary_precision": precision,
        "boundary_recall": recall,
        "true_boundary_spots": true_count,
        "predicted_boundary_spots": predicted_count,
    }
