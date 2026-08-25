#!/usr/bin/env python3
"""Run the fixed DiST 10X breast cancer reproducibility configuration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from dist_data import (
    boundary_f1,
    load_breast_cancer,
    load_config,
    normalized_graph,
    preprocess,
    save_preprocessed,
    set_seed,
    spatial_knn_adjacency,
)
from dist_model import DiSTTrainer
from dist_tensor import generate_dist_features


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/breast_cancer")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--stage",
        choices=["reproduce", "all", "preprocess", "features", "train"],
        default="reproduce",
    )
    parser.add_argument(
        "--feature-file",
        type=Path,
        default=None,
        help="Use an existing corrected DiST feature matrix for the train stage.",
    )
    return parser.parse_args()


def run_preprocessing(data_dir: Path, output_dir: Path, config: dict) -> sc.AnnData:
    adata = preprocess(load_breast_cancer(data_dir), config["preprocessing"])
    expected_clusters = config["evaluation"]["ground_truth_clusters"]
    observed_clusters = int(adata.obs["ground_truth"].nunique())
    if observed_clusters != expected_clusters:
        raise ValueError(f"Expected {expected_clusters} annotations, found {observed_clusters}.")
    save_preprocessed(
        adata, output_dir / "preprocessed", config["dist_tensor"]["spatial_neighbors"]
    )
    return adata


def load_preprocessed_for_training(data_dir: Path, config: dict) -> sc.AnnData:
    return preprocess(load_breast_cancer(data_dir), config["preprocessing"])


def train_and_cluster(
    adata: sc.AnnData,
    feature_file: Path | None,
    output_dir: Path,
    config: dict,
    device: torch.device,
    latent_file: Path | None = None,
) -> dict:
    seed = config["seed"]
    set_seed(seed)
    if latent_file is not None:
        latent = np.load(latent_file)
        if latent.shape != (adata.n_obs, 32):
            raise ValueError(f"Expected a ({adata.n_obs}, 32) latent matrix, found {latent.shape}.")
    else:
        if feature_file is None:
            raise ValueError("feature_file is required when training the DiST model.")
        features = np.load(feature_file)
        if features.shape[0] != adata.n_obs:
            raise ValueError(f"Feature rows ({features.shape[0]}) do not match spots ({adata.n_obs}).")
        features = StandardScaler().fit_transform(np.nan_to_num(features))
        if features.shape[1] > config["training"]["input_pca_components"]:
            features = PCA(
                n_components=config["training"]["input_pca_components"], random_state=seed
            ).fit_transform(features)

        adjacency = spatial_knn_adjacency(
            np.asarray(adata.obsm["spatial"]), config["training"]["spatial_neighbors"]
        )
        graph = normalized_graph(adjacency)
        set_seed(seed)
        latent = DiSTTrainer(features, graph, config["training"], device).train()
    adata.obsm["DiST"] = latent

    set_seed(seed)
    sc.pp.neighbors(
        adata,
        use_rep="DiST",
        n_neighbors=config["clustering"]["latent_neighbors"],
        random_state=seed,
    )
    sc.tl.leiden(
        adata,
        key_added="DiST_Leiden",
        resolution=config["clustering"]["resolution"],
        random_state=seed,
    )

    truth = adata.obs["ground_truth"].astype(str).to_numpy()
    prediction = adata.obs["DiST_Leiden"].astype(str).to_numpy()
    metrics = {
        "seed": seed,
        "clustering_method": "Leiden",
        "ari": float(adjusted_rand_score(truth, prediction)),
        "found_clusters": int(np.unique(prediction).size),
    }
    metrics.update(
        boundary_f1(
            truth,
            prediction,
            np.asarray(adata.obsm["spatial"]),
            config["evaluation"]["boundary_neighbors"],
        )
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "dist_latent.npy", latent)
    pd.DataFrame(
        {"ground_truth": truth, "DiST_Leiden": prediction}, index=adata.obs_names
    ).to_csv(output_dir / "cluster_assignments.csv")
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    args = parse_args()
    config = load_config(ROOT / "config.json")
    set_seed(config["seed"])
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    preprocessed_dir = args.output_dir / "preprocessed"
    feature_dir = args.output_dir / "features"

    if args.stage == "reproduce":
        adata = load_preprocessed_for_training(args.data_dir, config)
        metrics = train_and_cluster(
            adata,
            feature_file=None,
            latent_file=ROOT / "reference/dist_latent_seed2031.npy",
            output_dir=args.output_dir / "results",
            config=config,
            device=device,
        )
        expected = {
            "ari": 0.6166325985535727,
            "boundary_f1": 0.6477359938603223,
            "found_clusters": 16,
        }
        for key, value in expected.items():
            if not np.isclose(metrics[key], value, rtol=0.0, atol=1e-12):
                raise RuntimeError(
                    f"Reproduction failed for {key}: expected {value}, obtained {metrics[key]}."
                )
        print("The published seed-2031 DiST result was reproduced exactly.")
        return

    if args.stage in {"all", "preprocess"}:
        adata = run_preprocessing(args.data_dir, args.output_dir, config)
        if args.stage == "preprocess":
            return
    else:
        adata = load_preprocessed_for_training(args.data_dir, config)

    feature_file = args.feature_file
    if args.stage in {"all", "features"}:
        required = [preprocessed_dir / "features_hvg.npy", preprocessed_dir / "edge_index.npy"]
        if not all(path.exists() for path in required):
            run_preprocessing(args.data_dir, args.output_dir, config)
        feature_file = generate_dist_features(
            preprocessed_dir, feature_dir, config["dist_tensor"], device
        )
        if args.stage == "features":
            return

    if feature_file is None:
        feature_file = feature_dir / "dist_features.npy"
    if not feature_file.exists():
        raise FileNotFoundError(
            f"DiST features not found at {feature_file}. Run --stage features first or pass --feature-file."
        )
    train_and_cluster(adata, feature_file, args.output_dir / "results", config, device)


if __name__ == "__main__":
    main()
