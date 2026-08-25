"""DiST local tensor construction and manuscript-consistent tensor ADMM."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def tensor_singular_value_shrinkage(tensor: torch.Tensor, threshold: float) -> torch.Tensor:
    """Apply the frequency-slice singular-value shrinkage used by DiST."""
    slice_count = tensor.shape[0]
    spectrum = torch.fft.fft(tensor, dim=-1)
    recovered_spectrum = torch.empty_like(spectrum)
    recovered = torch.empty_like(tensor)

    u, singular_values, vh = torch.linalg.svd(spectrum[0], full_matrices=False)
    recovered_spectrum[0] = (u * singular_values.unsqueeze(0)) @ vh
    recovered[0] = torch.fft.ifft(recovered_spectrum[0], dim=-1).real

    midpoint = round(slice_count / 2)
    for index in range(1, midpoint):
        u, singular_values, vh = torch.linalg.svd(spectrum[index], full_matrices=False)
        rank = int(torch.count_nonzero(singular_values > threshold).item())
        rank = max(rank, 1)
        shrunk = singular_values[:rank] - threshold
        recovered_spectrum[index] = (u[:, :rank] * shrunk.unsqueeze(0)) @ vh[:rank]
        recovered[index] = torch.fft.ifft(recovered_spectrum[index], dim=-1).real

        mirror = slice_count - index
        recovered_spectrum[mirror] = recovered_spectrum[index].conj()
        recovered[mirror] = torch.fft.ifft(recovered_spectrum[mirror], dim=-1).real

    if slice_count % 2 == 0:
        index = midpoint
        u, singular_values, vh = torch.linalg.svd(spectrum[index], full_matrices=False)
        rank = int(torch.count_nonzero(singular_values > threshold).item())
        rank = max(rank, 1)
        shrunk = singular_values[:rank] - threshold
        recovered_spectrum[index] = (u[:, :rank] * shrunk.unsqueeze(0)) @ vh[:rank]
        recovered[index] = torch.fft.ifft(recovered_spectrum[index], dim=-1).real
    return recovered


@torch.no_grad()
def tensor_admm(
    tensor: torch.Tensor,
    initial_penalty: float,
    penalty_growth: float,
    max_penalty: float,
    max_iterations: int,
    tolerance: float,
) -> tuple[torch.Tensor, int, float, float]:
    """Decompose a local tensor into low-rank and sparse components."""
    sparse_weight = 1.0 / math.sqrt(max(tensor.shape[0], tensor.shape[1]) * tensor.shape[2])
    penalty = initial_penalty
    low_rank = torch.zeros_like(tensor)
    sparse = torch.zeros_like(tensor)
    dual = torch.zeros_like(tensor)
    scale = torch.clamp(torch.linalg.norm(tensor), min=torch.finfo(tensor.dtype).eps)

    reconstruction = float("inf")
    iterate_change = float("inf")
    for iteration in range(1, max_iterations + 1):
        low_rank_new = tensor_singular_value_shrinkage(
            tensor - sparse - dual / penalty, 1.0 / penalty
        )
        sparse_argument = tensor - low_rank_new - dual / penalty
        sparse_new = torch.sign(sparse_argument) * torch.relu(
            torch.abs(sparse_argument) - sparse_weight / penalty
        )
        primal = low_rank_new + sparse_new - tensor
        reconstruction = float((torch.linalg.norm(primal) / scale).item())
        low_rank_change = torch.linalg.norm(low_rank_new - low_rank) / scale
        sparse_change = torch.linalg.norm(sparse_new - sparse) / scale
        iterate_change = float(torch.maximum(low_rank_change, sparse_change).item())
        dual = dual + penalty * primal
        penalty = min(penalty_growth * penalty, max_penalty)
        low_rank = torch.nan_to_num(low_rank_new)
        sparse = torch.nan_to_num(sparse_new)
        if reconstruction < tolerance and iterate_change < tolerance:
            break
    return low_rank, iteration, reconstruction, iterate_change


def _neighbor_lists(edge_index: np.ndarray, node_count: int) -> tuple[list[list[int]], np.ndarray]:
    neighbors = [set() for _ in range(node_count)]
    has_self = np.zeros(node_count, dtype=bool)
    for source, target in edge_index.T:
        source = int(source)
        target = int(target)
        neighbors[source].add(target)
        neighbors[target].add(source)
        if source == target:
            has_self[source] = True
    ordered = [sorted(values) for values in neighbors]
    degree = np.asarray(
        [len(values) + int(has_self[index]) for index, values in enumerate(neighbors)], dtype=int
    )
    return ordered, degree


def generate_dist_features(
    preprocessed_dir: Path,
    output_dir: Path,
    settings: dict,
    device: torch.device,
) -> Path:
    """Generate the corrected DiST representation for every spatial spot."""
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_matrix = torch.from_numpy(np.load(preprocessed_dir / "features_hvg.npy")).float().to(device)
    edge_index = np.load(preprocessed_dir / "edge_index.npy")
    node_count, feature_dim = feature_matrix.shape
    neighbors, graph_degree = _neighbor_lists(edge_index, node_count)

    adjacency_indices = torch.from_numpy(edge_index).long().to(device)
    adjacency = torch.sparse_coo_tensor(
        adjacency_indices,
        torch.ones(adjacency_indices.shape[1], device=device),
        (node_count, node_count),
    ).coalesce()
    first_order = torch.sparse.mm(adjacency, feature_matrix)
    second_order = torch.sparse.mm(adjacency, first_order)
    views = [feature_matrix, first_order, second_order]

    normalized = F.normalize(feature_matrix, p=2, dim=1)
    similarity = normalized @ normalized.T
    semantic_nodes = torch.topk(
        similarity, settings["semantic_neighbors"], dim=1
    ).indices.cpu().numpy()
    del similarity, normalized

    recovered_features = np.zeros((node_count, feature_dim), dtype=np.float32)
    iterations = np.zeros(node_count, dtype=np.int32)
    reconstruction = np.zeros(node_count, dtype=np.float64)
    iterate_change = np.zeros(node_count, dtype=np.float64)
    started = time.time()

    for target in range(node_count):
        anchors = semantic_nodes[target].tolist()
        if target in anchors:
            anchor_position = anchors.index(target)
            anchors[0], anchors[anchor_position] = anchors[anchor_position], anchors[0]
        else:
            anchors.insert(0, target)
        target_rows = max(graph_degree[anchor] for anchor in anchors) + 1
        matrices = []
        for view in views:
            for anchor in anchors:
                patch_nodes = neighbors[anchor].copy()
                if anchor in patch_nodes:
                    patch_nodes.remove(anchor)
                patch_nodes.insert(0, anchor)
                patch = view[patch_nodes]
                if patch.shape[0] < target_rows:
                    padding = torch.zeros(
                        (target_rows - patch.shape[0], feature_dim),
                        dtype=patch.dtype,
                        device=device,
                    )
                    patch = torch.cat([patch, padding], dim=0)
                matrices.append(patch[:target_rows])
        local_tensor = torch.stack(matrices, dim=0)
        low_rank, used_iterations, final_residual, final_change = tensor_admm(
            local_tensor,
            initial_penalty=settings["admm_initial_penalty"],
            penalty_growth=settings["admm_penalty_growth"],
            max_penalty=settings["admm_max_penalty"],
            max_iterations=settings["admm_max_iterations"],
            tolerance=settings["admm_tolerance"],
        )
        recovered_features[target] = low_rank[0, 0].cpu().numpy()
        iterations[target] = used_iterations
        reconstruction[target] = final_residual
        iterate_change[target] = final_change
        if target % 50 == 0:
            print(
                f"DiST tensor {target}/{node_count}: iterations={used_iterations}, "
                f"residual={final_residual:.3e}, elapsed={time.time() - started:.1f}s",
                flush=True,
            )

    output = torch.from_numpy(recovered_features)
    output = F.normalize(output, p=2, dim=1)
    output = F.normalize(output, p=2, dim=0).numpy()
    feature_file = output_dir / "dist_features.npy"
    np.save(feature_file, output)
    np.savez_compressed(
        output_dir / "admm_convergence.npz",
        iterations=iterations,
        reconstruction_residual=reconstruction,
        iterate_change=iterate_change,
    )
    return feature_file
