"""Spatial representation learner used in the DiST reproducibility pipeline."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans


def scaled_cosine_error(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = F.normalize(prediction, p=2, dim=-1)
    target = F.normalize(target, p=2, dim=-1)
    return (1.0 - (prediction * target).sum(dim=-1)).pow(3).mean()


class GraphConvolution(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float, activation):
        super().__init__()
        self.dropout = dropout
        self.activation = activation
        self.weight = nn.Parameter(torch.empty(input_dim, output_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        features = F.dropout(features, self.dropout, self.training)
        return self.activation(torch.sparse.mm(adjacency, features @ self.weight))


class EdgeDecoder(nn.Module):
    def forward(self, latent: torch.Tensor, edge_mask: torch.Tensor) -> torch.Tensor:
        row, column = edge_mask.coalesce().indices()
        return torch.sum(latent[row] * latent[column], dim=1)


class DiSTSpatialNetwork(nn.Module):
    def __init__(self, input_dim: int, dec_clusters: int = 10):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64, momentum=0.01, eps=0.001),
            nn.ELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 16),
            nn.BatchNorm1d(16, momentum=0.01, eps=0.001),
            nn.ELU(),
            nn.Dropout(0.2),
        )
        self.feature_decoder = GraphConvolution(32, input_dim, 0.2, lambda value: value)
        self.gcn_hidden = GraphConvolution(16, 64, 0.2, F.relu)
        self.gcn_mean = GraphConvolution(64, 16, 0.2, lambda value: value)
        self.gcn_log_scale = GraphConvolution(64, 16, 0.2, lambda value: value)
        self.edge_decoder = EdgeDecoder()
        self.cluster_centers = nn.Parameter(torch.empty(dec_clusters, 32))
        nn.init.xavier_normal_(self.cluster_centers)
        self.mask_token = nn.Parameter(torch.zeros(1, input_dim))

    def forward(self, features: torch.Tensor, adjacency: torch.Tensor):
        permutation = torch.randperm(features.shape[0], device=features.device)
        masked_nodes = permutation[: int(0.8 * features.shape[0])]
        masked_features = features.clone()
        masked_features[masked_nodes] += self.mask_token

        encoded_features = self.encoder(masked_features)
        hidden = self.gcn_hidden(encoded_features, adjacency)
        mean = self.gcn_mean(hidden, adjacency)
        log_scale = self.gcn_log_scale(hidden, adjacency)
        graph_latent = mean + torch.randn_like(log_scale) * torch.exp(log_scale) if self.training else mean
        latent = torch.cat([encoded_features, graph_latent], dim=1)
        reconstruction = self.feature_decoder(latent, adjacency)

        assignment = 1.0 / (
            1.0 + torch.sum((latent.unsqueeze(1) - self.cluster_centers) ** 2, dim=2)
        )
        assignment = assignment / assignment.sum(dim=1, keepdim=True)
        self_loss = scaled_cosine_error(reconstruction[masked_nodes], masked_features[masked_nodes])
        return latent, mean, log_scale, reconstruction, assignment, self_loss


def target_distribution(assignment: torch.Tensor) -> torch.Tensor:
    weight = assignment**2 / assignment.sum(dim=0)
    return weight / weight.sum(dim=1, keepdim=True)


class DiSTTrainer:
    def __init__(self, features: np.ndarray, graph: dict, settings: dict, device: torch.device):
        self.device = device
        self.features = torch.from_numpy(features.copy()).float().to(device)
        self.adjacency = graph["adj_norm"].to(device)
        self.adjacency_label = graph["adj_label"].to(device)
        self.norm_value = graph["norm_value"]
        self.settings = settings
        self.model = DiSTSpatialNetwork(
            self.features.shape[1], dec_clusters=settings["dec_initial_clusters"]
        ).to(device)
        self.edge_mask: torch.Tensor | None = None

    def _make_edge_mask(self) -> torch.Tensor:
        row, column = self.adjacency_label.indices()
        negatives = []
        for node in range(self.features.shape[0]):
            neighbors = column[torch.where(row == node)[0]]
            total_indices = torch.arange(self.features.shape[0], dtype=torch.float32).to(self.device)
            non_neighbors = total_indices[~torch.isin(total_indices, neighbors)]
            permutation = torch.randperm(len(non_neighbors), dtype=torch.float32).to(self.device)
            negatives.append(permutation[: len(neighbors)])
        negative_row = torch.repeat_interleave(row, 1)
        negative_column = torch.cat(negatives)
        indices = torch.cat(
            [self.adjacency_label.indices(), torch.stack([negative_row, negative_column]).long()], dim=1
        )
        values = torch.cat(
            [self.adjacency_label.values(), torch.zeros(len(negative_row), device=self.device)]
        )
        return torch.sparse_coo_tensor(
            indices, values, self.adjacency_label.shape, device=self.device
        ).coalesce()

    def _forward_losses(self):
        latent, mean, log_scale, reconstruction, assignment, self_loss = self.model(
            self.features, self.adjacency
        )
        if self.edge_mask is None:
            self.edge_mask = self._make_edge_mask()
        edge_prediction = self.model.edge_decoder(latent, self.edge_mask)
        graph_loss = self.norm_value * F.binary_cross_entropy_with_logits(
            edge_prediction, self.edge_mask.values()
        )
        graph_loss += -0.5 / self.features.shape[0] * torch.mean(
            torch.sum(1 + 2 * log_scale - mean.pow(2) - log_scale.exp().pow(2), dim=1)
        )
        feature_loss = F.mse_loss(reconstruction, self.features)
        return latent, assignment, graph_loss, feature_loss, self_loss

    @torch.no_grad()
    def latent(self) -> np.ndarray:
        self.model.eval()
        latent, _, _, _, _, _ = self.model(self.features, self.adjacency)
        return latent.cpu().numpy()

    def train(self) -> np.ndarray:
        cfg = self.settings
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        for _ in range(cfg["pretrain_epochs"]):
            self.model.train()
            optimizer.zero_grad()
            _, _, graph_loss, feature_loss, self_loss = self._forward_losses()
            loss = (
                cfg["feature_reconstruction_weight"] * feature_loss
                + cfg["graph_reconstruction_weight"] * graph_loss
                + cfg["self_reconstruction_weight"] * self_loss
            )
            loss.backward()
            optimizer.step()

        initial_latent = self.latent()
        initializer = KMeans(
            n_clusters=cfg["dec_initial_clusters"],
            n_init=cfg["dec_initial_clusters"] * 2,
            random_state=42,
        ).fit(initial_latent)
        self.model.cluster_centers.data = torch.tensor(
            initializer.cluster_centers_, dtype=torch.float32, device=self.device
        )

        target = None
        for epoch in range(cfg["dec_epochs"]):
            if epoch % cfg["dec_interval"] == 0:
                self.model.eval()
                with torch.no_grad():
                    _, _, _, _, assignment, _ = self.model(self.features, self.adjacency)
                    target = target_distribution(assignment).cpu()
            self.model.train()
            optimizer.zero_grad()
            _, assignment, graph_loss, feature_loss, _ = self._forward_losses()
            kl_loss = F.kl_div(assignment.log(), torch.tensor(target).to(self.device))
            loss = (
                cfg["graph_reconstruction_weight"] * graph_loss
                + cfg["dec_kl_weight"] * kl_loss
                + cfg["feature_reconstruction_weight"] * feature_loss
            )
            loss.backward()
            optimizer.step()
        return self.latent()
