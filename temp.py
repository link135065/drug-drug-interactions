"""Simplified GCN and GraphSAGE models with shared node-input modes."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv, SAGEConv

InputMode = Literal["embeddings", "features", "both"]
LATENT_DIM = 128
TARGET_PROTEIN_EMBEDDING_DIM = 32


class NodeInput(nn.Module):
    """Produce a latent_dim-wide node matrix from embeddings, features, or both."""

    def __init__(
        self,
        num_nodes: int,
        feature_dim: int | None = None,
        input_mode: InputMode = "embeddings",
        latent_dim: int = LATENT_DIM,
        xavier_init: bool = False,
        num_target_proteins: int = 0,
        target_embedding_dim: int = TARGET_PROTEIN_EMBEDDING_DIM,
    ) -> None:
        super().__init__()
        self.input_mode = input_mode

        if input_mode in ("embeddings", "both"):
            self.embedding = nn.Embedding(num_nodes, latent_dim)
            if xavier_init:
                nn.init.xavier_uniform_(self.embedding.weight)

        if input_mode in ("features", "both"):
            if not feature_dim or feature_dim < 1:
                raise ValueError(f"{input_mode} mode requires feature_dim >= 1.")
            proj_dim = feature_dim + (latent_dim if input_mode == "both" else 0)

            if num_target_proteins > 0:
                self.target_emb = nn.Embedding(
                    num_target_proteins + 1, target_embedding_dim, padding_idx=0
                )
                proj_dim += target_embedding_dim + 1

            self.proj = nn.Linear(proj_dim, latent_dim)

    def _pool_targets(
        self, features: torch.Tensor, target_indices: torch.Tensor | None
    ) -> torch.Tensor:
        if not hasattr(self, "target_emb"):
            if target_indices is not None:
                raise ValueError("Target indices passed without a target embedding table.")
            return features
        if target_indices is None or target_indices.ndim != 2 or target_indices.size(0) != features.size(0):
            raise ValueError("target_protein_indices must be a 2D tensor matching node_features rows.")

        mask = target_indices.ne(0)
        vecs = self.target_emb(target_indices)
        mask_f = mask.unsqueeze(-1).to(vecs.dtype)
        pooled = (vecs * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        has_target = mask.any(dim=1, keepdim=True).to(vecs.dtype)
        return torch.cat((features, pooled, has_target), dim=-1)

    def forward(
        self,
        node_features: torch.Tensor | None = None,
        target_protein_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.input_mode == "embeddings":
            return self.embedding.weight
        if node_features is None:
            raise ValueError(f"{self.input_mode} mode requires node_features.")

        feats = self._pool_targets(node_features, target_protein_indices)
        if self.input_mode == "both":
            feats = torch.cat((self.embedding.weight, feats), dim=-1)
        return self.proj(feats)


class TwoLayerEncoder(nn.Module):
    """Unified 2-layer GNN encoder for GCN and GraphSAGE."""

    def __init__(
        self,
        arch: Literal["gcn", "sage"],
        node_input: NodeInput,
        dropout: float,
        latent_dim: int = LATENT_DIM,
    ) -> None:
        super().__init__()
        self.node_input = node_input
        self.dropout = dropout
        use_bn = arch == "sage"

        self.conv1 = SAGEConv(latent_dim, latent_dim) if use_bn else GCNConv(latent_dim, latent_dim, cached=True)
        self.conv2 = SAGEConv(latent_dim, latent_dim) if use_bn else GCNConv(latent_dim, latent_dim, cached=True)
        self.norm1 = nn.BatchNorm1d(latent_dim) if use_bn else nn.Identity()
        self.norm2 = nn.BatchNorm1d(latent_dim) if use_bn else nn.Identity()

    def forward(
        self,
        edge_index: torch.Tensor,
        node_features: torch.Tensor | None = None,
        target_protein_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.node_input(node_features, target_protein_indices)
        x = F.relu(self.norm1(self.conv1(x, edge_index)))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.norm2(self.conv2(x, edge_index))


class DotProductDecoder(nn.Module):
    def forward(self, h: torch.Tensor, edge_pairs: torch.Tensor) -> torch.Tensor:
        src, dst = edge_pairs.unbind(dim=-1)
        return (h[src] * h[dst]).sum(dim=-1)


class MLPDecoder(nn.Module):
    def __init__(self, latent_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 1),
        )

    def forward(self, h: torch.Tensor, edge_pairs: torch.Tensor) -> torch.Tensor:
        src, dst = edge_pairs.unbind(dim=-1)
        return self.network(h[src] * h[dst]).squeeze(-1)


class LinkPredictionModel(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder


def build_model(
    model_name: Literal["gcn", "sage"],
    num_nodes: int,
    feature_dim: int | None = None,
    input_mode: InputMode = "embeddings",
    dropout: float = 0.6,
    num_target_proteins: int = 0,
    target_embedding_dim: int = TARGET_PROTEIN_EMBEDDING_DIM,
) -> LinkPredictionModel:
    if model_name not in ("gcn", "sage"):
        raise ValueError(f"Unknown model name: {model_name}")

    node_input = NodeInput(
        num_nodes=num_nodes,
        feature_dim=feature_dim,
        input_mode=input_mode,
        xavier_init=(model_name == "sage"),
        num_target_proteins=num_target_proteins,
        target_embedding_dim=target_embedding_dim,
    )
    encoder = TwoLayerEncoder(model_name, node_input, dropout)
    decoder = MLPDecoder(LATENT_DIM, dropout) if model_name == "sage" else DotProductDecoder()
    return LinkPredictionModel(encoder, decoder)

