"""Import-safe GCN and GraphSAGE models with shared node-input modes."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv, SAGEConv


InputMode = Literal["embeddings", "features", "both"]
ModelName = Literal["gcn", "sage", "sage-mean", "sage-pool", "sage-lstm"]
SAGEAggregation = Literal["mean", "pool", "lstm"]
LATENT_DIM = 64
TARGET_PROTEIN_EMBEDDING_DIM = 32


class NodeInput(nn.Module):
    """Produce a 128-wide input from embeddings, features, or their combination."""

    def __init__(
        self,
        num_nodes: int,
        feature_dim: int | None,
        input_mode: InputMode,
        latent_dim: int = LATENT_DIM,
        xavier_init: bool = False,
        num_target_proteins: int = 0,
        target_embedding_dim: int = TARGET_PROTEIN_EMBEDDING_DIM,
    ) -> None:
        super().__init__()
        self.input_mode = input_mode
        self.embedding: nn.Embedding | None = None
        self.feature_projection: nn.Linear | None = None
        self.target_protein_embedding: nn.Embedding | None = None

        # A learned table represents each drug by ID; feature-only mode omits it.
        if input_mode in ("embeddings", "both"):
            self.embedding = nn.Embedding(num_nodes, latent_dim)
            if xavier_init:
                nn.init.xavier_uniform_(self.embedding.weight)
        if input_mode in ("features", "both"):
            if feature_dim is None or feature_dim < 1:
                raise ValueError(f"{input_mode} input requires a positive feature_dim.")
            projection_input_dim = feature_dim
            if num_target_proteins < 0:
                raise ValueError("num_target_proteins must not be negative.")
            if num_target_proteins > 0:
                if target_embedding_dim < 1:
                    raise ValueError("target_embedding_dim must be positive.")
                self.target_protein_embedding = nn.Embedding(
                    num_target_proteins + 1,
                    target_embedding_dim,
                    padding_idx=0,
                )
                projection_input_dim += target_embedding_dim + 1
            if input_mode == "both":
                projection_input_dim += latent_dim
            # Map external features (or concatenated embedding+features) into
            # the fixed latent width expected by either GNN.
            self.feature_projection = nn.Linear(projection_input_dim, latent_dim)

    def forward(
        self,
        node_features: torch.Tensor | None,
        target_protein_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.input_mode == "embeddings":
            if self.embedding is None:
                raise RuntimeError("Embedding-only input is missing its embedding table.")
            return self.embedding.weight

        if node_features is None:
            raise ValueError(f"{self.input_mode} input requires node features.")
        if self.feature_projection is None:
            raise RuntimeError(f"{self.input_mode} input is missing its projection layer.")

        if self.target_protein_embedding is not None:
            if target_protein_indices is None:
                raise ValueError(
                    f"{self.input_mode} input requires target-protein indices."
                )
            if target_protein_indices.ndim != 2:
                raise ValueError("Target-protein indices must be a 2D tensor.")
            if target_protein_indices.size(0) != node_features.size(0):
                raise ValueError(
                    "Target-protein indices must have one row per node feature."
                )
            target_mask = target_protein_indices.ne(0)
            target_vectors = self.target_protein_embedding(target_protein_indices)
            target_mask_float = target_mask.unsqueeze(-1).to(target_vectors.dtype)
            target_counts = target_mask_float.sum(dim=1).clamp_min(1.0)
            pooled_targets = (target_vectors * target_mask_float).sum(dim=1)
            pooled_targets = pooled_targets / target_counts
            has_target = target_mask.any(dim=1, keepdim=True).to(target_vectors.dtype)
            node_features = torch.cat(
                (node_features, pooled_targets, has_target),
                dim=-1,
            )
        elif target_protein_indices is not None:
            raise ValueError(
                "Target-protein indices were provided without a target embedding table."
            )

        if self.input_mode == "features":
            return self.feature_projection(node_features)
        if self.embedding is None:
            raise RuntimeError("Combined input is missing its embedding table.")
        return self.feature_projection(
            torch.cat((self.embedding.weight, node_features), dim=-1)
        )


class GCNEncoder(nn.Module):
    """Two GCN message-passing layers with tunable hidden-layer dropout."""

    def __init__(
        self,
        num_nodes: int,
        feature_dim: int | None,
        input_mode: InputMode,
        dropout: float,
        latent_dim: int = LATENT_DIM,
        num_target_proteins: int = 0,
        target_embedding_dim: int = TARGET_PROTEIN_EMBEDDING_DIM,
    ) -> None:
        super().__init__()
        self.node_input = NodeInput(
            num_nodes,
            feature_dim,
            input_mode,
            latent_dim,
            num_target_proteins=num_target_proteins,
            target_embedding_dim=target_embedding_dim,
        )
        # The train graph is fixed, so cache its normalized sparse adjacency.
        self.conv1 = GCNConv(latent_dim, latent_dim, cached=True)
        self.conv2 = GCNConv(latent_dim, latent_dim, cached=True)
        self.dropout = dropout

    def forward(
        self,
        edge_index: torch.Tensor,
        node_features: torch.Tensor | None,
        target_protein_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.node_input(node_features, target_protein_indices)
        x = F.relu(self.conv1(x, edge_index))
        # Apply the searched dropout between message-passing layers.
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class SAGEEncoder(nn.Module):
    """Two GraphSAGE layers with configurable neighbor aggregation."""

    def __init__(
        self,
        num_nodes: int,
        feature_dim: int | None,
        input_mode: InputMode,
        dropout: float,
        latent_dim: int = LATENT_DIM,
        num_target_proteins: int = 0,
        target_embedding_dim: int = TARGET_PROTEIN_EMBEDDING_DIM,
        aggregation: SAGEAggregation = "mean",
    ) -> None:
        super().__init__()
        self.node_input = NodeInput(
            num_nodes,
            feature_dim,
            input_mode,
            latent_dim,
            xavier_init=True,
            num_target_proteins=num_target_proteins,
            target_embedding_dim=target_embedding_dim,
        )
        # Pooling SAGE projects each neighbor, then takes a feature-wise max.
        project_neighbors = aggregation == "pool"
        aggregation_operator = "max" if project_neighbors else aggregation
        self.conv1 = SAGEConv(
            latent_dim,
            latent_dim,
            aggr=aggregation_operator,
            project=project_neighbors,
        )
        self.bn1 = nn.BatchNorm1d(latent_dim)
        self.conv2 = SAGEConv(
            latent_dim,
            latent_dim,
            aggr=aggregation_operator,
            project=project_neighbors,
        )
        self.bn2 = nn.BatchNorm1d(latent_dim)
        self.dropout = dropout

    def forward(
        self,
        edge_index: torch.Tensor,
        node_features: torch.Tensor | None,
        target_protein_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.node_input(node_features, target_protein_indices)
        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        # Match the original GraphSAGE regularization point after its first layer.
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.bn2(self.conv2(x, edge_index))


class DotProductDecoder(nn.Module):
    """Use vector similarity as the GCN link score."""

    def forward(
        self, node_embeddings: torch.Tensor, edge_pairs: torch.Tensor
    ) -> torch.Tensor:
        source, target = edge_pairs.unbind(dim=-1)
        return (node_embeddings[source] * node_embeddings[target]).sum(dim=-1)


class MLPDecoder(nn.Module):
    """Learn a nonlinear link score from the endpoint-wise product."""

    def __init__(self, latent_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 1),
        )

    def forward(
        self, node_embeddings: torch.Tensor, edge_pairs: torch.Tensor
    ) -> torch.Tensor:
        source, target = edge_pairs.unbind(dim=-1)
        pair_features = node_embeddings[source] * node_embeddings[target]
        return self.network(pair_features).squeeze(-1)


class GCNModel(nn.Module):
    """GCN node encoder paired with the original dot-product scorer."""

    def __init__(
        self,
        num_nodes: int,
        feature_dim: int | None,
        input_mode: InputMode,
        dropout: float,
        num_target_proteins: int = 0,
        target_embedding_dim: int = TARGET_PROTEIN_EMBEDDING_DIM,
    ) -> None:
        super().__init__()
        self.encoder = GCNEncoder(
            num_nodes,
            feature_dim,
            input_mode,
            dropout,
            num_target_proteins=num_target_proteins,
            target_embedding_dim=target_embedding_dim,
        )
        self.decoder = DotProductDecoder()


class SAGEModel(nn.Module):
    """GraphSAGE node encoder paired with the original MLP scorer."""

    def __init__(
        self,
        num_nodes: int,
        feature_dim: int | None,
        input_mode: InputMode,
        dropout: float,
        num_target_proteins: int = 0,
        target_embedding_dim: int = TARGET_PROTEIN_EMBEDDING_DIM,
        aggregation: SAGEAggregation = "mean",
    ) -> None:
        super().__init__()
        self.encoder = SAGEEncoder(
            num_nodes,
            feature_dim,
            input_mode,
            dropout,
            num_target_proteins=num_target_proteins,
            target_embedding_dim=target_embedding_dim,
            aggregation=aggregation,
        )
        self.decoder = MLPDecoder(LATENT_DIM, dropout)


def build_model(
    model_name: ModelName,
    num_nodes: int,
    feature_dim: int,
    input_mode: InputMode,
    dropout: float,
    num_target_proteins: int = 0,
    target_embedding_dim: int = TARGET_PROTEIN_EMBEDDING_DIM,
) -> GCNModel | SAGEModel:
    if model_name == "gcn":
        return GCNModel(
            num_nodes,
            feature_dim,
            input_mode,
            dropout,
            num_target_proteins,
            target_embedding_dim,
        )
    if model_name in ("sage", "sage-mean", "sage-pool", "sage-lstm"):
        aggregation: SAGEAggregation
        if model_name == "sage-pool":
            aggregation = "pool"
        elif model_name == "sage-lstm":
            aggregation = "lstm"
        else:
            aggregation = "mean"
        return SAGEModel(
            num_nodes,
            feature_dim,
            input_mode,
            dropout,
            num_target_proteins,
            target_embedding_dim,
            aggregation,
        )
    raise ValueError(f"Unknown model name: {model_name}")
