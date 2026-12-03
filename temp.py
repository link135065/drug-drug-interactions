import gzip
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.utils import negative_sampling, to_undirected
from sklearn.metrics import average_precision_score, roc_auc_score


def load_graph_data(raw_dir: str | Path | None = None) -> Data:
    """Load the raw ogbl-ddi edge list and node count from compressed CSV files."""
    if raw_dir is None:
        raw_dir = Path(__file__).resolve().parent / "dataset" / "ogbl_ddi" / "raw"
    raw_dir = Path(raw_dir)

    with gzip.open(raw_dir / "num-node-list.csv.gz", "rt", encoding="utf-8") as file:
        num_nodes = int(file.read().strip())
    with gzip.open(raw_dir / "num-edge-list.csv.gz", "rt", encoding="utf-8") as file:
        expected_num_edges = int(file.read().strip())
    with gzip.open(raw_dir / "edge.csv.gz", "rt", encoding="utf-8") as file:
        edges = np.loadtxt(file, delimiter=",", dtype=np.int64, ndmin=2)

    if edges.shape != (expected_num_edges, 2):
        raise ValueError(
            f"Expected {expected_num_edges} two-column edges, found shape {edges.shape}"
        )
    if edges.size and (edges.min() < 0 or edges.max() >= num_nodes):
        raise ValueError(f"Edge endpoint is outside the valid node range [0, {num_nodes})")

    edge_index = torch.from_numpy(edges.T.copy()).long()
    return Data(edge_index=edge_index, num_nodes=num_nodes)


class GraphNeuralNetwork(nn.Module):
    """A two-layer GCN whose dot products score candidate DDI links."""

    def __init__(
        self,
        num_nodes: int,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        output_dim: int = 32,
    ) -> None:
        super().__init__()
        self.node_embeddings = nn.Embedding(num_nodes, embedding_dim)
        self.conv1 = GCNConv(embedding_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)

    def forward(self, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.node_embeddings.weight
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)


def score_edges(node_embeddings: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Score each edge by the dot product of its endpoint embeddings."""
    source, target = edge_index
    return (node_embeddings[source] * node_embeddings[target]).sum(dim=-1)


def sample_negative_edges(
    known_edges: torch.Tensor,
    num_nodes: int,
    count: int,
) -> torch.Tensor:
    """Sample exactly count non-edges while respecting PyG's undirected pairing."""
    requested_count = count + count % 2
    negatives = negative_sampling(
        known_edges,
        num_nodes=num_nodes,
        num_neg_samples=requested_count,
        force_undirected=True,
    )
    return negatives[:, :count]


def main(epochs: int = 20, seed: int = 42) -> None:
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    torch.manual_seed(seed)
    data = load_graph_data()
    # DDI relations are undirected; canonicalize pairs before splitting to prevent
    # a held-out edge's reverse direction from remaining in the training graph.
    positive_edges = torch.unique(torch.sort(data.edge_index, dim=0).values.T, dim=0).T
    num_edges = positive_edges.size(1)
    permutation = torch.randperm(num_edges)
    num_test_edges = max(1, int(num_edges * 0.2))
    test_indices = permutation[:num_test_edges]
    train_indices = permutation[num_test_edges:]
    train_positive = positive_edges[:, train_indices]
    test_positive = positive_edges[:, test_indices]

    # Exclude every known positive when sampling negatives, including held-out
    # positives, so that known DDIs are never mislabeled as non-edges.
    all_known_edges = to_undirected(positive_edges)
    train_negative = sample_negative_edges(
        all_known_edges, data.num_nodes, train_positive.size(1)
    )
    test_negative = sample_negative_edges(
        all_known_edges, data.num_nodes, test_positive.size(1)
    )
    if train_negative.size(1) != train_positive.size(1):
        raise RuntimeError("Could not sample enough training non-edges.")
    if test_negative.size(1) != test_positive.size(1):
        raise RuntimeError("Could not sample enough test non-edges.")

    train_edge_index = to_undirected(train_positive)
    model = GraphNeuralNetwork(num_nodes=data.num_nodes)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        node_embeddings = model(train_edge_index)
        positive_scores = score_edges(node_embeddings, train_positive)
        negative_scores = score_edges(node_embeddings, train_negative)
        scores = torch.cat((positive_scores, negative_scores))
        labels = torch.cat((torch.ones_like(positive_scores), torch.zeros_like(negative_scores)))
        loss = F.binary_cross_entropy_with_logits(scores, labels)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:>3}/{epochs} | train loss: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        node_embeddings = model(train_edge_index)
        test_scores = torch.cat(
            (
                score_edges(node_embeddings, test_positive),
                score_edges(node_embeddings, test_negative),
            )
        ).cpu().numpy()
    test_labels = np.concatenate(
        (
            np.ones(test_positive.size(1), dtype=np.int64),
            np.zeros(test_negative.size(1), dtype=np.int64),
        )
    )

    print(f"\nGraph: {data.num_nodes:,} nodes, {num_edges:,} undirected positive edges")
    print(
        f"Split: {train_positive.size(1):,} train edges, "
        f"{test_positive.size(1):,} test edges"
    )
    print(f"Test ROC-AUC: {roc_auc_score(test_labels, test_scores):.4f}")
    print(f"Test average precision: {average_precision_score(test_labels, test_scores):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate a GCN for DDI link prediction.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the split and training.")
    arguments = parser.parse_args()
    main(epochs=arguments.epochs, seed=arguments.seed)
