import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import torch
from torch import nn
from ogb.linkproppred import Evaluator, LinkPropPredDataset
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.utils import negative_sampling, to_undirected
from sklearn.metrics import average_precision_score, roc_auc_score


PROJECT_DIR = Path(__file__).resolve().parent


def load_graph_data(raw_dir: str | Path | None = None) -> Data:
    """Load the raw ogbl-ddi edge list and node count from compressed CSV files."""
    if raw_dir is None:
        raw_dir = PROJECT_DIR / "dataset" / "ogbl_ddi" / "raw"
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


def _add_enriched_edges(data: Data, enriched_edges_path: str | Path) -> Data:
    metadata_fields = (
        "source_drugbank_id",
        "target_drugbank_id",
        "source_name",
        "target_name",
        "descriptions",
    )
    metadata = {field: [] for field in metadata_fields}
    enrichment_mask = torch.zeros(data.edge_index.size(1), dtype=torch.bool)

    with Path(enriched_edges_path).open("r", encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file)
        row = next(rows, None)
        for edge_position, edge in enumerate(data.edge_index.T.numpy()):
            source, target = int(edge[0]), int(edge[1])
            if row is not None and (
                int(row["source_node_id"]), int(row["target_node_id"])
            ) == (source, target):
                for field in metadata_fields:
                    metadata[field].append(row[field] or None)
                enrichment_mask[edge_position] = True
                row = next(rows, None)
            else:
                for field in metadata_fields:
                    metadata[field].append(None)

    if row is not None:
        raise ValueError(
            "Enriched edge rows are not aligned with the raw edge order or contain "
            "edges that are not in the base graph."
        )

    data.edge_enrichment_mask = enrichment_mask
    for field, values in metadata.items():
        setattr(data, f"edge_{field}", values)
    return data


def _add_enriched_nodes(data: Data, enriched_nodes_path: str | Path) -> Data:
    metadata_fields = (
        "drugbank_id",
        "name",
        "pubchem_cid",
        "isomeric_smiles",
        "canonical_smiles",
        "inchi",
        "inchikey",
    )
    metadata: dict[str, list[str | int | None]] = {
        field: [None] * data.num_nodes for field in metadata_fields
    }

    with Path(enriched_nodes_path).open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            node_id = int(row["node_id"])
            if not 0 <= node_id < data.num_nodes:
                raise ValueError(f"Enriched node ID {node_id} is outside the base graph.")
            if metadata["drugbank_id"][node_id] is not None:
                raise ValueError(f"Duplicate enriched row for node ID {node_id}.")
            for field in metadata_fields:
                value = row[field] or None
                if field == "pubchem_cid" and value is not None:
                    metadata[field][node_id] = int(value)
                else:
                    metadata[field][node_id] = value

    if any(value is None for value in metadata["drugbank_id"]):
        raise ValueError("Enriched node data must contain exactly one row for every base node.")

    for field, values in metadata.items():
        setattr(data, f"node_{field}", values)
    return data


def load_graph_data_with_enriched_edges(
    raw_dir: str | Path | None = None,
    enriched_edges_path: str | Path | None = None,
) -> Data:
    """Load the base graph and attach CSV edge metadata in raw-edge order.

    The enriched CSV is produced by iterating over the raw edge file, so rows
    are aligned by their endpoint IDs. A boolean mask identifies raw edges for
    which no enriched row was available.
    """
    if enriched_edges_path is None:
        enriched_edges_path = PROJECT_DIR / "enriched_edges.csv"
    return _add_enriched_edges(load_graph_data(raw_dir), enriched_edges_path)


def load_graph_data_with_enriched_nodes(
    raw_dir: str | Path | None = None,
    enriched_nodes_path: str | Path | None = None,
) -> Data:
    """Load the base graph and attach enriched node metadata by node ID."""
    if enriched_nodes_path is None:
        enriched_nodes_path = PROJECT_DIR / "enriched_nodes.csv"
    return _add_enriched_nodes(load_graph_data(raw_dir), enriched_nodes_path)


def load_graph_data_with_all_enriched_data(
    raw_dir: str | Path | None = None,
    enriched_nodes_path: str | Path | None = None,
    enriched_edges_path: str | Path | None = None,
) -> Data:
    """Load the base graph with both node and edge enrichment metadata."""
    if enriched_nodes_path is None:
        enriched_nodes_path = PROJECT_DIR / "enriched_nodes.csv"
    if enriched_edges_path is None:
        enriched_edges_path = PROJECT_DIR / "enriched_edges.csv"
    data = load_graph_data(raw_dir)
    _add_enriched_nodes(data, enriched_nodes_path)
    return _add_enriched_edges(data, enriched_edges_path)


class GraphNeuralNetwork(nn.Module):
    """A two-layer GCN whose dot products score candidate DDI links."""

    def __init__(self, num_nodes: int, embedding_dim: int = 128, hidden_dim: int = 128, output_dim: int = 128) -> None:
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

def score_hits_at_k(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    k: int,
) -> tuple[float, float, float]:
    """Return Hits@k, precision@k, and recall@k for the scored candidates."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if positive_scores.numel() == 0:
        raise ValueError("At least one positive score is required.")
    if negative_scores.numel() < k:
        raise ValueError(f"Hits@{k} requires at least {k} negatives.")

    negative_threshold = torch.topk(negative_scores, k).values[-1]
    hits_at_k = float(
        (positive_scores > negative_threshold).float().mean().item()
    )

    candidate_scores = torch.cat((positive_scores, negative_scores))
    top_k_indices = torch.topk(candidate_scores, k).indices
    true_positives_at_k = int((top_k_indices < positive_scores.numel()).sum().item())
    precision_at_k = true_positives_at_k / k
    recall_at_k = true_positives_at_k / positive_scores.numel()
    return hits_at_k, precision_at_k, recall_at_k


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

evaluator = Evaluator(name="ogbl-ddi")

def main(epochs: int = 100, seed: int = 42) -> None:
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    torch.manual_seed(seed)
    for data_method in (
        load_graph_data,
        load_graph_data_with_enriched_nodes,
    ):
        data = data_method()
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
            positive_scores = score_edges(node_embeddings, test_positive).cpu()
            negative_scores = score_edges(node_embeddings, test_negative).cpu()
        test_labels = np.concatenate(
            (
                np.ones(test_positive.size(1), dtype=np.int64),
                np.zeros(test_negative.size(1), dtype=np.int64),
            )
        )
        test_scores = torch.cat((positive_scores, negative_scores)).numpy()

        print(f"\nGraph: {data.num_nodes:,} nodes, {num_edges:,} undirected positive edges")
        print(
            f"Split: {train_positive.size(1):,} train edges, "
            f"{test_positive.size(1):,} test edges"
        )
        print(f"Test ROC-AUC: {roc_auc_score(test_labels, test_scores):.4f}")
        print(f"Test average precision: {average_precision_score(test_labels, test_scores):.4f}")


        result = evaluator.eval({
            "y_pred_pos": positive_scores,
            "y_pred_neg": negative_scores,
        })
        print(f"Test OGB Hits@20: {result['hits@20']:.4f}")

        for k in (20, 50, 100):
            hits_at_k, precision_at_k, recall_at_k = score_hits_at_k(
                positive_scores, negative_scores, k
            )
            print(
                f"Test Hits@{k}: {hits_at_k:.4f} | "
                f"Precision@{k}: {precision_at_k:.4f} | "
                f"Recall@{k}: {recall_at_k:.4f}"
            )
        print("\n \n")
        print("-" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate a GCN for DDI link prediction.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the split and training.")
    arguments = parser.parse_args()
    main(epochs=arguments.epochs, seed=arguments.seed)
