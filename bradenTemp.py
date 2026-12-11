import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import torch
from torch import nn
from ogb.linkproppred import Evaluator
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import negative_sampling, sort_edge_index, to_undirected
from sklearn.metrics import average_precision_score, roc_auc_score

from part2.data import load_ogb_ddi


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


def load_graph_data_with_enriched_nodes(
    raw_dir: str | Path | None = None,
    enriched_nodes_path: str | Path | None = None,
) -> Data:
    """Load the base graph and attach enriched node metadata by node ID."""
    if enriched_nodes_path is None:
        enriched_nodes_path = PROJECT_DIR / "enriched_nodes.csv"
    return _add_enriched_nodes(load_graph_data(raw_dir), enriched_nodes_path)


class GraphNeuralNetwork(nn.Module):
    """A two-layer GraphSAGE model whose dot products score candidate DDI links."""

    def __init__(self, num_nodes: int, aggr: str = "mean", embedding_dim: int = 128, hidden_dim: int = 128, output_dim: int = 128) -> None:
        super().__init__()
        self.node_embeddings = nn.Embedding(num_nodes, embedding_dim)
        self.conv1 = SAGEConv(embedding_dim, hidden_dim, aggr=aggr)
        self.conv2 = SAGEConv(hidden_dim, output_dim, aggr=aggr)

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
    ogb_split = load_ogb_ddi(PROJECT_DIR / "dataset")
    for aggregation in ("mean", "lstm"):

        train_positive = ogb_split.train_edges.t().contiguous()
        valid_positive = ogb_split.valid_edges.t().contiguous()
        test_positive = ogb_split.test_edges.t().contiguous()
        test_negative = ogb_split.test_negatives.t().contiguous()
        num_edges = (
            train_positive.size(1)
            + valid_positive.size(1)
            + test_positive.size(1)
        )
        all_known_edges = to_undirected(
            torch.cat(
                (
                    ogb_split.train_edges,
                    ogb_split.valid_edges,
                    ogb_split.test_edges,
                )
            ).t().contiguous(),
            num_nodes=ogb_split.num_nodes,
        )
        train_negative = sample_negative_edges(
            all_known_edges, ogb_split.num_nodes, train_positive.size(1)
        )
        if train_negative.size(1) != train_positive.size(1):
            raise RuntimeError("Could not sample enough training non-edges.")

        train_edge_index = to_undirected(train_positive, num_nodes=ogb_split.num_nodes)
        if aggregation == "lstm":
            train_edge_index = sort_edge_index(
                train_edge_index, sort_by_row=False
            )
        model = GraphNeuralNetwork(num_nodes=ogb_split.num_nodes, aggr=aggregation)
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

        print(f"\nGraph: {ogb_split.num_nodes:,} nodes, {num_edges:,} undirected positive edges")
        print(
            f"Official OGB split: {train_positive.size(1):,} train, "
            f"{valid_positive.size(1):,} validation, "
            f"{test_positive.size(1):,} test positive edges"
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate GraphSAGE for DDI link prediction.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the split and training.")
    arguments = parser.parse_args()
    main(epochs=arguments.epochs, seed=arguments.seed)
