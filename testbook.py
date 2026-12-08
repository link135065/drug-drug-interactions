"""Standalone feature-based GraphSAGE run using the notebook's OGB data.

Run the full official-split experiment with:
    python testbook.py

Set SMOKE_TEST = True below to run a short integration check instead.
"""

from __future__ import annotations

import csv
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ogb.linkproppred import Evaluator, LinkPropPredDataset
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import negative_sampling, to_undirected


PROJECT_ROOT = Path(__file__).resolve().parent
FINGERPRINT_BITS = 2048
MORGAN_RADIUS = 2
LATENT_DIM = 128
PROTEIN_EMBEDDING_DIM = 32
TRANSPORTER_EMBEDDING_DIM = 32
DROPOUT = 0.15
LEARNING_RATE = 0.0051
BATCH_SIZE = 65_536
MAX_EPOCHS = 100
VALIDATION_INTERVAL = 5
EARLY_STOPPING_CHECKS = 3
PREDICTION_BATCH_SIZE = 65_536
SMOKE_TRAIN_EDGES = 4_096
SMOKE_EVAL_EDGES = 256
SEED = 42
SMOKE_TEST = False
DATASET_ROOT = PROJECT_ROOT / "dataset"
FEATURE_CSV = PROJECT_ROOT / "enriched_nodes.csv"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "testbook"

RDLogger.DisableLog("rdApp.*")


@dataclass(frozen=True)
class NodeFeatures:
    fingerprints: torch.Tensor
    protein_indices: torch.Tensor
    transporter_indices: torch.Tensor
    protein_vocab: dict[str, int]
    transporter_vocab: dict[str, int]
    stats: dict[str, int]


def load_graph_data(dataset_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load OGB graph/splits while preserving compatibility with legacy pickles."""
    original_torch_load = torch.load

    def load_ogb_pickle(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = load_ogb_pickle
    try:
        dataset = LinkPropPredDataset(name="ogbl-ddi", root=str(dataset_root))
        graph_dict = dataset[0]
        split_edge = dataset.get_edge_split()
    finally:
        torch.load = original_torch_load
    return graph_dict, split_edge


def _is_missing(value: str | None) -> bool:
    cleaned = (value or "").strip()
    return not cleaned or cleaned.casefold() == "missing"


def _parse_annotation(value: str | None) -> set[str]:
    if _is_missing(value):
        return set()
    return {part.strip() for part in (value or "").split() if part.strip()}


def _build_padded_indices(
    values_by_node: list[set[str]],
) -> tuple[torch.Tensor, dict[str, int]]:
    vocabulary = {
        value: index + 1
        for index, value in enumerate(
            sorted({value for values in values_by_node for value in values})
        )
    }
    max_values = max((len(values) for values in values_by_node), default=0)
    indices = torch.zeros(
        (len(values_by_node), max(1, max_values)),
        dtype=torch.long,
    )
    for node_id, values in enumerate(values_by_node):
        for column, value in enumerate(sorted(values)):
            indices[node_id, column] = vocabulary[value]
    return indices, vocabulary


def load_node_features(
    csv_path: Path,
    num_nodes: int,
) -> NodeFeatures:
    """Create node-aligned Morgan fingerprints and separate annotation IDs."""
    fingerprints = np.zeros(
        (num_nodes, FINGERPRINT_BITS + 1),
        dtype=np.float32,
    )
    proteins_by_node: list[set[str]] = [set() for _ in range(num_nodes)]
    transporters_by_node: list[set[str]] = [set() for _ in range(num_nodes)]
    seen = np.zeros(num_nodes, dtype=np.bool_)
    smiles_available = 0
    smiles_missing = 0
    smiles_invalid = 0

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS,
        fpSize=FINGERPRINT_BITS,
        includeChirality=True,
    )

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required_columns = {
            "node_id",
            "isomeric_smiles",
            "canonical_smiles",
            "target",
            "transporter",
        }
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"{csv_path} is missing required columns: {sorted(missing_columns)}."
            )

        for row_number, row in enumerate(reader, start=2):
            node_id = int(row["node_id"])
            if not 0 <= node_id < num_nodes:
                raise ValueError(
                    f"Row {row_number} has node_id {node_id} outside [0, {num_nodes})."
                )
            if seen[node_id]:
                raise ValueError(f"{csv_path} contains duplicate node_id {node_id}.")
            seen[node_id] = True

            smiles = row["isomeric_smiles"].strip()
            if _is_missing(smiles):
                smiles = row["canonical_smiles"].strip()
            if _is_missing(smiles):
                fingerprints[node_id, -1] = 1.0
                smiles_missing += 1
            else:
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None:
                    fingerprints[node_id, -1] = 1.0
                    smiles_invalid += 1
                else:
                    fingerprint = generator.GetFingerprint(molecule)
                    fingerprints[node_id, :FINGERPRINT_BITS] = np.fromiter(
                        (bit == "1" for bit in fingerprint.ToBitString()),
                        dtype=np.float32,
                        count=FINGERPRINT_BITS,
                    )
                    smiles_available += 1

            proteins_by_node[node_id] = _parse_annotation(row.get("target"))
            transporters_by_node[node_id] = _parse_annotation(
                row.get("transporter")
            )

    missing_nodes = np.flatnonzero(~seen)
    if missing_nodes.size:
        raise ValueError(
            f"{csv_path} is missing {missing_nodes.size} node IDs; "
            f"first missing IDs: {missing_nodes[:10].tolist()}."
        )
    if not np.isfinite(fingerprints).all():
        raise ValueError("Generated Morgan features contain non-finite values.")

    protein_indices, protein_vocab = _build_padded_indices(proteins_by_node)
    transporter_indices, transporter_vocab = _build_padded_indices(
        transporters_by_node
    )
    stats = {
        "num_nodes": num_nodes,
        "smiles_available": smiles_available,
        "smiles_missing": smiles_missing,
        "smiles_invalid": smiles_invalid,
        "nodes_with_targets": sum(bool(values) for values in proteins_by_node),
        "unique_targets": len(protein_vocab),
        "nodes_with_transporters": sum(
            bool(values) for values in transporters_by_node
        ),
        "unique_transporters": len(transporter_vocab),
    }
    return NodeFeatures(
        fingerprints=torch.from_numpy(fingerprints),
        protein_indices=protein_indices,
        transporter_indices=transporter_indices,
        protein_vocab=protein_vocab,
        transporter_vocab=transporter_vocab,
        stats=stats,
    )


class NotebookNodeInput(nn.Module):
    """Project chemistry plus separate pooled target/transporter vectors."""

    def __init__(
        self,
        feature_dim: int,
        num_proteins: int,
        num_transporters: int,
    ) -> None:
        super().__init__()
        self.protein_embedding = nn.Embedding(
            num_proteins + 1,
            PROTEIN_EMBEDDING_DIM,
            padding_idx=0,
        )
        self.transporter_embedding = nn.Embedding(
            num_transporters + 1,
            TRANSPORTER_EMBEDDING_DIM,
            padding_idx=0,
        )
        combined_dim = (
            feature_dim
            + PROTEIN_EMBEDDING_DIM
            + 1
            + TRANSPORTER_EMBEDDING_DIM
            + 1
        )
        self.projection = nn.Linear(combined_dim, LATENT_DIM)

    @staticmethod
    def _mean_pool(
        embedding: nn.Embedding,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = indices.ne(0)
        vectors = embedding(indices)
        float_mask = mask.unsqueeze(-1).to(vectors.dtype)
        pooled = (vectors * float_mask).sum(dim=1)
        pooled = pooled / float_mask.sum(dim=1).clamp_min(1.0)
        present = mask.any(dim=1, keepdim=True).to(vectors.dtype)
        return pooled, present

    def forward(
        self,
        fingerprints: torch.Tensor,
        protein_indices: torch.Tensor,
        transporter_indices: torch.Tensor,
    ) -> torch.Tensor:
        proteins, has_protein = self._mean_pool(
            self.protein_embedding,
            protein_indices,
        )
        transporters, has_transporter = self._mean_pool(
            self.transporter_embedding,
            transporter_indices,
        )
        inputs = torch.cat(
            (
                fingerprints,
                proteins,
                has_protein,
                transporters,
                has_transporter,
            ),
            dim=-1,
        )
        return self.projection(inputs)


class GraphSAGEEncoder(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        num_proteins: int,
        num_transporters: int,
    ) -> None:
        super().__init__()
        self.node_input = NotebookNodeInput(
            feature_dim,
            num_proteins,
            num_transporters,
        )
        self.conv1 = SAGEConv(LATENT_DIM, LATENT_DIM)
        self.norm1 = nn.BatchNorm1d(LATENT_DIM)
        self.conv2 = SAGEConv(LATENT_DIM, LATENT_DIM)
        self.norm2 = nn.BatchNorm1d(LATENT_DIM)

    def forward(
        self,
        edge_index: torch.Tensor,
        fingerprints: torch.Tensor,
        protein_indices: torch.Tensor,
        transporter_indices: torch.Tensor,
    ) -> torch.Tensor:
        x = self.node_input(
            fingerprints,
            protein_indices,
            transporter_indices,
        )
        x = F.relu(self.norm1(self.conv1(x, edge_index)))
        x = F.dropout(x, p=DROPOUT, training=self.training)
        return self.norm2(self.conv2(x, edge_index))


class GraphSAGEModel(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        num_proteins: int,
        num_transporters: int,
    ) -> None:
        super().__init__()
        self.encoder = GraphSAGEEncoder(
            feature_dim,
            num_proteins,
            num_transporters,
        )
        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, LATENT_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(LATENT_DIM, 1),
        )

    def score(
        self,
        node_embeddings: torch.Tensor,
        edge_pairs: torch.Tensor,
    ) -> torch.Tensor:
        source, target = edge_pairs.unbind(dim=-1)
        pair_features = node_embeddings[source] * node_embeddings[target]
        return self.decoder(pair_features).squeeze(-1)


def _edge_pairs(value: Any, name: str) -> torch.Tensor:
    edges = torch.as_tensor(value, dtype=torch.long, device="cpu")
    if edges.ndim != 2 or edges.size(1) != 2:
        raise ValueError(
            f"{name} must have shape [num_edges, 2], got {tuple(edges.shape)}."
        )
    return edges.contiguous()


@torch.no_grad()
def evaluate(
    model: GraphSAGEModel,
    edge_index: torch.Tensor,
    positive_edges: torch.Tensor,
    negative_edges: torch.Tensor,
    features: NodeFeatures,
    device: torch.device,
    evaluator: Evaluator,
) -> tuple[float, float]:
    model.eval()
    fingerprints = features.fingerprints.to(device)
    protein_indices = features.protein_indices.to(device)
    transporter_indices = features.transporter_indices.to(device)
    node_embeddings = model.encoder(
        edge_index,
        fingerprints,
        protein_indices,
        transporter_indices,
    )

    def predict(edges: torch.Tensor) -> torch.Tensor:
        scores: list[torch.Tensor] = []
        for start in range(0, edges.size(0), PREDICTION_BATCH_SIZE):
            batch = edges[start : start + PREDICTION_BATCH_SIZE].to(device)
            scores.append(model.score(node_embeddings, batch).cpu())
        return torch.cat(scores)

    positive_scores = predict(positive_edges)
    negative_scores = predict(negative_edges)
    hits20 = float(
        evaluator.eval(
            {
                "y_pred_pos": positive_scores,
                "y_pred_neg": negative_scores,
            }
        )["hits@20"]
    )
    if negative_scores.numel() < 50:
        raise ValueError(
            f"Hits@50 requires at least 50 negatives; got {negative_scores.numel()}."
        )
    threshold50 = torch.topk(negative_scores, 50).values[-1]
    hits50 = float((positive_scores > threshold50).float().mean().item())
    return hits20, hits50


def train_epoch(
    model: GraphSAGEModel,
    train_edges: torch.Tensor,
    train_edge_index: torch.Tensor,
    features: NodeFeatures,
    optimizer: torch.optim.Optimizer,
    loader_generator: torch.Generator,
    device: torch.device,
) -> float:
    model.train()
    loader = DataLoader(
        train_edges,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
    )
    edge_index = train_edge_index.to(device)
    fingerprints = features.fingerprints.to(device)
    protein_indices = features.protein_indices.to(device)
    transporter_indices = features.transporter_indices.to(device)
    total_loss = 0.0

    for positive_batch in loader:
        positive_batch = positive_batch.to(device)
        negative_count = positive_batch.size(0)
        requested_negative_count = negative_count + negative_count % 2
        negative_edge_index = negative_sampling(
            edge_index=train_edge_index,
            num_nodes=features.fingerprints.size(0),
            num_neg_samples=requested_negative_count,
            force_undirected=True,
        )
        negative_batch = (
            negative_edge_index[:, :negative_count].t().contiguous().to(device)
        )
        if negative_batch.size(0) != positive_batch.size(0):
            raise RuntimeError(
                f"Sampled {negative_batch.size(0)} negatives for "
                f"{positive_batch.size(0)} positives."
            )
        optimizer.zero_grad()
        node_embeddings = model.encoder(
            edge_index,
            fingerprints,
            protein_indices,
            transporter_indices,
        )
        positive_logits = model.score(node_embeddings, positive_batch)
        negative_logits = model.score(node_embeddings, negative_batch)
        loss = F.binary_cross_entropy_with_logits(
            positive_logits,
            torch.ones_like(positive_logits),
        ) + F.binary_cross_entropy_with_logits(
            negative_logits,
            torch.zeros_like(negative_logits),
        )
        if not torch.isfinite(loss).item():
            raise RuntimeError("GraphSAGE training produced a non-finite loss.")
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())

    if len(loader) == 0:
        raise RuntimeError("Training split contains no positive edges.")
    return total_loss / len(loader)


def run() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    graph_dict, split_edge = load_graph_data(DATASET_ROOT)
    num_nodes = int(graph_dict["num_nodes"])
    train_edges = _edge_pairs(split_edge["train"]["edge"], "train edges")
    valid_edges = _edge_pairs(split_edge["valid"]["edge"], "validation edges")
    valid_negatives = _edge_pairs(
        split_edge["valid"]["edge_neg"],
        "validation negative edges",
    )
    test_edges = _edge_pairs(split_edge["test"]["edge"], "test edges")
    test_negatives = _edge_pairs(split_edge["test"]["edge_neg"], "test negative edges")

    features = load_node_features(FEATURE_CSV, num_nodes)
    print(f"Loaded {num_nodes} nodes from {DATASET_ROOT}.")
    print(
        f"Split sizes: train={len(train_edges):,}, "
        f"valid={len(valid_edges):,}, test={len(test_edges):,}"
    )
    print(f"Node feature coverage: {features.stats}")

    train_edge_index = to_undirected(
        train_edges.t().contiguous(),
        num_nodes=num_nodes,
    )
    if SMOKE_TEST:
        train_edges = train_edges[: min(len(train_edges), SMOKE_TRAIN_EDGES)]
        train_edge_index = to_undirected(
            train_edges.t().contiguous(),
            num_nodes=num_nodes,
        )
        valid_edges = valid_edges[: min(len(valid_edges), SMOKE_EVAL_EDGES)]
        valid_negatives = valid_negatives[
            : min(len(valid_negatives), SMOKE_EVAL_EDGES)
        ]
        test_edges = test_edges[: min(len(test_edges), SMOKE_EVAL_EDGES)]
        test_negatives = test_negatives[: min(len(test_negatives), SMOKE_EVAL_EDGES)]
        print(
            "Smoke test enabled: using at most 4,096 training edges and "
            "256 evaluation pairs."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GraphSAGEModel(
        feature_dim=features.fingerprints.size(1),
        num_proteins=len(features.protein_vocab),
        num_transporters=len(features.transporter_vocab),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loader_generator = torch.Generator(device="cpu").manual_seed(SEED)
    evaluator = Evaluator(name="ogbl-ddi")

    best_valid_hits20 = float("-inf")
    best_valid_hits50 = 0.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_checks = 0
    epochs = 1 if SMOKE_TEST else MAX_EPOCHS
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        loss = train_epoch(
            model,
            train_edges,
            train_edge_index,
            features,
            optimizer,
            loader_generator,
            device,
        )
        should_validate = (
            SMOKE_TEST or epoch == 1 or epoch % VALIDATION_INTERVAL == 0
        )
        if not should_validate:
            print(
                f"Epoch {epoch:03d}/{epochs} | loss={loss:.4f} | "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
            continue

        valid_hits20, valid_hits50 = evaluate(
            model,
            train_edge_index,
            valid_edges,
            valid_negatives,
            features,
            device,
            evaluator,
        )
        print(
            f"Epoch {epoch:03d}/{epochs} | loss={loss:.4f} | "
            f"valid Hits@20={valid_hits20:.4f} | "
            f"valid Hits@50={valid_hits50:.4f} | "
            f"elapsed={time.perf_counter() - started:.1f}s",
            flush=True,
        )
        if valid_hits20 > best_valid_hits20:
            best_valid_hits20 = valid_hits20
            best_valid_hits50 = valid_hits50
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale_checks = 0
        else:
            stale_checks += 1
            if stale_checks >= EARLY_STOPPING_CHECKS:
                break

    if best_state is None:
        raise RuntimeError("Training ended without a validation-selected model.")
    model.load_state_dict(best_state)
    test_hits20, test_hits50 = evaluate(
        model,
        train_edge_index,
        test_edges,
        test_negatives,
        features,
        device,
        evaluator,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = OUTPUT_DIR / "best_graphsage_features.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "model": "sage",
            "input_mode": "features",
            "dropout": DROPOUT,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "seed": SEED,
            "best_epoch": best_epoch,
            "best_valid_hits20": best_valid_hits20,
            "best_valid_hits50": best_valid_hits50,
            "protein_vocab": features.protein_vocab,
            "transporter_vocab": features.transporter_vocab,
        },
        checkpoint_path,
    )
    print("--- Complete ---")
    print(
        f"Best validation (epoch {best_epoch}): "
        f"Hits@20={best_valid_hits20:.4f}, Hits@50={best_valid_hits50:.4f}"
    )
    print(
        f"Test at best validation: Hits@20={test_hits20:.4f}, "
        f"Hits@50={test_hits50:.4f}"
    )
    print(f"Saved checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    run()
