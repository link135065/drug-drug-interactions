import os
import shutil
import subprocess
import sys
from pathlib import Path

# 1. Copy dataset files into /kaggle/working and switch directory
DATASET_INPUT_DIR = Path("/kaggle/input/YOUR_DATASET_NAME")
WORKING_DIR = Path("/kaggle/working")

if DATASET_INPUT_DIR.exists():
    WORKING_DIR.mkdir(parents=True, exist_ok=True)
    for src in DATASET_INPUT_DIR.iterdir():
        dst = WORKING_DIR / src.name
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)

if WORKING_DIR.exists():
    os.chdir(WORKING_DIR)

# 2. Install required packages if missing
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "ogb", "rdkit", "torch_geometric"]
)

import csv
import math
import random
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from time import perf_counter
from typing import Any, Iterator, Literal

import numpy as np
import torch
from ogb.linkproppred import Evaluator, LinkPropPredDataset
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import negative_sampling, to_undirected


PROJECT_ROOT = Path.cwd()


# -------------------------------------------------------------------------------------
# Run Configuration (edit directly to change run parameters
# Currently set up to just run SAGE-Pool on Kaggle
# -------------------------------------------------------------------------------------
SplitName = Literal["benchmark", "random"]
InputMode = Literal["embeddings", "features", "both"]

SPLIT_MODE: Literal["benchmark", "random", "both"] = "benchmark"
INPUT_MODES: tuple[InputMode, ...] = ("embeddings", "features", "both")
RUN_SEED = 42
RANDOM_SPLIT_SEED = 42

LATENT_DIM = 128
TARGET_PROTEIN_EMBEDDING_DIM = 32
MAX_EPOCHS = 100
VALIDATION_INTERVAL = 5
EARLY_STOPPING_CHECKS = 3
PREDICTION_BATCH_SIZE = 65_536

DATASET_ROOT = PROJECT_ROOT / "dataset"
FEATURE_CSV = "/kaggle/input/datasets/bradentolman/enriched-nodes/enriched_nodes.csv"
OUTPUT_DIR = PROJECT_ROOT / "runs"


@dataclass(frozen=True)
class SearchSpace:
    dropout_min: float
    dropout_max: float
    learning_rate_min: float
    learning_rate_max: float
    batch_sizes: tuple[int, ...]


SEARCH_SPACES: dict[InputMode, SearchSpace] = {
    "embeddings": SearchSpace(0.25, 0.40, 0.0004, 0.0005, (16_384,)),
    "features": SearchSpace(0.50, 0.75, 0.0003, 0.0004, (16_384,)),
    "both": SearchSpace(0.30, 0.40, 0.0008, 0.0010, (16_384,)),
}


# -------------------------------------------------------------------------------------
# 1. Data Loading & Split Construction
# -------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DDISplit:
    num_nodes: int
    train_edges: torch.Tensor
    train_edge_index: torch.Tensor
    valid_edges: torch.Tensor
    valid_negatives: torch.Tensor
    test_edges: torch.Tensor
    test_negatives: torch.Tensor
    split_name: SplitName
    split_seed: int | None


def _edge_pairs(value: Any, name: str) -> torch.Tensor:
    edges = torch.as_tensor(value, dtype=torch.long, device="cpu")
    if edges.ndim != 2 or edges.size(1) != 2:
        raise ValueError(f"{name} must have shape [num_edges, 2], got {tuple(edges.shape)}.")
    if edges.numel() and (edges < 0).any():
        raise ValueError(f"{name} contains a negative node ID.")
    return edges.contiguous()


def _pair_keys(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    lower = torch.minimum(edges[:, 0], edges[:, 1])
    upper = torch.maximum(edges[:, 0], edges[:, 1])
    return lower * num_nodes + upper


def _require_disjoint(
    left: torch.Tensor,
    right: torch.Tensor,
    left_name: str,
    right_name: str,
) -> None:
    if torch.isin(left, right).any().item():
        raise ValueError(f"{left_name} and {right_name} contain the same undirected edge.")


def sample_undirected_negatives(
    excluded_edge_index: torch.Tensor,
    num_nodes: int,
    count: int,
) -> torch.Tensor:
    if count < 0:
        raise ValueError(f"Negative sample count cannot be negative: {count}.")
    excluded_edge_index = excluded_edge_index.cpu()
    if excluded_edge_index.ndim != 2 or excluded_edge_index.size(0) != 2:
        raise ValueError("excluded_edge_index must have shape [2, num_edges].")

    requested_count = count + count % 2
    sampled = negative_sampling(
        edge_index=excluded_edge_index,
        num_nodes=num_nodes,
        num_neg_samples=requested_count,
        force_undirected=True,
    )
    negatives = sampled[:, :count].t().contiguous()
    if negatives.size(0) != count:
        raise RuntimeError(
            f"Requested {count} negatives but sampled {negatives.size(0)}."
        )
    if count and (negatives[:, 0] == negatives[:, 1]).any().item():
        raise RuntimeError("Negative sampler returned a self-pair.")
    return negatives


def make_random_split(benchmark: DDISplit, seed: int = 42) -> DDISplit:
    if benchmark.split_name != "benchmark":
        raise ValueError("The random split must be built from the official OGB split.")

    positive_edges = torch.unique(
        torch.sort(benchmark.train_edge_index.cpu(), dim=0).values.t(),
        dim=0,
    )
    total_official_edges = (
        benchmark.train_edges.size(0)
        + benchmark.valid_edges.size(0)
        + benchmark.test_edges.size(0)
    )
    train_ratio = benchmark.train_edges.size(0) / total_official_edges
    valid_ratio = benchmark.valid_edges.size(0) / total_official_edges
    train_count = int(train_ratio * positive_edges.size(0))
    valid_count = int(valid_ratio * positive_edges.size(0))
    test_count = positive_edges.size(0) - train_count - valid_count

    python_rng_state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            random.seed(seed)
            permutation = torch.randperm(positive_edges.size(0))
            train_edges = positive_edges[permutation[:train_count]].contiguous()
            valid_edges = positive_edges[
                permutation[train_count : train_count + valid_count]
            ].contiguous()
            test_edges = positive_edges[
                permutation[train_count + valid_count :]
            ].contiguous()
            valid_negatives = sample_undirected_negatives(
                benchmark.train_edge_index,
                benchmark.num_nodes,
                valid_count,
            )
            test_negatives = sample_undirected_negatives(
                benchmark.train_edge_index,
                benchmark.num_nodes,
                test_count,
            )
    finally:
        random.setstate(python_rng_state)

    train_keys = _pair_keys(train_edges, benchmark.num_nodes)
    valid_keys = _pair_keys(valid_edges, benchmark.num_nodes)
    test_keys = _pair_keys(test_edges, benchmark.num_nodes)
    all_known_keys = _pair_keys(
        benchmark.train_edge_index.t().contiguous(), benchmark.num_nodes
    )
    _require_disjoint(train_keys, valid_keys, "random training", "validation")
    _require_disjoint(train_keys, test_keys, "random training", "test")
    _require_disjoint(valid_keys, test_keys, "random validation", "test")
    _require_disjoint(
        _pair_keys(valid_negatives, benchmark.num_nodes),
        all_known_keys,
        "random validation negatives",
        "known positives",
    )
    _require_disjoint(
        _pair_keys(test_negatives, benchmark.num_nodes),
        all_known_keys,
        "random test negatives",
        "known positives",
    )

    return DDISplit(
        num_nodes=benchmark.num_nodes,
        train_edges=train_edges,
        train_edge_index=to_undirected(
            train_edges.t().contiguous(), num_nodes=benchmark.num_nodes
        ),
        valid_edges=valid_edges,
        valid_negatives=valid_negatives,
        test_edges=test_edges,
        test_negatives=test_negatives,
        split_name="random",
        split_seed=seed,
    )


def load_ogb_ddi(dataset_root: str | Path = DATASET_ROOT) -> DDISplit:
    dataset_root = Path(dataset_root)
    original_torch_load = torch.load

    def load_trusted_ogb_pickle(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    setattr(torch, "load", load_trusted_ogb_pickle)
    try:
        dataset = LinkPropPredDataset(name="ogbl-ddi", root=str(dataset_root))
        graph = dataset[0]
        split = dataset.get_edge_split()
    finally:
        setattr(torch, "load", original_torch_load)

    num_nodes = int(graph["num_nodes"])
    if num_nodes < 1:
        raise ValueError(f"Expected a positive node count, got {num_nodes}.")

    train_edges = _edge_pairs(split["train"]["edge"], "train edges")
    valid_edges = _edge_pairs(split["valid"]["edge"], "validation edges")
    valid_negatives = _edge_pairs(
        split["valid"]["edge_neg"], "validation negative edges"
    )
    test_edges = _edge_pairs(split["test"]["edge"], "test edges")
    test_negatives = _edge_pairs(split["test"]["edge_neg"], "test negative edges")

    for name, edges in (
        ("train", train_edges),
        ("validation", valid_edges),
        ("validation negatives", valid_negatives),
        ("test", test_edges),
        ("test negatives", test_negatives),
    ):
        if edges.numel() and edges.max().item() >= num_nodes:
            raise ValueError(f"{name} contains a node ID outside [0, {num_nodes}).")
        if edges.numel() and (edges[:, 0] == edges[:, 1]).any().item():
            raise ValueError(f"{name} contains a self-pair.")

    train_keys = _pair_keys(train_edges, num_nodes)
    valid_keys = _pair_keys(valid_edges, num_nodes)
    test_keys = _pair_keys(test_edges, num_nodes)
    valid_negative_keys = _pair_keys(valid_negatives, num_nodes)
    test_negative_keys = _pair_keys(test_negatives, num_nodes)

    if torch.unique(train_keys).numel() != train_keys.numel():
        raise ValueError("The OGB training split contains duplicate undirected edges.")
    _require_disjoint(train_keys, valid_keys, "training", "validation")
    _require_disjoint(train_keys, test_keys, "training", "test")
    _require_disjoint(valid_keys, test_keys, "validation", "test")
    all_positive_keys = torch.cat((train_keys, valid_keys, test_keys))
    _require_disjoint(
        valid_negative_keys, all_positive_keys, "validation negatives", "known positives"
    )
    _require_disjoint(
        test_negative_keys, all_positive_keys, "test negatives", "known positives"
    )

    graph_edge_index = torch.as_tensor(graph["edge_index"], dtype=torch.long)
    if graph_edge_index.ndim != 2 or graph_edge_index.size(0) != 2:
        raise ValueError("OGB graph edge_index must have shape [2, num_edges].")
    graph_keys = torch.unique(
        _pair_keys(graph_edge_index.t().contiguous(), num_nodes), sorted=True
    )
    expected_train_keys = torch.unique(train_keys, sorted=True)
    if not torch.equal(graph_keys, expected_train_keys):
        raise ValueError("OGB message-passing graph does not match the official train split.")

    return DDISplit(
        num_nodes=num_nodes,
        train_edges=train_edges,
        train_edge_index=to_undirected(train_edges.t().contiguous(), num_nodes=num_nodes),
        valid_edges=valid_edges,
        valid_negatives=valid_negatives,
        test_edges=test_edges,
        test_negatives=test_negatives,
        split_name="benchmark",
        split_seed=None,
    )


# -------------------------------------------------------------------------------------
# 2. Molecular & Target-Protein Features
# -------------------------------------------------------------------------------------
FINGERPRINT_BITS = 2048
MORGAN_RADIUS = 2


@dataclass(frozen=True)
class FeatureStats:
    num_nodes: int
    smiles_available: int
    smiles_missing: int
    smiles_invalid: int


@dataclass(frozen=True)
class TargetProteinStats:
    num_nodes: int
    annotated_nodes: int
    unique_target_proteins: int
    max_targets_per_node: int


def load_morgan_features(
    csv_path: str | Path,
    num_nodes: int,
) -> tuple[torch.Tensor, FeatureStats]:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"SMILES feature CSV does not exist: {csv_path}")

    features = np.zeros((num_nodes, FINGERPRINT_BITS + 1), dtype=np.float32)
    seen = np.zeros(num_nodes, dtype=np.bool_)
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS,
        fpSize=FINGERPRINT_BITS,
        includeChirality=True,
    )
    smiles_available = 0
    smiles_missing = 0
    smiles_invalid = 0

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required_fields = {"node_id", "isomeric_smiles", "canonical_smiles"}
        if reader.fieldnames is None or not required_fields.issubset(reader.fieldnames):
            raise ValueError(
                f"{csv_path} must contain columns {sorted(required_fields)}."
            )

        for row_number, row in enumerate(reader, start=2):
            node_id = int(row["node_id"])
            if not 0 <= node_id < num_nodes:
                raise ValueError(
                    f"SMILES row {row_number} has node_id {node_id} outside "
                    f"[0, {num_nodes})."
                )
            if seen[node_id]:
                raise ValueError(f"SMILES CSV contains duplicate node_id {node_id}.")
            seen[node_id] = True

            smiles = row["isomeric_smiles"].strip() or row["canonical_smiles"].strip()
            if not smiles:
                features[node_id, -1] = 1.0
                smiles_missing += 1
                continue

            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                features[node_id, -1] = 1.0
                smiles_invalid += 1
                continue

            fingerprint = generator.GetFingerprint(molecule)
            features[node_id, :FINGERPRINT_BITS] = np.fromiter(
                (bit == "1" for bit in fingerprint.ToBitString()),
                dtype=np.float32,
                count=FINGERPRINT_BITS,
            )
            smiles_available += 1

    missing_rows = np.flatnonzero(~seen)
    if missing_rows.size:
        preview = missing_rows[:10].tolist()
        raise ValueError(
            f"SMILES CSV is missing {missing_rows.size} node IDs; first missing: {preview}."
        )
    if not np.isfinite(features).all():
        raise ValueError("Generated molecular features contain non-finite values.")

    stats = FeatureStats(
        num_nodes=num_nodes,
        smiles_available=smiles_available,
        smiles_missing=smiles_missing,
        smiles_invalid=smiles_invalid,
    )
    return torch.from_numpy(features), stats


def load_target_protein_indices(
    csv_path: str | Path,
    num_nodes: int,
) -> tuple[torch.Tensor, dict[str, int], TargetProteinStats]:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Target-protein CSV does not exist: {csv_path}")

    targets_by_node: list[set[str]] = [set() for _ in range(num_nodes)]
    seen = np.zeros(num_nodes, dtype=np.bool_)

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or "node_id" not in reader.fieldnames:
            raise ValueError(f"{csv_path} must contain a node_id column.")
        target_column = next(
            (
                column
                for column in (
                    "target_proteins",
                    "target proteins",
                    "targets",
                    "target",
                )
                if column in reader.fieldnames
            ),
            None,
        )
        if target_column is None:
            raise ValueError(
                f"{csv_path} must contain a target_proteins, targets, or target column."
            )

        for row_number, row in enumerate(reader, start=2):
            node_id = int(row["node_id"])
            if not 0 <= node_id < num_nodes:
                raise ValueError(
                    f"Target-protein row {row_number} has node_id {node_id} outside "
                    f"[0, {num_nodes})."
                )
            if seen[node_id]:
                raise ValueError(
                    f"Target-protein CSV contains duplicate node_id {node_id}."
                )
            seen[node_id] = True

            raw_targets = (row.get(target_column) or "").strip()
            if not raw_targets or raw_targets.casefold() == "missing":
                continue
            targets_by_node[node_id].update(
                target_id
                for value in raw_targets.split("|")
                if (target_id := value.strip())
                and target_id.casefold() != "missing"
            )

    missing_rows = np.flatnonzero(~seen)
    if missing_rows.size:
        preview = missing_rows[:10].tolist()
        raise ValueError(
            f"Target-protein CSV is missing {missing_rows.size} node IDs; "
            f"first missing: {preview}."
        )

    unique_target_ids = sorted(
        {target_id for targets in targets_by_node for target_id in targets}
    )
    vocabulary = {
        target_id: index + 1
        for index, target_id in enumerate(unique_target_ids)
    }
    max_targets_per_node = max(map(len, targets_by_node), default=0)
    indices = torch.zeros(
        (num_nodes, max(1, max_targets_per_node)),
        dtype=torch.long,
    )
    for node_id, targets in enumerate(targets_by_node):
        for column, target_id in enumerate(sorted(targets)):
            indices[node_id, column] = vocabulary[target_id]

    stats = TargetProteinStats(
        num_nodes=num_nodes,
        annotated_nodes=sum(bool(targets) for targets in targets_by_node),
        unique_target_proteins=len(vocabulary),
        max_targets_per_node=max_targets_per_node,
    )
    return indices, vocabulary, stats


# -------------------------------------------------------------------------------------
# 3. SAGE-Pool Model
# -------------------------------------------------------------------------------------
class NodeInput(nn.Module):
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


class SAGEEncoder(nn.Module):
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
            xavier_init=True,
            num_target_proteins=num_target_proteins,
            target_embedding_dim=target_embedding_dim,
        )
        self.conv1 = SAGEConv(latent_dim, latent_dim, aggr="max", project=True)
        self.bn1 = nn.BatchNorm1d(latent_dim)
        self.conv2 = SAGEConv(latent_dim, latent_dim, aggr="max", project=True)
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
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.bn2(self.conv2(x, edge_index))


class MLPDecoder(nn.Module):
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


class SAGEPoolModel(nn.Module):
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
        self.encoder = SAGEEncoder(
            num_nodes,
            feature_dim,
            input_mode,
            dropout,
            latent_dim=LATENT_DIM,
            num_target_proteins=num_target_proteins,
            target_embedding_dim=target_embedding_dim,
        )
        self.decoder = MLPDecoder(LATENT_DIM, dropout)


# -------------------------------------------------------------------------------------
# 4. Training & Evaluation
# -------------------------------------------------------------------------------------
SCORE_FIELDS = (
    "split",
    "split_seed",
    "model",
    "input_mode",
    "trial",
    "seed",
    "dropout",
    "learning_rate",
    "batch_size",
    "embedding_dim",
    "target_vocab_size",
    "target_embedding_dim",
    "max_epochs",
    "best_epoch",
    "best_valid_hits20",
    "best_valid_hits50",
    "best_valid_roc_auc",
    "valid_ogb_hits20",
    "test_ogb_hits20",
    *(
        f"{split}_{metric}_at_{k}"
        for split in ("valid", "test")
        for k in (20, 50, 100)
        for metric in ("hits", "precision", "recall")
    ),
    "test_hits20",
    "test_hits50",
    "valid_roc_auc",
    "test_roc_auc",
    "checkpoint",
)


@dataclass(frozen=True)
class TrialConfig:
    dropout: float
    learning_rate: float
    batch_size: int


@dataclass(frozen=True)
class EvaluationMetrics:
    ogb_hits20: float
    hits_at_20: float
    precision_at_20: float
    recall_at_20: float
    hits_at_50: float
    precision_at_50: float
    recall_at_50: float
    hits_at_100: float
    precision_at_100: float
    recall_at_100: float
    roc_auc: float

    def as_csv_columns(self, prefix: str) -> dict[str, float]:
        values = {
            "ogb_hits20": self.ogb_hits20,
            "hits_at_20": self.hits_at_20,
            "precision_at_20": self.precision_at_20,
            "recall_at_20": self.recall_at_20,
            "hits_at_50": self.hits_at_50,
            "precision_at_50": self.precision_at_50,
            "recall_at_50": self.recall_at_50,
            "hits_at_100": self.hits_at_100,
            "precision_at_100": self.precision_at_100,
            "recall_at_100": self.recall_at_100,
            "roc_auc": self.roc_auc,
        }
        return {f"{prefix}_{name}": value for name, value in values.items()}


@dataclass(frozen=True)
class FitResult:
    best_epoch: int
    best_valid_hits20: float
    best_valid_hits50: float
    best_valid_roc_auc: float
    best_valid_metrics: EvaluationMetrics
    checkpoint: Path


@contextmanager
def _tee_output(log_path: Path) -> Iterator[None]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        saved_stdout = os.dup(1)
        saved_stderr = os.dup(2)
    except OSError:
        yield
        return

    try:
        tee_process = subprocess.Popen(
            ["tee", str(log_path)],
            stdin=subprocess.PIPE,
            stdout=saved_stdout,
            stderr=saved_stderr,
        )
    except OSError:
        os.close(saved_stdout)
        os.close(saved_stderr)
        yield
        return

    if tee_process.stdin is None:
        os.close(saved_stdout)
        os.close(saved_stderr)
        yield
        return

    try:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(tee_process.stdin.fileno(), 1)
        os.dup2(tee_process.stdin.fileno(), 2)
        yield
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os.dup2(saved_stdout, 1)
            os.dup2(saved_stderr, 2)
            tee_process.stdin.close()
            return_code = tee_process.wait()
            os.close(saved_stdout)
            os.close(saved_stderr)
    if return_code != 0:
        raise RuntimeError(f"Writing the run log failed (tee exit code {return_code}).")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _format_elapsed(seconds: float) -> str:
    return str(timedelta(seconds=round(seconds)))


def _truncate_learning_rate(learning_rate: float) -> float:
    return math.trunc(learning_rate * 100_000) / 100_000


def sample_trial_config(rng: random.Random, input_mode: InputMode) -> TrialConfig:
    search_space = SEARCH_SPACES[input_mode]
    log_learning_rate = rng.uniform(
        math.log(search_space.learning_rate_min),
        math.log(search_space.learning_rate_max),
    )
    learning_rate = _truncate_learning_rate(math.exp(log_learning_rate))
    dropout_hundredths = rng.randint(
        int(round(search_space.dropout_min * 100)),
        int(round(search_space.dropout_max * 100)),
    )
    return TrialConfig(
        dropout=dropout_hundredths / 100,
        learning_rate=learning_rate,
        batch_size=rng.choice(search_space.batch_sizes),
    )


def _model_features(
    input_mode: InputMode, node_features: torch.Tensor
) -> torch.Tensor | None:
    return None if input_mode == "embeddings" else node_features


def train_epoch(
    model: SAGEPoolModel,
    split: DDISplit,
    train_edge_index: torch.Tensor,
    node_features: torch.Tensor | None,
    target_protein_indices: torch.Tensor | None,
    batch_size: int,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loader_generator: torch.Generator,
) -> float:
    model.train()
    edge_loader = DataLoader(
        split.train_edges,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    total_loss = 0.0
    num_batches = len(edge_loader)

    for positive_batch in edge_loader:
        positive_batch = positive_batch.to(device)
        negative_batch = sample_undirected_negatives(
            split.train_edge_index,
            split.num_nodes,
            positive_batch.size(0),
        ).to(device)
        optimizer.zero_grad()
        node_embeddings = model.encoder(
            train_edge_index, node_features, target_protein_indices
        )
        positive_logits = model.decoder(node_embeddings, positive_batch)
        negative_logits = model.decoder(node_embeddings, negative_batch)
        positive_loss = F.binary_cross_entropy_with_logits(
            positive_logits, torch.ones_like(positive_logits)
        )
        negative_loss = F.binary_cross_entropy_with_logits(
            negative_logits, torch.zeros_like(negative_logits)
        )
        loss = positive_loss + negative_loss
        if not torch.isfinite(loss).item():
            raise RuntimeError("Training produced a non-finite loss.")
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if num_batches == 0:
        raise RuntimeError("Training split produced no batches.")
    return total_loss / num_batches


@torch.no_grad()
def _compute_hits_at_k(
    positive_predictions: torch.Tensor,
    negative_predictions: torch.Tensor,
    k: int,
) -> tuple[float, float, float]:
    if k < 1:
        raise ValueError("k must be at least 1")
    if positive_predictions.numel() == 0:
        raise ValueError("At least one positive score is required.")
    if negative_predictions.numel() < k:
        raise ValueError(f"Hits@{k} requires at least {k} negatives.")

    negative_threshold = torch.topk(negative_predictions, k).values[-1]
    hits_at_k = float(
        (positive_predictions > negative_threshold).float().mean().item()
    )

    candidate_scores = torch.cat((positive_predictions, negative_predictions))
    top_k_indices = torch.topk(candidate_scores, k).indices
    true_positives_at_k = int(
        (top_k_indices < positive_predictions.numel()).sum().item()
    )
    precision_at_k = true_positives_at_k / k
    recall_at_k = true_positives_at_k / positive_predictions.numel()
    return hits_at_k, precision_at_k, recall_at_k


@torch.no_grad()
def evaluate_hits(
    model: SAGEPoolModel,
    train_edge_index: torch.Tensor,
    positive_edges: torch.Tensor,
    negative_edges: torch.Tensor,
    node_features: torch.Tensor | None,
    target_protein_indices: torch.Tensor | None,
    evaluator: Evaluator,
    device: torch.device,
) -> EvaluationMetrics:
    model.eval()
    node_embeddings = model.encoder(
        train_edge_index, node_features, target_protein_indices
    )

    def predict(edge_pairs: torch.Tensor) -> torch.Tensor:
        predictions = []
        for start in range(0, edge_pairs.size(0), PREDICTION_BATCH_SIZE):
            batch = edge_pairs[start : start + PREDICTION_BATCH_SIZE].to(device)
            predictions.append(model.decoder(node_embeddings, batch).cpu())
        return torch.cat(predictions)

    positive_predictions = predict(positive_edges)
    negative_predictions = predict(negative_edges)
    predictions = {
        "y_pred_pos": positive_predictions,
        "y_pred_neg": negative_predictions,
    }
    ogb_hits20 = float(evaluator.eval(predictions)["hits@20"])
    hits20, precision20, recall20 = _compute_hits_at_k(
        positive_predictions, negative_predictions, k=20
    )
    hits50, precision50, recall50 = _compute_hits_at_k(
        positive_predictions, negative_predictions, k=50
    )
    hits100, precision100, recall100 = _compute_hits_at_k(
        positive_predictions, negative_predictions, k=100
    )
    labels = torch.cat(
        (
            torch.ones_like(positive_predictions, dtype=torch.int64),
            torch.zeros_like(negative_predictions, dtype=torch.int64),
        )
    )
    scores = torch.cat((positive_predictions, negative_predictions))
    roc_auc = float(roc_auc_score(labels.numpy(), scores.numpy()))

    return EvaluationMetrics(
        ogb_hits20=ogb_hits20,
        hits_at_20=hits20,
        precision_at_20=precision20,
        recall_at_20=recall20,
        hits_at_50=hits50,
        precision_at_50=precision50,
        recall_at_50=recall50,
        hits_at_100=hits100,
        precision_at_100=precision100,
        recall_at_100=recall100,
        roc_auc=roc_auc,
    )


def fit_trial(
    input_mode: InputMode,
    config: TrialConfig,
    split: DDISplit,
    train_edge_index: torch.Tensor,
    features: torch.Tensor,
    target_protein_indices: torch.Tensor,
    target_protein_vocab: dict[str, int],
    evaluator: Evaluator,
    device: torch.device,
    seed: int,
    checkpoint: Path,
) -> FitResult:
    _set_seed(seed)
    node_features = _model_features(input_mode, features.to(device))
    active_target_indices = (
        target_protein_indices if input_mode != "embeddings" else None
    )
    model = SAGEPoolModel(
        num_nodes=split.num_nodes,
        feature_dim=features.size(1),
        input_mode=input_mode,
        dropout=config.dropout,
        num_target_proteins=(
            len(target_protein_vocab) if input_mode != "embeddings" else 0
        ),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loader_generator = torch.Generator(device="cpu")
    loader_generator.manual_seed(seed)

    best_valid_hits20 = float("-inf")
    best_valid_hits50 = 0.0
    best_valid_roc_auc = 0.0
    best_valid_metrics: EvaluationMetrics | None = None
    best_epoch = 0
    stale_checks = 0
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_started_at = perf_counter()
        mean_loss = train_epoch(
            model,
            split,
            train_edge_index,
            node_features,
            active_target_indices,
            config.batch_size,
            optimizer,
            device,
            loader_generator,
        )
        should_validate = epoch == 1 or epoch % VALIDATION_INTERVAL == 0
        if not should_validate:
            print(
                f"sage-pool/{input_mode} epoch {epoch:03d} "
                f"loss={mean_loss:.4f} "
                f"epoch_time={perf_counter() - epoch_started_at:.1f}s",
                flush=True,
            )
            continue

        valid_metrics = evaluate_hits(
            model,
            train_edge_index,
            split.valid_edges,
            split.valid_negatives,
            node_features,
            active_target_indices,
            evaluator,
            device,
        )
        valid_hits20 = valid_metrics.ogb_hits20
        valid_hits50 = valid_metrics.hits_at_50
        valid_roc_auc = valid_metrics.roc_auc
        print(
            f"sage-pool/{input_mode} epoch {epoch:03d} "
            f"loss={mean_loss:.4f} valid_hits@20={valid_hits20:.4f} "
            f"valid_hits@50={valid_hits50:.4f} "
            f"valid_hits@100={valid_metrics.hits_at_100:.4f}    "
            f"epoch_time={perf_counter() - epoch_started_at:.1f}s \n"
            f"valid_precision@20={valid_metrics.precision_at_20:.4f} "
            f"valid_precision@50={valid_metrics.precision_at_50:.4f} "
            f"valid_precision@100={valid_metrics.precision_at_100:.4f} \n"
            f"valid_recall@20={valid_metrics.recall_at_20:.4f} "
            f"valid_recall@50={valid_metrics.recall_at_50:.4f} "
            f"valid_recall@100={valid_metrics.recall_at_100:.4f} "
            f"ROC-AUC={valid_roc_auc:.4f} ",
            flush=True,
        )

        if valid_hits20 > best_valid_hits20:
            best_valid_hits20 = valid_hits20
            best_valid_hits50 = valid_hits50
            best_valid_roc_auc = valid_roc_auc
            best_valid_metrics = valid_metrics
            best_epoch = epoch
            stale_checks = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model": "sage-pool",
                    "input_mode": input_mode,
                    "latent_dim": LATENT_DIM,
                    "dropout": config.dropout,
                    "learning_rate": config.learning_rate,
                    "batch_size": config.batch_size,
                    "seed": seed,
                    "split": split.split_name,
                    "split_seed": split.split_seed,
                    "best_epoch": best_epoch,
                    "best_valid_hits20": best_valid_hits20,
                    "best_valid_hits50": best_valid_hits50,
                    "best_valid_roc_auc": best_valid_roc_auc,
                    "target_protein_vocab": target_protein_vocab,
                    "target_embedding_dim": (
                        TARGET_PROTEIN_EMBEDDING_DIM
                        if input_mode != "embeddings"
                        else 0
                    ),
                },
                checkpoint,
            )
        else:
            stale_checks += 1
            if stale_checks >= EARLY_STOPPING_CHECKS:
                break

    if best_epoch == 0 or best_valid_metrics is None:
        raise RuntimeError("Training completed without a validation checkpoint.")
    return FitResult(
        best_epoch,
        best_valid_hits20,
        best_valid_hits50,
        best_valid_roc_auc,
        best_valid_metrics,
        checkpoint,
    )


def run_sage_pool() -> None:
    run_started_at = perf_counter()
    started_at = datetime.now()
    run_dir = OUTPUT_DIR / started_at.strftime(
        f"run_sage-pool_dim{LATENT_DIM}_{SPLIT_MODE}_seed{RUN_SEED}_%Y%m%d_%H%M%S"
    )
    log_path = run_dir / "run.log"

    with _tee_output(log_path):
        print(f"Saving terminal output to: {log_path.resolve()}", flush=True)
        try:
            benchmark = load_ogb_ddi(DATASET_ROOT)
            splits: list[DDISplit] = []
            if SPLIT_MODE in ("benchmark", "both"):
                splits.append(benchmark)
            if SPLIT_MODE in ("random", "both"):
                splits.append(make_random_split(benchmark, RANDOM_SPLIT_SEED))

            features, feature_stats = load_morgan_features(
                FEATURE_CSV, benchmark.num_nodes
            )
            target_protein_indices, target_protein_vocab, target_stats = (
                load_target_protein_indices(FEATURE_CSV, benchmark.num_nodes)
            )
            print(
                f"Loaded {benchmark.num_nodes} nodes (latent_dim={LATENT_DIM}); "
                f"Morgan fingerprints: {feature_stats.smiles_available} available, "
                f"{feature_stats.smiles_missing} missing, "
                f"{feature_stats.smiles_invalid} invalid.",
                flush=True,
            )
            print(
                f"Target proteins: {target_stats.annotated_nodes} annotated nodes, "
                f"{target_stats.unique_target_proteins} unique IDs, "
                f"up to {target_stats.max_targets_per_node} IDs per node.",
                flush=True,
            )
            for split in splits:
                split_seed = (
                    f" seed={split.split_seed}" if split.split_seed is not None else ""
                )
                print(
                    f"{split.split_name.title()} split{split_seed}: "
                    f"{split.train_edges.size(0)} train positives, "
                    f"{split.valid_edges.size(0)} validation positives/"
                    f"{split.valid_negatives.size(0)} negatives, "
                    f"{split.test_edges.size(0)} test positives/"
                    f"{split.test_negatives.size(0)} negatives.",
                    flush=True,
                )

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"Device: {device}", flush=True)
            target_protein_indices = target_protein_indices.to(device)
            evaluator = Evaluator(name="ogbl-ddi")

            scores_csv = run_dir / "scores.csv"
            scores_csv.parent.mkdir(parents=True, exist_ok=True)
            rng = random.Random(RUN_SEED)

            with scores_csv.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=SCORE_FIELDS)
                writer.writeheader()
                for split in splits:
                    train_edge_index = split.train_edge_index.to(device)
                    for input_mode in INPUT_MODES:
                        config = sample_trial_config(rng, input_mode)
                        checkpoint = (
                            run_dir
                            / "checkpoints"
                            / split.split_name
                            / f"sage-pool_{input_mode}_seed{RUN_SEED}.pt"
                        )
                        print(
                            f"\nRun {split.split_name}/sage-pool/{input_mode} "
                            f"latent_dim={LATENT_DIM} seed={RUN_SEED} "
                            f"dropout={config.dropout:.2f} "
                            f"learning_rate={config.learning_rate:.5f} "
                            f"batch_size={config.batch_size}",
                            flush=True,
                        )
                        fit = fit_trial(
                            input_mode=input_mode,
                            config=config,
                            split=split,
                            train_edge_index=train_edge_index,
                            features=features,
                            target_protein_indices=target_protein_indices,
                            target_protein_vocab=target_protein_vocab,
                            evaluator=evaluator,
                            device=device,
                            seed=RUN_SEED,
                            checkpoint=checkpoint,
                        )
                        model = SAGEPoolModel(
                            num_nodes=split.num_nodes,
                            feature_dim=features.size(1),
                            input_mode=input_mode,
                            dropout=config.dropout,
                            num_target_proteins=(
                                len(target_protein_vocab)
                                if input_mode != "embeddings"
                                else 0
                            ),
                        ).to(device)
                        state = torch.load(
                            fit.checkpoint, map_location=device, weights_only=True
                        )
                        model.load_state_dict(state["model_state_dict"])
                        node_features = _model_features(
                            input_mode, features.to(device)
                        )
                        active_target_indices = (
                            target_protein_indices
                            if input_mode != "embeddings"
                            else None
                        )
                        test_metrics = evaluate_hits(
                            model,
                            train_edge_index,
                            split.test_edges,
                            split.test_negatives,
                            node_features,
                            active_target_indices,
                            evaluator,
                            device,
                        )
                        result: dict[str, object] = {
                            "split": split.split_name,
                            "split_seed": split.split_seed,
                            "model": "sage-pool",
                            "input_mode": input_mode,
                            "trial": 1,
                            "seed": RUN_SEED,
                            "dropout": config.dropout,
                            "learning_rate": f"{config.learning_rate:.5f}",
                            "batch_size": config.batch_size,
                            "embedding_dim": LATENT_DIM,
                            "target_vocab_size": len(target_protein_vocab),
                            "target_embedding_dim": (
                                TARGET_PROTEIN_EMBEDDING_DIM
                                if input_mode != "embeddings"
                                else 0
                            ),
                            "max_epochs": MAX_EPOCHS,
                            "best_epoch": fit.best_epoch,
                            "best_valid_hits20": fit.best_valid_hits20,
                            "best_valid_hits50": fit.best_valid_hits50,
                            "best_valid_roc_auc": fit.best_valid_roc_auc,
                            "test_hits20": test_metrics.ogb_hits20,
                            "test_hits50": test_metrics.hits_at_50,
                            "test_roc_auc": test_metrics.roc_auc,
                            "checkpoint": fit.checkpoint.resolve(),
                        }
                        result.update(
                            fit.best_valid_metrics.as_csv_columns("valid")
                        )
                        result.update(test_metrics.as_csv_columns("test"))
                        writer.writerow(result)
                        file.flush()
                        print(
                            f"Completed {split.split_name}/sage-pool/{input_mode}: "
                            f"valid_hits@20={fit.best_valid_hits20:.4f} "
                            f"valid_roc_auc={fit.best_valid_roc_auc:.4f} "
                            f"test_hits@20={test_metrics.ogb_hits20:.4f} "
                            f"test_roc_auc={test_metrics.roc_auc:.4f}",
                            flush=True,
                        )

            print(f"All validation/test scores: {scores_csv.resolve()}", flush=True)
        finally:
            print(
                f"Total run time: {_format_elapsed(perf_counter() - run_started_at)}",
                flush=True,
            )


if __name__ == "__main__":
    run_sage_pool()