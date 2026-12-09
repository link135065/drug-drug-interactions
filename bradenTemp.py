"""Unified OGB-DDI model workflow with benchmark, random, and cold splits.

Run this file directly. Configure the experiment in the constants below; no
command-line arguments are read.
"""

from __future__ import annotations

import builtins
import csv
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Literal

import numpy as np
import torch
from ogb.linkproppred import Evaluator, LinkPropPredDataset
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import negative_sampling, to_undirected

RDLogger.DisableLog("rdApp.*")

# ==============================================================================
# Configuration
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
ENRICHED_NODES_CSV = PROJECT_ROOT / "enriched_nodes.csv"
RUNS_ROOT = PROJECT_ROOT / "Runs"

SPLIT_PROTOCOLS: tuple[str, ...] = ("benchmark", "random", "cold")
RANDOM_SPLIT_SEED = 42
SEARCH_SEED = 42
FINAL_SEEDS = (42, 43, 44)

MODEL_NAMES: tuple[str, ...] = ("gcn", "sage")
INPUT_MODES: tuple[str, ...] = ("embeddings", "features", "both")
TRIALS_PER_SETTING = 1
MAX_EPOCHS = 10
VALIDATION_INTERVAL = 5
EARLY_STOPPING_CHECKS = 3
PREDICTION_BATCH_SIZE = 65_536

LATENT_DIM = 128
TARGET_PROTEIN_EMBEDDING_DIM = 32
FINGERPRINT_BITS = 2048
MORGAN_RADIUS = 2
INCLUDE_CHIRALITY = True

# Per architecture/input-mode search ranges.
SEARCH_SPACES: dict[tuple[str, str], tuple[float, float, float, float, tuple[int, ...]]] = {
    ("gcn", "embeddings"): (0.10, 0.50, 0.0002, 0.0015, (16_384, 32_768)),
    ("gcn", "features"): (0.50, 0.75, 0.0002, 0.0006, (16_384,)),
    ("gcn", "both"): (0.10, 0.70, 0.0001, 0.0020, (32_768, 65_536)),
    ("sage", "embeddings"): (0.15, 0.55, 0.0002, 0.0010, (16_384, 32_768)),
    ("sage", "features"): (0.50, 0.75, 0.0003, 0.0015, (16_384,)),
    ("sage", "both"): (0.10, 0.40, 0.0003, 0.0060, (16_384, 32_768, 65_536)),
}

RUN_SEARCH = True
RUN_FINAL_TESTING = True
RUN_ALL_CHECKPOINT_DIAGNOSTICS = False
RUN_COLD_SUPPORT_CURVE = True

# Cold-split cohort parameters
COLD_SUPPORT_LEVELS = (0, 1, 2, 5, 10, 20, 50, 100, 200)
COLD_SUPPORT_REPEATS = 3
COLD_TARGET_QUOTAS = {
    "unannotated": 10,
    "shared_target": 5,
    "no_shared_target": 5,
}
COLD_SELECTION_ATTEMPTS = 500
COLD_TARGET_MASK_PROBABILITY = 0.15

SplitName = Literal["benchmark", "random", "cold"]
InputMode = Literal["embeddings", "features", "both"]
ModelName = Literal["gcn", "sage"]
ColdCategory = Literal["unannotated", "shared_target", "no_shared_target"]
COLD_COHORT_NAMES = ("train", "valid", "test")


# ==============================================================================
# 1. Data Structures & Dataset Loading
# ==============================================================================
@dataclass(frozen=True)
class ColdCohort:
    name: str
    node_ids: tuple[int, ...]
    target_categories: dict[int, ColdCategory]
    support_candidates: dict[int, tuple[tuple[int, int], ...]]
    positive_edges: torch.Tensor
    positive_nodes: tuple[int, ...]
    negative_edges: torch.Tensor
    negative_nodes: tuple[int, ...]


@dataclass(frozen=True)
class ColdProtocol:
    known_node_ids: tuple[int, ...]
    train_edge_index: torch.Tensor
    cohorts: dict[str, ColdCohort]


@dataclass(frozen=True)
class DDIDataset:
    num_nodes: int
    train_edges: torch.Tensor
    train_edge_index: torch.Tensor
    valid_edges: torch.Tensor
    valid_negatives: torch.Tensor
    test_edges: torch.Tensor
    test_negatives: torch.Tensor
    split_name: SplitName
    split_seed: int | None
    cold_protocol: ColdProtocol | None = None


@dataclass(frozen=True)
class NodeFeatures:
    fingerprints: torch.Tensor
    target_indices: torch.Tensor
    target_vocab: dict[str, int]
    stats: dict[str, int]


def edge_pairs(value: Any) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.long, device="cpu").contiguous()


def edge_rows(edges: torch.Tensor) -> list[tuple[int, int]]:
    return [(int(u), int(v)) for u, v in edges.detach().cpu().tolist()]


def pair_keys(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    lower = torch.minimum(edges[:, 0], edges[:, 1])
    upper = torch.maximum(edges[:, 0], edges[:, 1])
    return lower * num_nodes + upper


def cold_pair_key(edge: tuple[int, int], num_nodes: int) -> int:
    low, high = sorted(edge)
    return low * num_nodes + high


def require_disjoint(
    left: torch.Tensor,
    right: torch.Tensor,
    left_name: str,
    right_name: str,
) -> None:
    if torch.isin(left, right).any().item():
        raise ValueError(f"{left_name} and {right_name} overlap.")


def load_dataset(dataset_root: Path = DATASET_ROOT) -> DDIDataset:
    """Load OGB-DDI, verify split boundaries, and build a train-only graph."""
    dataset_dir = dataset_root / "ogbl_ddi"
    has_dataset = (dataset_dir / "processed" / "data_processed").exists() or (
        dataset_dir / "raw" / "edge.csv.gz"
    ).exists()
    print(
        f"Using existing dataset at {dataset_dir}"
        if has_dataset
        else f"Dataset not found at {dataset_dir}; OGB will download it."
    )

    original_input = builtins.input
    if has_dataset:
        builtins.input = lambda *_: "n"
    original_load = torch.load

    def load_trusted_ogb_pickle(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = load_trusted_ogb_pickle
    try:
        dataset = LinkPropPredDataset(name="ogbl-ddi", root=str(dataset_root))
        graph = dataset[0]
        split = dataset.get_edge_split()
    finally:
        torch.load = original_load
        builtins.input = original_input

    num_nodes = int(graph["num_nodes"])
    train = edge_pairs(split["train"]["edge"])
    valid = edge_pairs(split["valid"]["edge"])
    valid_neg = edge_pairs(split["valid"]["edge_neg"])
    test = edge_pairs(split["test"]["edge"])
    test_neg = edge_pairs(split["test"]["edge_neg"])

    train_keys = pair_keys(train, num_nodes)
    valid_keys = pair_keys(valid, num_nodes)
    test_keys = pair_keys(test, num_nodes)
    all_positive = torch.cat((train_keys, valid_keys, test_keys))

    require_disjoint(train_keys, valid_keys, "train", "validation")
    require_disjoint(train_keys, test_keys, "train", "test")
    require_disjoint(valid_keys, test_keys, "validation", "test")
    require_disjoint(pair_keys(valid_neg, num_nodes), all_positive, "valid negatives", "positives")
    require_disjoint(pair_keys(test_neg, num_nodes), all_positive, "test negatives", "positives")

    graph_edges = torch.as_tensor(graph["edge_index"], dtype=torch.long)
    graph_keys = torch.unique(pair_keys(graph_edges.t().contiguous(), num_nodes))
    if not torch.equal(graph_keys, torch.unique(train_keys)):
        raise ValueError("OGB message-passing graph is not the training split.")

    return DDIDataset(
        num_nodes=num_nodes,
        train_edges=train,
        train_edge_index=to_undirected(train.t().contiguous(), num_nodes=num_nodes),
        valid_edges=valid,
        valid_negatives=valid_neg,
        test_edges=test,
        test_negatives=test_neg,
        split_name="benchmark",
        split_seed=None,
    )


# ==============================================================================
# 2. Enrich Model Inputs from CSV
# ==============================================================================
def load_node_features(csv_path: Path, num_nodes: int) -> NodeFeatures:
    """Build node-aligned Morgan fingerprints (2048 + 1 missing flag) and target IDs."""
    fingerprints = np.zeros((num_nodes, FINGERPRINT_BITS + 1), dtype=np.float32)
    targets_by_node: list[set[str]] = [set() for _ in range(num_nodes)]
    seen = np.zeros(num_nodes, dtype=np.bool_)
    counts = {"smiles_available": 0, "smiles_missing": 0, "smiles_invalid": 0}
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS,
        fpSize=FINGERPRINT_BITS,
        includeChirality=INCLUDE_CHIRALITY,
    )

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required = {"node_id", "isomeric_smiles", "canonical_smiles", "target"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{csv_path} must contain columns {sorted(required)}.")

        for row in reader:
            node_id = int(row["node_id"])
            if not 0 <= node_id < num_nodes or seen[node_id]:
                raise ValueError(f"Invalid or duplicate node_id {node_id} in {csv_path}.")
            seen[node_id] = True

            smiles = (row.get("isomeric_smiles") or "").strip()
            if not smiles or smiles.casefold() == "missing":
                smiles = (row.get("canonical_smiles") or "").strip()
            if not smiles or smiles.casefold() == "missing":
                fingerprints[node_id, -1] = 1.0
                counts["smiles_missing"] += 1
            else:
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None:
                    fingerprints[node_id, -1] = 1.0
                    counts["smiles_invalid"] += 1
                else:
                    fingerprint = generator.GetFingerprint(molecule)
                    fingerprints[node_id, :FINGERPRINT_BITS] = np.fromiter(
                        (bit == "1" for bit in fingerprint.ToBitString()),
                        dtype=np.float32,
                        count=FINGERPRINT_BITS,
                    )
                    counts["smiles_available"] += 1

            targets_by_node[node_id].update(
                value
                for value in re.split(r"[|;,\s]+", row["target"] or "")
                if value and value.casefold() != "missing"
            )

    if not seen.all():
        raise ValueError(f"{csv_path} is missing {int((~seen).sum())} node IDs.")

    target_vocab = {
        target: index + 1
        for index, target in enumerate(
            sorted({target for values in targets_by_node for target in values})
        )
    }
    max_targets = max((len(values) for values in targets_by_node), default=0)
    target_indices = torch.zeros((num_nodes, max(1, max_targets)), dtype=torch.long)
    for node_id, values in enumerate(targets_by_node):
        for column, target in enumerate(sorted(values)):
            target_indices[node_id, column] = target_vocab[target]

    return NodeFeatures(
        fingerprints=torch.from_numpy(fingerprints),
        target_indices=target_indices,
        target_vocab=target_vocab,
        stats={
            "num_nodes": num_nodes,
            **counts,
            "annotated_nodes": sum(bool(values) for values in targets_by_node),
            "unique_target_proteins": len(target_vocab),
        },
    )


# ==============================================================================
# 3. Split Builders (Random & Cold)
# ==============================================================================
def sample_undirected_negatives(
    excluded_edge_index: torch.Tensor,
    num_nodes: int,
    count: int,
) -> torch.Tensor:
    sampled = negative_sampling(
        edge_index=excluded_edge_index.cpu(),
        num_nodes=num_nodes,
        num_neg_samples=count,
    )
    negatives = sampled.t().contiguous()
    if negatives.size(0) != count:
        raise RuntimeError(f"Requested {count} negatives, sampled {negatives.size(0)}.")
    return negatives


def make_random_split(benchmark: DDIDataset, seed: int) -> DDIDataset:
    """Create a ratio-matched random edge split from official training positives."""
    positive_edges = torch.unique(
        torch.sort(benchmark.train_edge_index.cpu(), dim=0).values.t(),
        dim=0,
    )
    total_edges = (
        benchmark.train_edges.size(0)
        + benchmark.valid_edges.size(0)
        + benchmark.test_edges.size(0)
    )
    train_count = int(benchmark.train_edges.size(0) / total_edges * positive_edges.size(0))
    valid_count = int(benchmark.valid_edges.size(0) / total_edges * positive_edges.size(0))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        permutation = torch.randperm(positive_edges.size(0))

    train = positive_edges[permutation[:train_count]].contiguous()
    valid = positive_edges[permutation[train_count : train_count + valid_count]].contiguous()
    test = positive_edges[permutation[train_count + valid_count :]].contiguous()

    all_known = torch.cat((benchmark.train_edges, benchmark.valid_edges, benchmark.test_edges))
    known_edge_index = to_undirected(all_known.t().contiguous(), num_nodes=benchmark.num_nodes)
    valid_neg = sample_undirected_negatives(known_edge_index, benchmark.num_nodes, valid.size(0))
    test_neg = sample_undirected_negatives(known_edge_index, benchmark.num_nodes, test.size(0))

    known_keys = pair_keys(all_known, benchmark.num_nodes)
    require_disjoint(pair_keys(valid_neg, benchmark.num_nodes), known_keys, "random valid neg", "positives")
    require_disjoint(pair_keys(test_neg, benchmark.num_nodes), known_keys, "random test neg", "positives")

    return DDIDataset(
        num_nodes=benchmark.num_nodes,
        train_edges=train,
        train_edge_index=to_undirected(train.t().contiguous(), num_nodes=benchmark.num_nodes),
        valid_edges=valid,
        valid_negatives=valid_neg,
        test_edges=test,
        test_negatives=test_neg,
        split_name="random",
        split_seed=seed,
    )


def eligible_cold_edges(
    edges: torch.Tensor,
    cold_nodes: set[int],
    known_nodes: set[int],
) -> list[tuple[int, int]]:
    result = []
    for source, target in edge_rows(edges):
        if source in cold_nodes and target in known_nodes:
            result.append((source, target))
        elif target in cold_nodes and source in known_nodes:
            result.append((target, source))
    return result


def make_cold_split(
    benchmark: DDIDataset,
    target_indices: torch.Tensor,
    target_vocab: dict[str, int],
    seed: int,
) -> DDIDataset:
    """Select 60 stratified cold nodes (20 per split), drop all their training edges,
    and keep the full 0..num_nodes-1 ID space so feature alignment stays intact."""
    names_by_index = {index: name for name, index in target_vocab.items()}
    target_sets = [
        {names_by_index[int(v)] for v in row.tolist() if int(v) != 0}
        for row in target_indices
    ]
    global_counts = Counter(t for targets in target_sets for t in targets)
    categories = {
        node: (
            "unannotated"
            if not targets
            else ("shared_target" if any(global_counts[t] > 1 for t in targets) else "no_shared_target")
        )
        for node, targets in enumerate(target_sets)
    }

    def target_category(node: int, fitting_targets: set[str]) -> ColdCategory:
        if not target_sets[node]:
            return "unannotated"
        return "shared_target" if (target_sets[node] & fitting_targets) else "no_shared_target"

    split_edges = {
        "train": benchmark.train_edges,
        "valid": benchmark.valid_edges,
        "test": benchmark.test_edges,
    }
    candidate_nodes = {
        cohort: {node for edge in edge_rows(edges) for node in edge}
        for cohort, edges in split_edges.items()
    }
    train_degree = Counter(node for edge in edge_rows(benchmark.train_edges) for node in edge)

    selected: dict[str, tuple[int, ...]] | None = None
    cold_nodes: set[int] = set()
    for attempt in range(COLD_SELECTION_ATTEMPTS):
        rng = random.Random(seed + attempt)
        attempt_selected: dict[str, tuple[int, ...]] = {}
        used: set[int] = set()
        failed = False
        for cohort in COLD_COHORT_NAMES:
            chosen_for_cohort: list[int] = []
            for category, quota in COLD_TARGET_QUOTAS.items():
                eligible = [
                    node
                    for node in candidate_nodes[cohort] - used
                    if categories[node] == category and train_degree[node] > max(COLD_SUPPORT_LEVELS)
                ]
                rng.shuffle(eligible)
                if len(eligible) < quota:
                    failed = True
                    break
                chosen = eligible[:quota]
                chosen_for_cohort.extend(chosen)
                used.update(chosen)
            if failed:
                break
            attempt_selected[cohort] = tuple(chosen_for_cohort)
        if failed:
            continue

        known = set(range(benchmark.num_nodes)) - used
        fitting_targets = set().union(*(target_sets[node] for node in known))
        for cohort, nodes in attempt_selected.items():
            if Counter(target_category(n, fitting_targets) for n in nodes) != Counter(COLD_TARGET_QUOTAS):
                failed = True
                break
            support_counts = Counter(
                cold for cold, _ in eligible_cold_edges(benchmark.train_edges, set(nodes), known)
            )
            if any(support_counts[n] < max(COLD_SUPPORT_LEVELS) + int(cohort == "train") for n in nodes):
                failed = True
                break
            query_counts = Counter(
                n for n, _ in eligible_cold_edges(split_edges[cohort], set(nodes), known)
            )
            if any(query_counts[n] == 0 for n in nodes):
                failed = True
                break
        if not failed:
            selected = attempt_selected
            cold_nodes = used
            break

    if selected is None:
        raise ValueError("Could not select stratified cold cohorts matching quotas and degree rules.")

    known_ids = tuple(sorted(set(range(benchmark.num_nodes)) - cold_nodes))
    known_set = set(known_ids)

    # Keep only training edges between known nodes (cold nodes have degree 0 during training)
    kept_train_pairs = [
        (u, v) for u, v in edge_rows(benchmark.train_edges) if u in known_set and v in known_set
    ]
    kept_train = torch.tensor(kept_train_pairs, dtype=torch.long)
    kept_train_edge_index = to_undirected(
        kept_train.t().contiguous(), num_nodes=benchmark.num_nodes
    )

    all_positive = (
        edge_rows(benchmark.train_edges)
        + edge_rows(benchmark.valid_edges)
        + edge_rows(benchmark.test_edges)
    )
    positive_keys = {cold_pair_key(edge, benchmark.num_nodes) for edge in all_positive}
    fitting_targets = set().union(*(target_sets[node] for node in known_ids))

    cohorts: dict[str, ColdCohort] = {}
    for cohort_name in COLD_COHORT_NAMES:
        node_ids = selected[cohort_name]
        support_candidates: dict[int, tuple[tuple[int, int], ...]] = {}
        train_rng = random.Random(seed + 11)
        for node in node_ids:
            support = eligible_cold_edges(benchmark.train_edges, {node}, known_set)
            if cohort_name == "train":
                train_rng.shuffle(support)
                support = support[: min(len(support) - 1, 2 * max(COLD_SUPPORT_LEVELS))]
            support_candidates[node] = tuple(support)

        queries = eligible_cold_edges(split_edges[cohort_name], set(node_ids), known_set)
        if cohort_name == "train":
            reserved = {
                cold_pair_key(edge, benchmark.num_nodes)
                for cands in support_candidates.values()
                for edge in cands
            }
            queries = [
                e for e in queries if cold_pair_key(e, benchmark.num_nodes) not in reserved
            ]
        queries.sort()

        query_count = Counter(node for node, _ in queries)
        negatives = []
        neg_rng = random.Random(seed + 101 + COLD_COHORT_NAMES.index(cohort_name))
        for cold_node, count in sorted(query_count.items()):
            candidates = [
                partner
                for partner in known_ids
                if partner != cold_node
                and cold_pair_key((cold_node, partner), benchmark.num_nodes) not in positive_keys
            ]
            if len(candidates) < count:
                raise ValueError(f"Not enough known non-edges for cold node {cold_node}.")
            negatives.extend((cold_node, partner) for partner in neg_rng.sample(candidates, count))

        cohorts[cohort_name] = ColdCohort(
            name=cohort_name,
            node_ids=node_ids,
            target_categories={n: target_category(n, fitting_targets) for n in node_ids},
            support_candidates=support_candidates,
            positive_edges=torch.tensor(queries, dtype=torch.long).reshape(-1, 2),
            positive_nodes=tuple(node for node, _ in queries),
            negative_edges=torch.tensor(negatives, dtype=torch.long).reshape(-1, 2),
            negative_nodes=tuple(node for node, _ in negatives),
        )

    protocol = ColdProtocol(
        known_node_ids=known_ids,
        train_edge_index=kept_train_edge_index,
        cohorts=cohorts,
    )

    return DDIDataset(
        num_nodes=benchmark.num_nodes,
        train_edges=kept_train,
        train_edge_index=kept_train_edge_index,
        valid_edges=cohorts["valid"].positive_edges,
        valid_negatives=cohorts["valid"].negative_edges,
        test_edges=cohorts["test"].positive_edges,
        test_negatives=cohorts["test"].negative_edges,
        split_name="cold",
        split_seed=seed,
        cold_protocol=protocol,
    )


def remap_cold_targets(
    indices: torch.Tensor,
    vocabulary: dict[str, int],
    fitting_nodes: set[int],
) -> tuple[torch.Tensor, dict[str, int], int]:
    """Restrict protein vocabulary to fitting nodes; map unseen cold-node proteins to <UNK>."""
    names_by_index = {index: name for name, index in vocabulary.items()}
    fitting_names = sorted(
        {
            names_by_index[int(idx)]
            for node in fitting_nodes
            for idx in indices[node].tolist()
            if int(idx) != 0
        }
    )
    fitting_vocab = {name: i + 1 for i, name in enumerate(fitting_names)}
    unknown_index = len(fitting_vocab) + 1
    mapping = torch.zeros(len(vocabulary) + 1, dtype=torch.long)
    for orig_idx, name in names_by_index.items():
        mapping[orig_idx] = fitting_vocab.get(name, unknown_index)
    return mapping[indices], fitting_vocab, unknown_index


def make_sparse_adjacency(
    edge_index: torch.Tensor,
    num_nodes: int,
    device: torch.device,
) -> torch.Tensor:
    edge_index = edge_index.cpu()
    values = torch.ones(edge_index.size(1), dtype=torch.float32)
    return (
        torch.sparse_coo_tensor(edge_index, values, size=(num_nodes, num_nodes))
        .coalesce()
        .to_sparse_csr()
        .to(device)
    )


# ==============================================================================
# 4 & 5. Model Architecture & Factory
# ==============================================================================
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
        if not hasattr(self, "target_emb") or target_indices is None:
            return features
        mask = target_indices.ne(0)
        vecs = self.target_emb(target_indices)
        mask_f = mask.unsqueeze(-1).to(vecs.dtype)
        pooled = (vecs * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        has_target = mask.any(dim=1, keepdim=True).to(vecs.dtype)
        return torch.cat((features, pooled, has_target), dim=-1)

    def forward(
        self,
        node_features: torch.Tensor | None = None,
        target_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.input_mode == "embeddings":
            return self.embedding.weight
        if node_features is None:
            raise ValueError(f"{self.input_mode} mode requires node_features.")

        feats = self._pool_targets(node_features, target_indices)
        if self.input_mode == "both":
            feats = torch.cat((self.embedding.weight, feats), dim=-1)
        return self.proj(feats)


class TwoLayerEncoder(nn.Module):
    """Unified 2-layer GNN encoder for GCN and GraphSAGE."""

    def __init__(
        self,
        arch: ModelName,
        node_input: NodeInput,
        dropout: float,
        latent_dim: int = LATENT_DIM,
    ) -> None:
        super().__init__()
        self.node_input = node_input
        self.dropout = dropout
        use_bn = arch == "sage"

        self.conv1 = (
            SAGEConv(latent_dim, latent_dim)
            if use_bn
            else GCNConv(latent_dim, latent_dim, cached=True)
        )
        self.conv2 = (
            SAGEConv(latent_dim, latent_dim)
            if use_bn
            else GCNConv(latent_dim, latent_dim, cached=True)
        )
        self.norm1 = nn.BatchNorm1d(latent_dim) if use_bn else nn.Identity()
        self.norm2 = nn.BatchNorm1d(latent_dim) if use_bn else nn.Identity()

    def forward(
        self,
        edge_index: torch.Tensor,
        node_features: torch.Tensor | None = None,
        target_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.node_input(node_features, target_indices)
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
    model_name: ModelName,
    num_nodes: int,
    feature_dim: int | None = None,
    input_mode: InputMode = "embeddings",
    dropout: float = 0.6,
    num_target_proteins: int = 0,
    target_embedding_dim: int = TARGET_PROTEIN_EMBEDDING_DIM,
) -> LinkPredictionModel:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name}.")
    if input_mode not in INPUT_MODES:
        raise ValueError(f"Unknown input mode: {input_mode}.")

    node_input = NodeInput(
        num_nodes=num_nodes,
        feature_dim=feature_dim,
        input_mode=input_mode,
        xavier_init=(model_name == "sage"),
        num_target_proteins=num_target_proteins if input_mode != "embeddings" else 0,
        target_embedding_dim=target_embedding_dim,
    )
    encoder = TwoLayerEncoder(model_name, node_input, dropout)
    decoder = MLPDecoder(LATENT_DIM, dropout) if model_name == "sage" else DotProductDecoder()
    return LinkPredictionModel(encoder, decoder)


# ==============================================================================
# 6. Training & Evaluation Helpers
# ==============================================================================
@dataclass(frozen=True)
class TrialConfig:
    dropout: float
    learning_rate: float
    batch_size: int


@dataclass(frozen=True)
class FitResult:
    best_epoch: int
    best_valid_hits20: float
    best_valid_hits50: float
    checkpoint: Path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def score_hits_at_k(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    k: int,
) -> float:
    if negative_scores.numel() < k:
        return float("nan")
    threshold = torch.topk(negative_scores, k).values[-1]
    return float((positive_scores > threshold).float().mean().item())


def prepare_split_inputs(
    split: DDIDataset,
    input_mode: InputMode,
    features: torch.Tensor,
    target_indices: torch.Tensor,
    target_vocab: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int, int | None, float]:
    """Prepare features, target indices, effective target vocab size, and cold target-masking args."""
    if input_mode == "embeddings":
        return None, None, 0, None, 0.0

    input_features = features.to(device)
    if split.split_name == "cold" and split.cold_protocol is not None:
        mapped_targets, fitting_vocab, unknown_idx = remap_cold_targets(
            target_indices,
            target_vocab,
            set(split.cold_protocol.known_node_ids),
        )
        return (
            input_features,
            mapped_targets.to(device),
            len(fitting_vocab) + 1,
            unknown_idx,
            COLD_TARGET_MASK_PROBABILITY,
        )

    has_targets = bool(target_vocab)
    return (
        input_features,
        target_indices.to(device) if has_targets else None,
        len(target_vocab),
        None,
        0.0,
    )


@torch.no_grad()
def evaluate_edges(
    model: LinkPredictionModel,
    train_adjacency: torch.Tensor,
    positive_edges: torch.Tensor,
    negative_edges: torch.Tensor,
    features: torch.Tensor | None,
    target_indices: torch.Tensor | None,
    evaluator: Evaluator,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    embeddings = model.encoder(train_adjacency, features, target_indices)

    def predict(edges: torch.Tensor) -> torch.Tensor:
        scores = []
        for start in range(0, edges.size(0), PREDICTION_BATCH_SIZE):
            batch = edges[start : start + PREDICTION_BATCH_SIZE].to(device)
            scores.append(model.decoder(embeddings, batch).cpu())
        return torch.cat(scores)

    positive_scores = predict(positive_edges)
    negative_scores = predict(negative_edges)
    hits20 = float(
        evaluator.eval({"y_pred_pos": positive_scores, "y_pred_neg": negative_scores})["hits@20"]
    )
    hits50 = score_hits_at_k(positive_scores, negative_scores, 50)
    return hits20, hits50


def train_epoch(
    model: LinkPredictionModel,
    split: DDIDataset,
    train_adjacency: torch.Tensor,
    features: torch.Tensor | None,
    target_indices: torch.Tensor | None,
    config: TrialConfig,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loader_generator: torch.Generator,
    unknown_target_index: int | None = None,
    target_mask_probability: float = 0.0,
) -> float:
    model.train()
    loader = DataLoader(
        split.train_edges,
        batch_size=config.batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    losses = []
    for positive_batch in loader:
        positive_batch = positive_batch.to(device)
        negative_batch = sample_undirected_negatives(
            split.train_edge_index,
            split.num_nodes,
            positive_batch.size(0),
        ).to(device)

        current_targets = target_indices
        if (
            target_indices is not None
            and unknown_target_index is not None
            and target_mask_probability > 0
        ):
            current_targets = target_indices.clone()
            known = target_indices.ne(0) & target_indices.ne(unknown_target_index)
            replace = torch.rand(target_indices.shape, device=device) < target_mask_probability
            current_targets[known & replace] = unknown_target_index

        optimizer.zero_grad()
        embeddings = model.encoder(train_adjacency, features, current_targets)
        positive_logits = model.decoder(embeddings, positive_batch)
        negative_logits = model.decoder(embeddings, negative_batch)
        loss = F.binary_cross_entropy_with_logits(
            positive_logits, torch.ones_like(positive_logits)
        ) + F.binary_cross_entropy_with_logits(
            negative_logits, torch.zeros_like(negative_logits)
        )
        if not torch.isfinite(loss).item():
            raise RuntimeError("Training produced a non-finite loss.")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    return fmean(losses)


# ==============================================================================
# 7. Search & Final Testing Across All Splits
# ==============================================================================
def is_valid_setting(split_name: str, model_name: str, input_mode: str) -> bool:
    """Cold split runs exclusively with GraphSAGE + node features."""
    if split_name == "cold":
        return model_name == "sage" and input_mode == "features"
    return True


def sample_trial_config(
    rng: random.Random,
    model_name: ModelName,
    input_mode: InputMode,
) -> TrialConfig:
    dropout_min, dropout_max, lr_min, lr_max, batch_sizes = SEARCH_SPACES[(model_name, input_mode)]
    log_lr = rng.uniform(math.log(lr_min), math.log(lr_max))
    learning_rate = math.trunc(math.exp(log_lr) * 100_000) / 100_000
    dropout = rng.randint(round(dropout_min * 100), round(dropout_max * 100)) / 100
    return TrialConfig(dropout, learning_rate, rng.choice(batch_sizes))


def fit_trial(
    split: DDIDataset,
    model_name: ModelName,
    input_mode: InputMode,
    config: TrialConfig,
    features: torch.Tensor,
    target_indices: torch.Tensor,
    target_vocab: dict[str, int],
    train_adjacency: torch.Tensor,
    evaluator: Evaluator,
    device: torch.device,
    seed: int,
    checkpoint: Path,
) -> FitResult:
    set_seed(seed)
    input_features, input_targets, effective_vocab_size, unknown_idx, mask_prob = (
        prepare_split_inputs(split, input_mode, features, target_indices, target_vocab, device)
    )
    model = build_model(
        model_name,
        split.num_nodes,
        features.size(1),
        input_mode,
        config.dropout,
        effective_vocab_size,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loader_generator = torch.Generator(device="cpu").manual_seed(seed)

    best_hits20 = float("-inf")
    best_hits50 = 0.0
    best_epoch = 0
    stale_checks = 0
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, MAX_EPOCHS + 1):
        started = time.perf_counter()
        loss = train_epoch(
            model,
            split,
            train_adjacency,
            input_features,
            input_targets,
            config,
            optimizer,
            device,
            loader_generator,
            unknown_target_index=unknown_idx,
            target_mask_probability=mask_prob,
        )
        if epoch != 1 and epoch % VALIDATION_INTERVAL:
            print(f"{split.split_name}/{model_name}/{input_mode} epoch={epoch} loss={loss:.4f}")
            continue

        valid20, valid50 = evaluate_edges(
            model,
            train_adjacency,
            split.valid_edges,
            split.valid_negatives,
            input_features,
            input_targets,
            evaluator,
            device,
        )
        print(
            f"{split.split_name}/{model_name}/{input_mode} epoch={epoch} "
            f"loss={loss:.4f} valid@20={valid20:.4f} valid@50={valid50:.4f} "
            f"seconds={time.perf_counter() - started:.1f}",
            flush=True,
        )
        if valid20 > best_hits20:
            best_hits20, best_hits50, best_epoch = valid20, valid50, epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model": model_name,
                    "input_mode": input_mode,
                    "dropout": config.dropout,
                    "learning_rate": config.learning_rate,
                    "batch_size": config.batch_size,
                    "seed": seed,
                    "split": split.split_name,
                    "split_seed": split.split_seed,
                    "best_epoch": best_epoch,
                    "best_valid_hits20": best_hits20,
                    "best_valid_hits50": best_hits50,
                    "effective_vocab_size": effective_vocab_size,
                },
                checkpoint,
            )
            stale_checks = 0
        else:
            stale_checks += 1
            if stale_checks >= EARLY_STOPPING_CHECKS:
                break

    if best_epoch == 0:
        raise RuntimeError("Training ended without a validation-selected checkpoint.")
    return FitResult(best_epoch, best_hits20, best_hits50, checkpoint)


TRIAL_CSV_FIELDS = (
    "split", "split_seed", "model", "input_mode", "trial", "seed", "dropout",
    "learning_rate", "batch_size", "best_epoch", "best_valid_hits20",
    "best_valid_hits50", "checkpoint",
)


def run_search(
    splits: list[DDIDataset],
    features: torch.Tensor,
    target_indices: torch.Tensor,
    target_vocab: dict[str, int],
    adjacencies: dict[str, torch.Tensor],
    evaluator: Evaluator,
    device: torch.device,
    run_dir: Path,
) -> Path:
    trial_csv = run_dir / "trials.csv"
    trial_csv.parent.mkdir(parents=True, exist_ok=True)
    with trial_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_CSV_FIELDS)
        writer.writeheader()
        for idx, split in enumerate(splits):
            rng = random.Random(SEARCH_SEED + idx)
            for model_name in MODEL_NAMES:
                for input_mode in INPUT_MODES:
                    if not is_valid_setting(split.split_name, model_name, input_mode):
                        continue
                    for trial in range(1, TRIALS_PER_SETTING + 1):
                        config = sample_trial_config(rng, model_name, input_mode)
                        checkpoint = (
                            run_dir
                            / "checkpoints"
                            / split.split_name
                            / f"{model_name}_{input_mode}_trial{trial:02d}.pt"
                        )
                        fit = fit_trial(
                            split,
                            model_name,
                            input_mode,
                            config,
                            features,
                            target_indices,
                            target_vocab,
                            adjacencies[split.split_name],
                            evaluator,
                            device,
                            SEARCH_SEED,
                            checkpoint,
                        )
                        writer.writerow(
                            {
                                "split": split.split_name,
                                "split_seed": split.split_seed,
                                "model": model_name,
                                "input_mode": input_mode,
                                "trial": trial,
                                "seed": SEARCH_SEED,
                                "dropout": config.dropout,
                                "learning_rate": config.learning_rate,
                                "batch_size": config.batch_size,
                                "best_epoch": fit.best_epoch,
                                "best_valid_hits20": fit.best_valid_hits20,
                                "best_valid_hits50": fit.best_valid_hits50,
                                "checkpoint": fit.checkpoint.resolve(),
                            }
                        )
                        file.flush()
    return trial_csv


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty results file: {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def select_best_trials(
    trial_csv: Path,
    split_names: set[str],
) -> dict[tuple[str, str, str], dict[str, str]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    with trial_csv.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["split"] in split_names:
                key = (row["split"], row["model"], row["input_mode"])
                grouped.setdefault(key, []).append(row)
    return {
        key: max(rows, key=lambda row: float(row["best_valid_hits20"]))
        for key, rows in grouped.items()
    }


def run_final_tests(
    trial_csv: Path,
    splits: list[DDIDataset],
    features: torch.Tensor,
    target_indices: torch.Tensor,
    target_vocab: dict[str, int],
    adjacencies: dict[str, torch.Tensor],
    evaluator: Evaluator,
    device: torch.device,
    run_dir: Path,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    selected = select_best_trials(trial_csv, {split.split_name for split in splits})
    results: list[dict[str, Any]] = []
    for split in splits:
        for model_name in MODEL_NAMES:
            for input_mode in INPUT_MODES:
                if not is_valid_setting(split.split_name, model_name, input_mode):
                    continue
                chosen = selected[(split.split_name, model_name, input_mode)]
                config = TrialConfig(
                    dropout=float(chosen["dropout"]),
                    learning_rate=float(chosen["learning_rate"]),
                    batch_size=int(chosen["batch_size"]),
                )
                input_features, input_targets, effective_vocab_size, _, _ = prepare_split_inputs(
                    split, input_mode, features, target_indices, target_vocab, device
                )
                for seed in FINAL_SEEDS:
                    checkpoint = (
                        run_dir
                        / "final_checkpoints"
                        / split.split_name
                        / f"{model_name}_{input_mode}_seed{seed}.pt"
                    )
                    fit = fit_trial(
                        split,
                        model_name,
                        input_mode,
                        config,
                        features,
                        target_indices,
                        target_vocab,
                        adjacencies[split.split_name],
                        evaluator,
                        device,
                        seed,
                        checkpoint,
                    )
                    state = torch.load(checkpoint, map_location=device, weights_only=True)
                    model = build_model(
                        model_name,
                        split.num_nodes,
                        features.size(1),
                        input_mode,
                        config.dropout,
                        effective_vocab_size,
                    ).to(device)
                    model.load_state_dict(state["model_state_dict"])
                    test20, test50 = evaluate_edges(
                        model,
                        adjacencies[split.split_name],
                        split.test_edges,
                        split.test_negatives,
                        input_features,
                        input_targets,
                        evaluator,
                        device,
                    )
                    results.append(
                        {
                            "split": split.split_name,
                            "split_seed": split.split_seed,
                            "model": model_name,
                            "input_mode": input_mode,
                            "search_trial": chosen["trial"],
                            "seed": seed,
                            "dropout": config.dropout,
                            "learning_rate": config.learning_rate,
                            "batch_size": config.batch_size,
                            "best_epoch": fit.best_epoch,
                            "valid_hits20": fit.best_valid_hits20,
                            "valid_hits50": fit.best_valid_hits50,
                            "test_hits20": test20,
                            "test_hits50": test50,
                            "checkpoint": str(checkpoint.resolve()),
                        }
                    )
                    print(
                        f"Final {split.split_name}/{model_name}/{input_mode} "
                        f"seed={seed}: test@20={test20:.4f} test@50={test50:.4f}",
                        flush=True,
                    )

    final_csv = run_dir / "final_results.csv"
    summary_csv = run_dir / "final_summary.csv"
    write_rows(final_csv, results)

    summaries = []
    for key in sorted({(r["split"], r["model"], r["input_mode"]) for r in results}):
        subset = [
            row for row in results if (row["split"], row["model"], row["input_mode"]) == key
        ]
        summary: dict[str, Any] = {
            "split": key[0],
            "model": key[1],
            "input_mode": key[2],
            "seeds": ",".join(str(row["seed"]) for row in subset),
        }
        for metric in ("valid_hits20", "valid_hits50", "test_hits20", "test_hits50"):
            values = [float(row[metric]) for row in subset]
            summary[f"{metric}_mean"] = fmean(values)
            summary[f"{metric}_std"] = stdev(values) if len(values) > 1 else 0.0
        summaries.append(summary)
    write_rows(summary_csv, summaries)
    return final_csv, summary_csv, results


# ==============================================================================
# 8. Optional Diagnostics & Cold Support-Shot Evaluation
# ==============================================================================
def score_search_checkpoints(
    trial_csv: Path,
    splits: list[DDIDataset],
    features: torch.Tensor,
    target_indices: torch.Tensor,
    target_vocab: dict[str, int],
    adjacencies: dict[str, torch.Tensor],
    evaluator: Evaluator,
    device: torch.device,
    run_dir: Path,
) -> Path:
    split_by_name = {split.split_name: split for split in splits}
    rows = []
    with trial_csv.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            split = split_by_name[row["split"]]
            state = torch.load(row["checkpoint"], map_location=device, weights_only=True)
            model_name: ModelName = row["model"]  # type: ignore[assignment]
            input_mode: InputMode = row["input_mode"]  # type: ignore[assignment]
            input_features, input_targets, effective_vocab_size, _, _ = prepare_split_inputs(
                split, input_mode, features, target_indices, target_vocab, device
            )
            model = build_model(
                model_name,
                split.num_nodes,
                features.size(1),
                input_mode,
                float(row["dropout"]),
                effective_vocab_size,
            ).to(device)
            model.load_state_dict(state["model_state_dict"])
            test20, test50 = evaluate_edges(
                model,
                adjacencies[split.split_name],
                split.test_edges,
                split.test_negatives,
                input_features,
                input_targets,
                evaluator,
                device,
            )
            rows.append(
                {
                    **row,
                    "test_hits20": test20,
                    "test_hits50": test50,
                    "valid_test_gap_hits20": float(row["best_valid_hits20"]) - test20,
                }
            )
    output = run_dir / "checkpoint_test_diagnostics.csv"
    write_rows(output, rows)
    return output


@torch.no_grad()
def evaluate_cold_support_curve(
    cold_split: DDIDataset,
    final_results: list[dict[str, Any]],
    features: torch.Tensor,
    target_indices: torch.Tensor,
    target_vocab: dict[str, int],
    device: torch.device,
    run_dir: Path,
) -> None:
    """Evaluate final saved cold-split models across k=0,1,2,5... support edges."""
    if cold_split.cold_protocol is None:
        return
    protocol = cold_split.cold_protocol
    cold_runs = [r for r in final_results if r["split"] == "cold"]
    if not cold_runs:
        return

    input_features, input_targets, effective_vocab_size, _, _ = prepare_split_inputs(
        cold_split, "features", features, target_indices, target_vocab, device
    )
    metrics: list[dict[str, Any]] = []

    for run in cold_runs:
        state = torch.load(run["checkpoint"], map_location=device, weights_only=True)
        model = build_model(
            "sage",
            cold_split.num_nodes,
            features.size(1),
            "features",
            float(run["dropout"]),
            effective_vocab_size,
        ).to(device)
        model.load_state_dict(state["model_state_dict"])
        model.eval()

        for cohort_name, cohort in protocol.cohorts.items():
            for repeat in range(COLD_SUPPORT_REPEATS):
                support_seed = int(run["seed"]) + 10_000 * (repeat + 1)
                for support_level in COLD_SUPPORT_LEVELS:
                    rng = random.Random(support_seed)
                    support_edges: list[tuple[int, int]] = []
                    for node in cohort.node_ids:
                        cands = list(cohort.support_candidates[node])
                        rng.shuffle(cands)
                        support_edges.extend(cands[:support_level])

                    combined = protocol.train_edge_index
                    if support_edges:
                        sup_tensor = torch.tensor(support_edges, dtype=torch.long).t().contiguous()
                        combined = torch.cat((combined, sup_tensor), dim=1)
                    inf_edge_index = to_undirected(
                        combined, num_nodes=cold_split.num_nodes
                    ).to(device)

                    h = model.encoder(inf_edge_index, input_features, input_targets)
                    pos_scores = model.decoder(h, cohort.positive_edges.to(device)).cpu()
                    neg_scores = model.decoder(h, cohort.negative_edges.to(device)).cpu()

                    groups = {
                        "overall": set(cohort.node_ids),
                        **{
                            cat: {
                                n for n in cohort.node_ids if cohort.target_categories[n] == cat
                            }
                            for cat in COLD_TARGET_QUOTAS
                        },
                    }
                    for group_name, group_nodes in groups.items():
                        pos_idx = [
                            i for i, n in enumerate(cohort.positive_nodes) if n in group_nodes
                        ]
                        neg_idx = [
                            i for i, n in enumerate(cohort.negative_nodes) if n in group_nodes
                        ]
                        if not pos_idx:
                            continue
                        metrics.append(
                            {
                                "seed": run["seed"],
                                "cohort": cohort_name,
                                "support_level": support_level,
                                "repeat": repeat,
                                "target_group": group_name,
                                "num_nodes": len(group_nodes),
                                "hits20": score_hits_at_k(pos_scores[pos_idx], neg_scores[neg_idx], 20),
                                "hits50": score_hits_at_k(pos_scores[pos_idx], neg_scores[neg_idx], 50),
                            }
                        )

    cold_dir = run_dir / "cold_support_curve"
    write_rows(cold_dir / "metrics_by_seed.csv", metrics)
    print(f"Cold support-level evaluation saved under {cold_dir}")


# ==============================================================================
# 9. Main Entrypoint
# ==============================================================================
def new_run_directory() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_ROOT / f"workflow_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def run_all() -> None:
    if not SPLIT_PROTOCOLS:
        raise ValueError("SPLIT_PROTOCOLS must include at least one split.")
    if RUN_FINAL_TESTING and not RUN_SEARCH:
        raise ValueError("RUN_FINAL_TESTING requires RUN_SEARCH.")
    if RUN_ALL_CHECKPOINT_DIAGNOSTICS and not RUN_SEARCH:
        raise ValueError("Checkpoint diagnostics require RUN_SEARCH.")

    run_dir = new_run_directory()
    print(f"Run directory: {run_dir.resolve()}")
    with (run_dir / "run_config.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "dataset": "ogbl-ddi",
                "split_protocols": SPLIT_PROTOCOLS,
                "random_split_seed": RANDOM_SPLIT_SEED,
                "search_seed": SEARCH_SEED,
                "final_seeds": FINAL_SEEDS,
                "models": MODEL_NAMES,
                "input_modes": INPUT_MODES,
                "trials_per_setting": TRIALS_PER_SETTING,
                "max_epochs": MAX_EPOCHS,
                "validation_interval": VALIDATION_INTERVAL,
                "early_stopping_checks": EARLY_STOPPING_CHECKS,
                "cold_support_levels": COLD_SUPPORT_LEVELS,
                "cold_target_quotas": COLD_TARGET_QUOTAS,
            },
            file,
            indent=2,
        )

    benchmark = load_dataset(DATASET_ROOT)
    print(f"Loaded official split with {benchmark.num_nodes:,} nodes.")

    features = load_node_features(ENRICHED_NODES_CSV, benchmark.num_nodes)
    print(f"Node feature coverage: {features.stats}")

    split_builders = {
        "benchmark": lambda: benchmark,
        "random": lambda: make_random_split(benchmark, RANDOM_SPLIT_SEED),
        "cold": lambda: make_cold_split(
            benchmark, features.target_indices, features.target_vocab, RANDOM_SPLIT_SEED
        ),
    }
    splits = [split_builders[name]() for name in SPLIT_PROTOCOLS]
    for split in splits:
        print(
            f"{split.split_name}: train={len(split.train_edges):,}, "
            f"valid={len(split.valid_edges):,}, test={len(split.test_edges):,}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    adjacencies = {
        split.split_name: make_sparse_adjacency(split.train_edge_index, split.num_nodes, device)
        for split in splits
    }
    evaluator = Evaluator(name="ogbl-ddi")

    trial_csv: Path | None = None
    if RUN_SEARCH:
        trial_csv = run_search(
            splits,
            features.fingerprints,
            features.target_indices,
            features.target_vocab,
            adjacencies,
            evaluator,
            device,
            run_dir,
        )
        print(f"Search trial table: {trial_csv.resolve()}")

    final_results: list[dict[str, Any]] = []
    if RUN_FINAL_TESTING and trial_csv is not None:
        final_csv, summary_csv, final_results = run_final_tests(
            trial_csv,
            splits,
            features.fingerprints,
            features.target_indices,
            features.target_vocab,
            adjacencies,
            evaluator,
            device,
            run_dir,
        )
        print(f"Final test results: {final_csv.resolve()}")
        print(f"Final summary: {summary_csv.resolve()}")

    if RUN_ALL_CHECKPOINT_DIAGNOSTICS and trial_csv is not None:
        diagnostic_csv = score_search_checkpoints(
            trial_csv,
            splits,
            features.fingerprints,
            features.target_indices,
            features.target_vocab,
            adjacencies,
            evaluator,
            device,
            run_dir,
        )
        print(f"Diagnostic test scores (not for selection): {diagnostic_csv.resolve()}")

    if RUN_COLD_SUPPORT_CURVE and final_results:
        cold_split = next((s for s in splits if s.split_name == "cold"), None)
        if cold_split is not None:
            evaluate_cold_support_curve(
                cold_split,
                final_results,
                features.fingerprints,
                features.target_indices,
                features.target_vocab,
                device,
                run_dir,
            )

    print("Workflow complete.")


if __name__ == "__main__":
    run_all()