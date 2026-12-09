# ######################################################################################## [markdown]
# # Feature-based GraphSAGE
#
# Train and evaluate GraphSAGE with Morgan fingerprints, target annotations,
# and transporter annotations on the official OGB-DDI splits.

# ########################################################################################
# Imports

from __future__ import annotations

import csv
import random
import time
from collections import Counter
from dataclasses import dataclass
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
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import negative_sampling, to_undirected

from part2.data import DDISplit

# ######################################################################################## [markdown]
# ## Configuration
#
# Edit this section to change data locations, model/training hyperparameters,
# or runtime behavior.

# ########################################################################################
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_NAME = "ogbl-ddi"
DATASET_ROOT = PROJECT_ROOT / "dataset"
FEATURE_CSV = PROJECT_ROOT / "enriched_nodes.csv"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "testbook"
CHECKPOINT_NAME = "best_graphsage_features.pt"
COLD_START_OUTPUT_DIR = OUTPUT_DIR / "cold_start"
COLD_START_CHECKPOINT_NAME = "best_graphsage_features.pt"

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
SEED = 42
DEVICE = "auto"
RUN_COLD_START = True
COLD_START_SUPPORT_LEVELS = (0, 1, 2, 5, 10, 20, 50, 100, 200)
COLD_START_SUPPORT_REPEATS = 3
COLD_START_TARGET_QUOTAS = {
    "unannotated": 10,
    "shared_target": 5,
    "no_shared_target": 5,
}
COLD_START_SELECTION_ATTEMPTS = 500
COLD_START_UNKNOWN_MASK_PROBABILITY = 0.15
COLD_START_COHORT_NAMES = ("train", "valid", "test")

RDLogger.DisableLog("rdApp.*")


# ######################################################################################## [markdown]
# ## Data loading and features

# ########################################################################################
@dataclass(frozen=True)
class NodeFeatures:
    fingerprints: torch.Tensor
    protein_indices: torch.Tensor
    transporter_indices: torch.Tensor
    protein_vocab: dict[str, int]
    transporter_vocab: dict[str, int]
    stats: dict[str, int]


ColdTargetCategory = Literal["unannotated", "shared_target", "no_shared_target"]


@dataclass(frozen=True)
class ColdStartCohort:
    name: str
    node_ids: tuple[int, ...]
    target_categories: dict[int, ColdTargetCategory]
    support_candidates: dict[int, tuple[tuple[int, int], ...]]
    positive_edges: torch.Tensor
    positive_nodes: tuple[int, ...]
    negative_edges: torch.Tensor
    negative_nodes: tuple[int, ...]


@dataclass(frozen=True)
class ColdStartProtocol:
    split_name: str
    split_seed: int | None
    num_nodes: int
    known_node_ids: tuple[int, ...]
    train_edges: torch.Tensor
    train_edge_index: torch.Tensor
    all_known_positive_edges: torch.Tensor
    cohorts: dict[str, ColdStartCohort]


def load_graph_data(dataset_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load OGB graph/splits while preserving compatibility with legacy pickles."""
    original_torch_load = torch.load

    def load_ogb_pickle(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = load_ogb_pickle
    try:
        dataset = LinkPropPredDataset(name=DATASET_NAME, root=str(dataset_root))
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


# ######################################################################################## [markdown]
# ## Cold-start protocol

# ########################################################################################
def _cold_edge_rows(edges: torch.Tensor) -> list[tuple[int, int]]:
    return [
        (int(source), int(target))
        for source, target in edges.detach().cpu().tolist()
    ]


def _cold_pair_key(edge: tuple[int, int], num_nodes: int) -> int:
    lower, upper = sorted(edge)
    return lower * num_nodes + upper


def _training_annotation_inputs(
    indices: torch.Tensor,
    full_vocab: dict[str, int],
    training_node_ids: set[int],
) -> tuple[torch.Tensor, dict[str, int], int]:
    names_by_index = {index: name for name, index in full_vocab.items()}
    training_names = sorted(
        {
            names_by_index[int(index)]
            for node_id in training_node_ids
            for index in indices[node_id].tolist()
            if int(index) != 0
        }
    )
    training_vocab = {
        name: index + 1 for index, name in enumerate(training_names)
    }
    unknown_index = len(training_vocab) + 1
    index_mapping = torch.zeros(len(full_vocab) + 1, dtype=torch.long)
    for original_index, name in names_by_index.items():
        index_mapping[original_index] = training_vocab.get(name, unknown_index)
    return index_mapping[indices], training_vocab, unknown_index


def _eligible_cold_edges(
    edges: torch.Tensor,
    cold_nodes: set[int],
    known_nodes: set[int],
) -> list[tuple[int, int]]:
    eligible = []
    for source, target in _cold_edge_rows(edges):
        if source in cold_nodes and target in known_nodes:
            eligible.append((source, target))
        elif target in cold_nodes and source in known_nodes:
            eligible.append((target, source))
    return eligible


def _select_cold_nodes(
    split: DDISplit,
    target_sets: list[set[str]],
    seed: int,
    max_support: int,
) -> tuple[dict[str, tuple[int, ...]], set[int], set[int]]:
    split_edges = {
        "train": split.train_edges,
        "valid": split.valid_edges,
        "test": split.test_edges,
    }
    candidates = {
        name: set(int(node) for node in edges.reshape(-1).tolist())
        for name, edges in split_edges.items()
    }
    target_counts = Counter(
        target for node_targets in target_sets for target in node_targets
    )
    potential_categories = {}
    for node_id, node_targets in enumerate(target_sets):
        if not node_targets:
            potential_categories[node_id] = "unannotated"
        elif any(target_counts[target] > 1 for target in node_targets):
            potential_categories[node_id] = "shared_target"
        else:
            potential_categories[node_id] = "no_shared_target"
    train_degree = Counter(
        int(node) for node in split.train_edges.reshape(-1).tolist()
    )

    for attempt in range(COLD_START_SELECTION_ATTEMPTS):
        rng = random.Random(seed + attempt)
        selected: dict[str, tuple[int, ...]] = {}
        used_nodes: set[int] = set()
        failed = False
        for cohort_name in COLD_START_COHORT_NAMES:
            cohort_nodes = []
            for category, count in COLD_START_TARGET_QUOTAS.items():
                eligible = [
                    node
                    for node in candidates[cohort_name] - used_nodes
                    if potential_categories[node] == category
                    and train_degree[node] > max_support
                ]
                rng.shuffle(eligible)
                if len(eligible) < count:
                    failed = True
                    break
                cohort_nodes.extend(eligible[:count])
                used_nodes.update(eligible[:count])
            if failed:
                break
            selected[cohort_name] = tuple(cohort_nodes)
        if failed:
            continue

        cold_nodes = used_nodes
        known_nodes = set(range(split.num_nodes)) - cold_nodes
        fit_targets = set().union(*(target_sets[node] for node in known_nodes))
        valid = True
        for cohort_name, node_ids in selected.items():
            observed = Counter(
                "unannotated"
                if not target_sets[node]
                else (
                    "shared_target"
                    if target_sets[node] & fit_targets
                    else "no_shared_target"
                )
                for node in node_ids
            )
            if observed != Counter(COLD_START_TARGET_QUOTAS):
                valid = False
                break
            support_counts = Counter()
            for source, target in _cold_edge_rows(split.train_edges):
                if source in node_ids and target in known_nodes:
                    support_counts[source] += 1
                elif target in node_ids and source in known_nodes:
                    support_counts[target] += 1
            minimum_support = max_support + int(cohort_name == "train")
            if any(support_counts[node] < minimum_support for node in node_ids):
                valid = False
                break
            query_counts = Counter(
                source
                for source, _ in _eligible_cold_edges(
                    split_edges[cohort_name],
                    set(node_ids),
                    known_nodes,
                )
            )
            if any(query_counts[node] == 0 for node in node_ids):
                valid = False
                break
        if valid:
            return selected, cold_nodes, known_nodes

    raise ValueError(
        "Could not select the configured cold-start cohorts with the requested "
        "target quotas, support levels, and query edges. Reduce the cohort or "
        "support requirements, or inspect feature annotations and splits."
    )


def _build_cold_start_protocol(
    split: DDISplit,
    features: NodeFeatures,
) -> ColdStartProtocol:
    names_by_index = {
        index: name for name, index in features.protein_vocab.items()
    }
    target_sets = [
        {
            names_by_index[int(index)]
            for index in row.tolist()
            if int(index) != 0
        }
        for row in features.protein_indices
    ]
    selected, _, known_node_set = _select_cold_nodes(
        split,
        target_sets,
        SEED,
        max(COLD_START_SUPPORT_LEVELS),
    )
    known_nodes = tuple(sorted(known_node_set))
    known_set = set(known_nodes)
    node_to_local = {node: index for index, node in enumerate(known_nodes)}
    train_edges = [
        edge
        for edge in _cold_edge_rows(split.train_edges)
        if edge[0] in known_set and edge[1] in known_set
    ]
    local_train_edges = torch.tensor(
        [(node_to_local[source], node_to_local[target]) for source, target in train_edges],
        dtype=torch.long,
    ).reshape(-1, 2)
    train_edge_index = to_undirected(
        local_train_edges.t().contiguous(),
        num_nodes=len(known_nodes),
    )

    all_positive_edges = (
        _cold_edge_rows(split.train_edges)
        + _cold_edge_rows(split.valid_edges)
        + _cold_edge_rows(split.test_edges)
    )
    all_positive_keys = {
        _cold_pair_key(edge, split.num_nodes) for edge in all_positive_edges
    }
    all_known_positive_edges = [
        edge
        for edge in all_positive_edges
        if edge[0] in known_set and edge[1] in known_set
    ]
    fit_targets = set().union(*(target_sets[node] for node in known_nodes))
    cohorts: dict[str, ColdStartCohort] = {}

    for cohort_name in COLD_START_COHORT_NAMES:
        node_ids = selected[cohort_name]
        cohort_node_set = set(node_ids)
        support_candidates: dict[int, tuple[tuple[int, int], ...]] = {}
        train_support_rng = random.Random(SEED + 11)
        for node in node_ids:
            support_edges = _eligible_cold_edges(
                split.train_edges,
                {node},
                known_set,
            )
            if cohort_name == "train":
                train_support_rng.shuffle(support_edges)
                reserve_count = min(
                    len(support_edges) - 1,
                    max(COLD_START_SUPPORT_LEVELS) * 2,
                )
                support_edges = support_edges[:reserve_count]
            support_candidates[node] = tuple(support_edges)

        source_edges = {
            "train": split.train_edges,
            "valid": split.valid_edges,
            "test": split.test_edges,
        }[cohort_name]
        query_edges = _eligible_cold_edges(
            source_edges,
            cohort_node_set,
            known_set,
        )
        if cohort_name == "train":
            reserved_keys = {
                _cold_pair_key(edge, split.num_nodes)
                for candidates_for_node in support_candidates.values()
                for edge in candidates_for_node
            }
            query_edges = [
                edge
                for edge in query_edges
                if _cold_pair_key(edge, split.num_nodes) not in reserved_keys
            ]
        query_edges.sort()
        if not query_edges:
            raise ValueError(f"{cohort_name} cold-start cohort has no query positives.")

        negatives = []
        query_counts = Counter(source for source, _ in query_edges)
        negative_rng = random.Random(
            SEED + 101 + COLD_START_COHORT_NAMES.index(cohort_name)
        )
        for cold_node, count in sorted(query_counts.items()):
            eligible_known_nodes = [
                partner
                for partner in known_nodes
                if partner != cold_node
                and _cold_pair_key((cold_node, partner), split.num_nodes)
                not in all_positive_keys
            ]
            if len(eligible_known_nodes) < count:
                raise ValueError(
                    f"Cold node {cold_node} has {count} positive queries but only "
                    f"{len(eligible_known_nodes)} known non-interacting partners."
                )
            negatives.extend(
                (cold_node, partner)
                for partner in negative_rng.sample(eligible_known_nodes, count)
            )

        categories: dict[int, ColdTargetCategory] = {}
        for node in node_ids:
            if not target_sets[node]:
                categories[node] = "unannotated"
            elif target_sets[node] & fit_targets:
                categories[node] = "shared_target"
            else:
                categories[node] = "no_shared_target"
        cohorts[cohort_name] = ColdStartCohort(
            name=cohort_name,
            node_ids=node_ids,
            target_categories=categories,
            support_candidates=support_candidates,
            positive_edges=torch.tensor(query_edges, dtype=torch.long).reshape(-1, 2),
            positive_nodes=tuple(source for source, _ in query_edges),
            negative_edges=torch.tensor(negatives, dtype=torch.long).reshape(-1, 2),
            negative_nodes=tuple(source for source, _ in negatives),
        )

    return ColdStartProtocol(
        split_name=split.split_name,
        split_seed=split.split_seed,
        num_nodes=split.num_nodes,
        known_node_ids=known_nodes,
        train_edges=local_train_edges,
        train_edge_index=train_edge_index,
        all_known_positive_edges=torch.tensor(
            all_known_positive_edges,
            dtype=torch.long,
        ).reshape(-1, 2),
        cohorts=cohorts,
    )


def _choose_cold_support(
    cohort: ColdStartCohort,
    eligible_nodes: tuple[int, ...],
    support_level: int,
    support_seed: int,
) -> list[tuple[int, int]]:
    rng = random.Random(support_seed)
    selected = []
    for node in eligible_nodes:
        candidates = list(cohort.support_candidates[node])
        rng.shuffle(candidates)
        selected.extend(candidates[:support_level])
    return selected


# ######################################################################################## [markdown]
# ## GraphSAGE model

# ########################################################################################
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


# ######################################################################################## [markdown]
# ## Evaluation and training helpers

# ########################################################################################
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


def _mask_annotation_indices(
    indices: torch.Tensor,
    unknown_index: int | None,
    probability: float,
) -> torch.Tensor:
    if unknown_index is None or probability <= 0:
        return indices
    masked = indices.clone()
    known_mask = indices.ne(0) & indices.ne(unknown_index)
    replace_mask = torch.rand(indices.shape, device=indices.device) < probability
    masked[known_mask & replace_mask] = unknown_index
    return masked


def train_epoch(
    model: GraphSAGEModel,
    train_edges: torch.Tensor,
    train_edge_index: torch.Tensor,
    features: NodeFeatures,
    optimizer: torch.optim.Optimizer,
    loader_generator: torch.Generator,
    device: torch.device,
    unknown_protein_index: int | None = None,
    unknown_transporter_index: int | None = None,
    annotation_mask_probability: float = 0.0,
    negative_exclusion_edge_index: torch.Tensor | None = None,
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
            edge_index=(
                train_edge_index
                if negative_exclusion_edge_index is None
                else negative_exclusion_edge_index
            ),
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
        batch_protein_indices = _mask_annotation_indices(
            protein_indices,
            unknown_protein_index,
            annotation_mask_probability,
        )
        batch_transporter_indices = _mask_annotation_indices(
            transporter_indices,
            unknown_transporter_index,
            annotation_mask_probability,
        )
        node_embeddings = model.encoder(
            edge_index,
            fingerprints,
            batch_protein_indices,
            batch_transporter_indices,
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


# ######################################################################################## [markdown]
# ## Cold-start training and evaluation

# ########################################################################################
def _cold_hits_at_k(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    k: int,
) -> float | None:
    if negative_scores.numel() < k:
        return None
    threshold = torch.topk(negative_scores, k).values[-1]
    return float((positive_scores > threshold).float().mean().item())


def _remap_cold_edges(
    edges: list[tuple[int, int]],
    node_to_local: dict[int, int],
) -> torch.Tensor:
    if not edges:
        return torch.empty((0, 2), dtype=torch.long)
    return torch.tensor(
        [(node_to_local[source], node_to_local[target]) for source, target in edges],
        dtype=torch.long,
    )


@torch.no_grad()
def evaluate_cold_cohort(
    model: GraphSAGEModel,
    protocol: ColdStartProtocol,
    cohort: ColdStartCohort,
    features: NodeFeatures,
    device: torch.device,
    support_level: int,
    support_seed: int,
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    model.eval()
    eligible_nodes = tuple(
        node
        for node in cohort.node_ids
        if len(cohort.support_candidates[node]) >= support_level
    )
    eligible_set = set(eligible_nodes)
    positive_indices = [
        index
        for index, node in enumerate(cohort.positive_nodes)
        if node in eligible_set
    ]
    negative_indices = [
        index
        for index, node in enumerate(cohort.negative_nodes)
        if node in eligible_set
    ]
    if not positive_indices:
        raise ValueError(
            f"{cohort.name} has no query edges with {support_level} support edges."
        )

    positive_edges = cohort.positive_edges[positive_indices]
    negative_edges = cohort.negative_edges[negative_indices]
    positive_nodes = [cohort.positive_nodes[index] for index in positive_indices]
    negative_nodes = [cohort.negative_nodes[index] for index in negative_indices]
    selected_support = _choose_cold_support(
        cohort,
        eligible_nodes,
        support_level,
        support_seed,
    )

    known_nodes = list(protocol.known_node_ids)
    inference_nodes = known_nodes + list(eligible_nodes)
    node_to_local = {node: index for index, node in enumerate(inference_nodes)}
    support_local = _remap_cold_edges(selected_support, node_to_local)
    message_edges = protocol.train_edge_index
    if support_local.numel():
        message_edges = torch.cat(
            (message_edges, support_local.t().contiguous()),
            dim=1,
        )
    edge_index = to_undirected(
        message_edges,
        num_nodes=len(inference_nodes),
    ).to(device)
    node_embeddings = model.encoder(
        edge_index,
        features.fingerprints[inference_nodes].to(device),
        features.protein_indices[inference_nodes].to(device),
        features.transporter_indices[inference_nodes].to(device),
    )

    def score_edges(edges: torch.Tensor) -> torch.Tensor:
        scores: list[torch.Tensor] = []
        for start in range(0, edges.size(0), PREDICTION_BATCH_SIZE):
            batch = _remap_cold_edges(
                [
                    (int(source), int(target))
                    for source, target in edges[
                        start : start + PREDICTION_BATCH_SIZE
                    ].tolist()
                ],
                node_to_local,
            ).to(device)
            scores.append(model.score(node_embeddings, batch).cpu())
        return torch.cat(scores)

    positive_scores = score_edges(positive_edges)
    negative_scores = score_edges(negative_edges)
    groups = {
        "overall": eligible_set,
        "unannotated": {
            node
            for node in eligible_set
            if cohort.target_categories[node] == "unannotated"
        },
        "shared_target": {
            node
            for node in eligible_set
            if cohort.target_categories[node] == "shared_target"
        },
        "no_shared_target": {
            node
            for node in eligible_set
            if cohort.target_categories[node] == "no_shared_target"
        },
    }

    rows: list[dict[str, Any]] = []
    for group_name, group_nodes in groups.items():
        positive_group_indices = [
            index for index, node in enumerate(positive_nodes) if node in group_nodes
        ]
        negative_group_indices = [
            index for index, node in enumerate(negative_nodes) if node in group_nodes
        ]
        group_positive_scores = positive_scores[positive_group_indices]
        group_negative_scores = negative_scores[negative_group_indices]
        if not group_positive_scores.numel():
            continue
        per_node_accuracy = []
        for node in sorted(group_nodes):
            node_positive = [
                index
                for index, candidate in enumerate(positive_nodes)
                if candidate == node
            ]
            node_negative = [
                index
                for index, candidate in enumerate(negative_nodes)
                if candidate == node
            ]
            if node_positive and len(node_positive) == len(node_negative):
                per_node_accuracy.append(
                    float(
                        (
                            positive_scores[node_positive]
                            > negative_scores[node_negative]
                        )
                        .float()
                        .mean()
                        .item()
                    )
                )
        rows.append(
            {
                "cohort": cohort.name,
                "support_level": support_level,
                "support_seed": support_seed,
                "target_group": group_name,
                "num_nodes": len(group_nodes),
                "num_positive_edges": int(group_positive_scores.numel()),
                "num_negative_edges": int(group_negative_scores.numel()),
                "hits20": _cold_hits_at_k(
                    group_positive_scores,
                    group_negative_scores,
                    20,
                ),
                "hits50": _cold_hits_at_k(
                    group_positive_scores,
                    group_negative_scores,
                    50,
                ),
                "mean_node_pairwise_accuracy": (
                    fmean(per_node_accuracy) if per_node_accuracy else None
                ),
            }
        )
    return rows, selected_support


def _write_cold_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty cold-start result: {path}.")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summarize_cold_metrics(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    key_fields = ("cohort", "support_level", "target_group")
    for row in rows:
        key = tuple(row[field] for field in key_fields)
        grouped.setdefault(key, []).append(row)

    summaries = []
    for key, group_rows in sorted(grouped.items()):
        summary: dict[str, Any] = dict(zip(key_fields, key))
        for field in ("num_nodes", "num_positive_edges", "num_negative_edges"):
            summary[field] = group_rows[0][field]
        for field in ("hits20", "hits50", "mean_node_pairwise_accuracy"):
            values = [row[field] for row in group_rows if row[field] is not None]
            summary[f"{field}_mean"] = fmean(values) if values else None
            summary[f"{field}_std"] = stdev(values) if len(values) > 1 else 0.0
        summaries.append(summary)
    return summaries


def run_cold_start_experiment(
    split: DDISplit,
    features: NodeFeatures,
    device: torch.device,
) -> None:
    if (
        not COLD_START_SUPPORT_LEVELS
        or COLD_START_SUPPORT_LEVELS[0] != 0
        or tuple(sorted(set(COLD_START_SUPPORT_LEVELS)))
        != COLD_START_SUPPORT_LEVELS
        or any(level < 0 for level in COLD_START_SUPPORT_LEVELS)
    ):
        raise ValueError(
            "COLD_START_SUPPORT_LEVELS must be unique, increasing, nonnegative, "
            "and start with 0."
        )
    if COLD_START_SUPPORT_REPEATS < 1:
        raise ValueError("COLD_START_SUPPORT_REPEATS must be positive.")
    if not 0 <= COLD_START_UNKNOWN_MASK_PROBABILITY <= 1:
        raise ValueError(
            "COLD_START_UNKNOWN_MASK_PROBABILITY must be between 0 and 1."
        )

    protocol = _build_cold_start_protocol(split, features)
    protein_indices, protein_vocab, unknown_protein_index = (
        _training_annotation_inputs(
            features.protein_indices,
            features.protein_vocab,
            set(protocol.known_node_ids),
        )
    )
    transporter_indices, transporter_vocab, unknown_transporter_index = (
        _training_annotation_inputs(
            features.transporter_indices,
            features.transporter_vocab,
            set(protocol.known_node_ids),
        )
    )
    cold_features = NodeFeatures(
        fingerprints=features.fingerprints,
        protein_indices=protein_indices,
        transporter_indices=transporter_indices,
        protein_vocab=protein_vocab,
        transporter_vocab=transporter_vocab,
        stats=features.stats,
    )

    COLD_START_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_cold_csv(
        COLD_START_OUTPUT_DIR / "cohorts.csv",
        [
            {
                "cohort": cohort_name,
                "node_id": node,
                "target_group": protocol.cohorts[cohort_name].target_categories[node],
                "train_support_edges": len(
                    protocol.cohorts[cohort_name].support_candidates[node]
                ),
                "query_positive_edges": sum(
                    query_node == node
                    for query_node in protocol.cohorts[cohort_name].positive_nodes
                ),
            }
            for cohort_name in COHORT_NAMES
            for node in protocol.cohorts[cohort_name].node_ids
        ],
    )
    for cohort_name in COHORT_NAMES:
        counts = Counter(
            protocol.cohorts[cohort_name].target_categories.values()
        )
        print(
            f"Cold-start {cohort_name}: "
            f"{len(protocol.cohorts[cohort_name].node_ids)} held-out nodes, "
            f"target groups={dict(counts)}",
            flush=True,
        )

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    known_node_ids = list(protocol.known_node_ids)
    known_indices = torch.tensor(known_node_ids, dtype=torch.long)
    known_node_to_local = {
        node_id: local_id for local_id, node_id in enumerate(known_node_ids)
    }
    known_positive_edges = _remap_cold_edges(
        _cold_edge_rows(protocol.all_known_positive_edges),
        known_node_to_local,
    )
    negative_exclusion_edge_index = to_undirected(
        known_positive_edges.t().contiguous(),
        num_nodes=len(known_node_ids),
    )
    training_features = NodeFeatures(
        fingerprints=cold_features.fingerprints[known_indices],
        protein_indices=cold_features.protein_indices[known_indices],
        transporter_indices=cold_features.transporter_indices[known_indices],
        protein_vocab=protein_vocab,
        transporter_vocab=transporter_vocab,
        stats=features.stats,
    )
    model = GraphSAGEModel(
        feature_dim=training_features.fingerprints.size(1),
        num_proteins=len(protein_vocab) + 1,
        num_transporters=len(transporter_vocab) + 1,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loader_generator = torch.Generator(device="cpu").manual_seed(SEED)
    best_valid_hits20 = float("-inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_checks = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        started = time.perf_counter()
        loss = train_epoch(
            model,
            protocol.train_edges,
            protocol.train_edge_index,
            training_features,
            optimizer,
            loader_generator,
            device,
            unknown_protein_index=unknown_protein_index,
            unknown_transporter_index=unknown_transporter_index,
            annotation_mask_probability=COLD_START_UNKNOWN_MASK_PROBABILITY,
            negative_exclusion_edge_index=negative_exclusion_edge_index,
        )
        if epoch != 1 and epoch % VALIDATION_INTERVAL != 0:
            print(
                f"Cold-start epoch {epoch:03d}/{MAX_EPOCHS} | "
                f"loss={loss:.4f} | elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
            continue

        validation_rows, _ = evaluate_cold_cohort(
            model,
            protocol,
            protocol.cohorts["valid"],
            cold_features,
            device,
            support_level=0,
            support_seed=SEED,
        )
        overall_validation = next(
            row for row in validation_rows if row["target_group"] == "overall"
        )
        valid_hits20 = overall_validation["hits20"]
        if valid_hits20 is None:
            raise ValueError(
                "Cold-start validation has fewer than 20 negatives; "
                "Hits@20 cannot be calculated."
            )
        print(
            f"Cold-start epoch {epoch:03d}/{MAX_EPOCHS} | loss={loss:.4f} | "
            f"valid cold Hits@20={valid_hits20:.4f} | "
            f"elapsed={time.perf_counter() - started:.1f}s",
            flush=True,
        )
        if valid_hits20 > best_valid_hits20:
            best_valid_hits20 = valid_hits20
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
        raise RuntimeError("Cold-start training ended without a validation model.")
    model.load_state_dict(best_state)

    checkpoint_path = COLD_START_OUTPUT_DIR / COLD_START_CHECKPOINT_NAME
    torch.save(
        {
            "model_state_dict": best_state,
            "model": "sage",
            "input_mode": "features",
            "dropout": DROPOUT,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "seed": SEED,
            "split": protocol.split_name,
            "split_seed": protocol.split_seed,
            "best_epoch": best_epoch,
            "best_valid_cold_hits20": best_valid_hits20,
            "protein_vocab": protein_vocab,
            "transporter_vocab": transporter_vocab,
            "unknown_protein_index": unknown_protein_index,
            "unknown_transporter_index": unknown_transporter_index,
            "known_node_ids": protocol.known_node_ids,
            "cold_start_support_levels": COLD_START_SUPPORT_LEVELS,
            "cold_start_support_repeats": COLD_START_SUPPORT_REPEATS,
        },
        checkpoint_path,
    )

    metric_rows: list[dict[str, Any]] = []
    support_rows: list[dict[str, int | str]] = []
    for cohort_name in COHORT_NAMES:
        cohort = protocol.cohorts[cohort_name]
        for repeat in range(COLD_START_SUPPORT_REPEATS):
            support_seed = SEED + 10_000 * (repeat + 1)
            for support_level in COLD_START_SUPPORT_LEVELS:
                rows, selected_support = evaluate_cold_cohort(
                    model,
                    protocol,
                    cohort,
                    cold_features,
                    device,
                    support_level,
                    support_seed,
                )
                metric_rows.extend(
                    {
                        **row,
                        "split": protocol.split_name,
                        "seed": SEED,
                        "repeat": repeat,
                        "best_epoch": best_epoch,
                    }
                    for row in rows
                )
                support_rows.extend(
                    {
                        "cohort": cohort_name,
                        "support_level": support_level,
                        "support_seed": support_seed,
                        "source_node_id": source,
                        "target_node_id": target,
                    }
                    for source, target in selected_support
                )
    _write_cold_csv(
        COLD_START_OUTPUT_DIR / "metrics_by_support_seed.csv",
        metric_rows,
    )
    _write_cold_csv(
        COLD_START_OUTPUT_DIR / "support_edges.csv",
        support_rows,
    )
    _write_cold_csv(
        COLD_START_OUTPUT_DIR / "metrics_summary.csv",
        _summarize_cold_metrics(metric_rows),
    )
    print(
        f"Cold-start evaluation complete: best epoch={best_epoch}, "
        f"validation Hits@20={best_valid_hits20:.4f}. "
        f"Results saved under {COLD_START_OUTPUT_DIR}; "
        f"checkpoint={checkpoint_path}",
        flush=True,
    )


# ######################################################################################## [markdown]
# ## Train, select, and evaluate the official split model

# ########################################################################################
def select_device() -> torch.device:
    if DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE is set to CUDA, but CUDA is unavailable.")
    return device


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

    device = select_device()
    model = GraphSAGEModel(
        feature_dim=features.fingerprints.size(1),
        num_proteins=len(features.protein_vocab),
        num_transporters=len(features.transporter_vocab),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loader_generator = torch.Generator(device="cpu").manual_seed(SEED)
    evaluator = Evaluator(name=DATASET_NAME)

    best_valid_hits20 = float("-inf")
    best_valid_hits50 = 0.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_checks = 0
    for epoch in range(1, MAX_EPOCHS + 1):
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
            epoch == 1 or epoch % VALIDATION_INTERVAL == 0
        )
        if not should_validate:
            print(
                f"Epoch {epoch:03d}/{MAX_EPOCHS} | loss={loss:.4f} | "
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
            f"Epoch {epoch:03d}/{MAX_EPOCHS} | loss={loss:.4f} | "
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
    checkpoint_path = OUTPUT_DIR / CHECKPOINT_NAME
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

    if RUN_COLD_START:
        cold_split = DDISplit(
            num_nodes=num_nodes,
            train_edges=train_edges,
            train_edge_index=train_edge_index,
            valid_edges=valid_edges,
            valid_negatives=valid_negatives,
            test_edges=test_edges,
            test_negatives=test_negatives,
            split_name="benchmark",
            split_seed=None,
        )
        run_cold_start_experiment(cold_split, features, device)


if __name__ == "__main__":
    run()
