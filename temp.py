"""Standalone, notebook-ordered OGB-DDI model workflow.

Run this file directly. Configure the experiment in the constants below; no
command-line arguments are read. The existing modules remain unchanged.
"""

from __future__ import annotations

# ########################################################### [markdown]
# # OGB-DDI model workflow
#
# ## Run order
# 1. Load and validate the official OGB-DDI graph and its edge splits.
# 2. Turn the enriched node CSV into Morgan fingerprints and target-protein IDs.
# 3. Choose the benchmark split, the seeded random split, or both.
# 4. Define the shared GCN/GraphSAGE layers and link-prediction decoders.
# 5. Build each model from its architecture and node-input mode.
# 6. Train/evaluate using only training edges for message passing and negative
#    sampling. Validation selects checkpoints; test edges are held out.
# 7. Search configurations and evaluate selected models.
# 8. Write run configuration, checkpoints, and CSV results beneath ``Runs/``.
# 9. Optionally score every search checkpoint on test as diagnostics only.
# 10. Optionally train and evaluate held-out cold-node cohorts.
# 11. ``run_all`` runs the enabled phases using constants at the top.

# ###########################################################
# Imports
import builtins  # CHANGED: used to decline OGB's "update the dataset?" prompt in load_dataset
import csv
import json
import math
import random
import re  # CHANGED: needed to split target IDs on spaces as well as "|" (see load_node_features)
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
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import negative_sampling, to_undirected


# ########################################################### [markdown]
# ## Configuration
#
# All execution choices are constants, not parsed command-line options.
# ``enriched_nodes.csv`` must already exist; its chemistry and target columns
# are converted to numeric model inputs in section 2.

# ###########################################################
# CHANGED: the root is now the folder this script lives in (was one level above it), so the script,
# dataset/ and enriched_nodes.csv all sit together. Only Runs/ is its own subfolder.
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
ENRICHED_NODES_CSV = PROJECT_ROOT / "enriched_nodes.csv"
RUNS_ROOT = PROJECT_ROOT / "Runs"


SPLIT_PROTOCOLS: tuple[str, ...] = ("benchmark", "random")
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

# Per architecture/input-mode search ranges. Learning rate is sampled
# logarithmically; dropout is sampled by percentage point; batch size by choice.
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
RUN_COLD_NODE_TESTING = True

COLD_SUPPORT_LEVELS = (0, 1, 2, 5, 10, 20, 50, 100, 200)
COLD_SUPPORT_REPEATS = 3
COLD_TARGET_QUOTAS = {
    "unannotated": 10,
    "shared_target": 5,
    "no_shared_target": 5,
}
COLD_SELECTION_ATTEMPTS = 500
COLD_TARGET_MASK_PROBABILITY = 0.15
COLD_DROPOUT = 0.15
COLD_LEARNING_RATE = 0.0051
COLD_BATCH_SIZE = 65_536


# ########################################################### [markdown]
# ## 1. Load the dataset
#
# OGB supplies official train/validation/test positives and fixed validation
# and test negatives. The returned message-passing graph is reconstructed from
# training positives only, and the loader checks for split overlap/leakage.

# ###########################################################
SplitName = Literal["benchmark", "random"]
InputMode = Literal["embeddings", "features", "both"]
ModelName = Literal["gcn", "sage"]


# Holds the validated graph, its split labels, and the train-only message-passing edges.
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


# Normalizes edge input into a validated two-column tensor for all split routines.
def edge_pairs(value: Any) -> torch.Tensor:
    """Convert edge data to CPU ``[num_edges, 2]`` tensors so split handling uses one consistent shape."""
    # CHANGED: dropped the shape and negative-ID checks (and the unused label argument).
    # OGB's files are fixed and always [num_edges, 2] with valid IDs.
    return torch.as_tensor(value, dtype=torch.long, device="cpu").contiguous()


# Gives undirected edges canonical IDs so reversed endpoint order cannot hide overlap.
def pair_keys(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Encode each undirected pair as one integer so reversed edges compare as the same interaction."""
    lower = torch.minimum(edges[:, 0], edges[:, 1])
    upper = torch.maximum(edges[:, 0], edges[:, 1])
    return lower * num_nodes + upper


# Stops the workflow if positive or negative edge sets cross a split boundary.
def require_disjoint(
    left: torch.Tensor,
    right: torch.Tensor,
    left_name: str,
    right_name: str,
) -> None:
    """Raise when two edge sets overlap; this guards validation and test boundaries against leakage."""
    if torch.isin(left, right).any().item():
        raise ValueError(f"{left_name} and {right_name} overlap.")


# Loads OGB and verifies its graph and labels before training can use them.
def load_dataset(dataset_root: Path = DATASET_ROOT) -> DDIDataset:
    """Load OGB, validate every split and negative set, and return a train-only message-passing graph."""
    # CHANGED: never download or delete an existing dataset. OGB only downloads when neither
    # processed/data_processed nor raw/edge.csv.gz exists, but it also asks "Will you update the
    # dataset now?" whenever its RELEASE_v1.txt marker is missing, and answering "y" deletes the
    # folder and re-downloads. So when the data is already here, that prompt is answered "n".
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

    # Temporarily permits OGB's trusted legacy cache format during dataset loading.
    def load_trusted_ogb_pickle(*args: Any, **kwargs: Any) -> Any:
        """Allow the trusted OGB cache format during this load, then restore PyTorch's original loader."""
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = load_trusted_ogb_pickle
    try:
        dataset = LinkPropPredDataset(name="ogbl-ddi", root=str(dataset_root))
        graph = dataset[0]
        split = dataset.get_edge_split()
    finally:
        torch.load = original_load
        builtins.input = original_input  # CHANGED: restore input()

    num_nodes = int(graph["num_nodes"])
    train = edge_pairs(split["train"]["edge"])
    valid = edge_pairs(split["valid"]["edge"])
    valid_neg = edge_pairs(split["valid"]["edge_neg"])
    test = edge_pairs(split["test"]["edge"])
    test_neg = edge_pairs(split["test"]["edge_neg"])
    # CHANGED: removed the per-split out-of-range / self-pair loop and the duplicate-training-edge check.
    # They only re-verify properties of OGB's fixed files. The leakage checks below are the ones that matter.

    train_keys = pair_keys(train, num_nodes)
    valid_keys = pair_keys(valid, num_nodes)
    test_keys = pair_keys(test, num_nodes)
    valid_neg_keys = pair_keys(valid_neg, num_nodes)
    test_neg_keys = pair_keys(test_neg, num_nodes)
    require_disjoint(train_keys, valid_keys, "train", "validation")
    require_disjoint(train_keys, test_keys, "train", "test")
    require_disjoint(valid_keys, test_keys, "validation", "test")
    all_positive = torch.cat((train_keys, valid_keys, test_keys))
    require_disjoint(valid_neg_keys, all_positive, "validation negatives", "positives")
    require_disjoint(test_neg_keys, all_positive, "test negatives", "positives")

    # CHANGED: dropped the edge_index shape check and the redundant .sort() (torch.unique already returns sorted values).
    graph_edges = torch.as_tensor(graph["edge_index"], dtype=torch.long)
    graph_keys = torch.unique(pair_keys(graph_edges.t().contiguous(), num_nodes))
    if not torch.equal(graph_keys, torch.unique(train_keys)):
        raise ValueError("OGB message-passing graph is not the training split.")

    return DDIDataset(
        num_nodes=num_nodes,
        train_edges=train,
        train_edge_index=to_undirected(
            train.t().contiguous(),
            num_nodes=num_nodes,
        ),
        valid_edges=valid,
        valid_negatives=valid_neg,
        test_edges=test,
        test_negatives=test_neg,
        split_name="benchmark",
        split_seed=None,
    )


# ########################################################### [markdown]
# ## 2. Enrich model inputs from the node CSV
#
# The upstream data-enrichment job writes names, SMILES, and target annotations
# to ``enriched_nodes.csv``. This stage turns SMILES into fixed-width Morgan
# fingerprints and target protein IDs into padded embedding indices. CSV order
# is irrelevant: every row is aligned by its OGB ``node_id``.

# ###########################################################
# Bundles the model-ready chemical and protein features aligned to original node IDs.
@dataclass(frozen=True)
class NodeFeatures:
    fingerprints: torch.Tensor
    target_indices: torch.Tensor
    target_vocab: dict[str, int]
    stats: dict[str, int]


# Converts enriched CSV records into fingerprints and padded target IDs for the models.
def load_node_features(
    csv_path: Path,
    num_nodes: int,
) -> NodeFeatures:
    """Build node-aligned Morgan fingerprints and target-protein indices from the enriched CSV for model input."""
    # CHANGED: removed the is_file() check. open() below already raises FileNotFoundError with the path.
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
        # CHANGED: the CSV's column is always called "target", so it is a required column
        # instead of searching four possible names. The missing-column check stays because
        # a missing column would otherwise silently give every drug zero targets.
        required = {"node_id", "isomeric_smiles", "canonical_smiles", "target"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{csv_path} must contain columns {sorted(required)}.")

        for row in reader:
            node_id = int(row["node_id"])
            # CHANGED: range and duplicate checks merged into one; row numbers dropped.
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

            # CHANGED (bug fix): split on spaces, pipes, commas and semicolons. The sample row
            # "BE0000075 BE0000345" is space-separated, so splitting only on "|" kept the
            # whole string as ONE target ID and drugs only matched if their entire lists were identical.
            targets_by_node[node_id].update(
                value
                for value in re.split(r"[|;,\s]+", row["target"] or "")
                if value and value.casefold() != "missing"
            )

    # CHANGED: shorter missing-row check; removed the np.isfinite check (fingerprints are only 0/1).
    if not seen.all():
        raise ValueError(f"{csv_path} is missing {int((~seen).sum())} node IDs.")

    target_vocab = {
        target: index + 1
        for index, target in enumerate(
            sorted({target for values in targets_by_node for target in values})
        )
    }
    max_targets = max((len(values) for values in targets_by_node), default=0)
    target_indices = torch.zeros(
        (num_nodes, max(1, max_targets)),
        dtype=torch.long,
    )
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


# ########################################################### [markdown]
# ## 3. Split the dataset
#
# ``benchmark`` keeps the official OGB split. ``random`` reproducibly
# repartitions only the official training positives, using the official split
# ratios. Its validation/test negatives are sampled against every official
# positive (train, validation and test) so known interactions are not
# mislabeled as non-edges.
# CHANGED: this used to exclude only the official training edges, which let about 3%
# of the random split's negatives be real interactions from OGB's validation/test positives.

# ###########################################################
# Creates negative training examples without sampling known positive interactions.
def sample_undirected_negatives(
    excluded_edge_index: torch.Tensor,
    num_nodes: int,
    count: int,
) -> torch.Tensor:
    """Sample exactly the requested non-edges while excluding known edges to avoid false negatives."""
    # CHANGED: removed force_undirected=True and the "count + count % 2" workaround.
    # With force_undirected, PyG samples count/2 pairs and returns each one in BOTH
    # orientations, so every negative appeared twice (half as many distinct negatives).
    # The exclusion graph is already symmetric, so plain sampling still avoids both
    # orientations of every known edge. Also dropped the count < 0 check (never happens).
    sampled = negative_sampling(
        edge_index=excluded_edge_index.cpu(),
        num_nodes=num_nodes,
        num_neg_samples=count,
    )
    negatives = sampled.t().contiguous()
    if negatives.size(0) != count:
        raise RuntimeError(f"Requested {count} negatives, sampled {negatives.size(0)}.")
    return negatives


# Builds a reproducible random protocol for comparing results with the official split.
def make_random_split(benchmark: DDIDataset, seed: int) -> DDIDataset:
    """Create a reproducible ratio-matched split from official training positives for a second evaluation protocol."""
    # CHANGED: removed the split_name guard. This is only ever called with the benchmark split.
    positive_edges = torch.unique(
        torch.sort(benchmark.train_edge_index.cpu(), dim=0).values.t(),
        dim=0,
    )
    total_edges = (
        benchmark.train_edges.size(0)
        + benchmark.valid_edges.size(0)
        + benchmark.test_edges.size(0)
    )
    train_count = int(
        benchmark.train_edges.size(0) / total_edges * positive_edges.size(0)
    )
    valid_count = int(
        benchmark.valid_edges.size(0) / total_edges * positive_edges.size(0)
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        permutation = torch.randperm(positive_edges.size(0))
    train = positive_edges[permutation[:train_count]].contiguous()
    valid = positive_edges[
        permutation[train_count : train_count + valid_count]
    ].contiguous()
    test = positive_edges[permutation[train_count + valid_count :]].contiguous()
    # CHANGED (bug fix): exclude ALL official positives (train + validation + test) when sampling
    # the random split's evaluation negatives, not just the official training graph.
    all_known = torch.cat(
        (benchmark.train_edges, benchmark.valid_edges, benchmark.test_edges)
    )
    known_edge_index = to_undirected(
        all_known.t().contiguous(),
        num_nodes=benchmark.num_nodes,
    )
    valid_neg = sample_undirected_negatives(
        known_edge_index,
        benchmark.num_nodes,
        valid.size(0),
    )
    test_neg = sample_undirected_negatives(
        known_edge_index,
        benchmark.num_nodes,
        test.size(0),
    )

    # CHANGED: removed the train/valid/test disjointness checks. The three sets are slices of one
    # permutation of unique edges, so they cannot overlap. Kept one check on the negatives
    # because it directly verifies the fix above.
    known_keys = pair_keys(all_known, benchmark.num_nodes)
    require_disjoint(
        pair_keys(valid_neg, benchmark.num_nodes),
        known_keys,
        "random validation negatives",
        "official positives",
    )
    require_disjoint(
        pair_keys(test_neg, benchmark.num_nodes),
        known_keys,
        "random test negatives",
        "official positives",
    )

    return DDIDataset(
        num_nodes=benchmark.num_nodes,
        train_edges=train,
        train_edge_index=to_undirected(
            train.t().contiguous(),
            num_nodes=benchmark.num_nodes,
        ),
        valid_edges=valid,
        valid_negatives=valid_neg,
        test_edges=test,
        test_negatives=test_neg,
        split_name="random",
        split_seed=seed,
    )


# Prepares sparse train-edge adjacency for repeated GNN message passing.
def make_sparse_adjacency(
    edge_index: torch.Tensor,
    num_nodes: int,
    device: torch.device,
) -> torch.Tensor:
    """Convert train-only edges into device-resident sparse adjacency for efficient GNN message passing."""
    edge_index = edge_index.cpu()
    values = torch.ones(edge_index.size(1), dtype=torch.float32)
    return torch.sparse_coo_tensor(
        edge_index,
        values,
        size=(num_nodes, num_nodes),
    ).coalesce().to_sparse_csr().to(device)


# ########################################################### [markdown]
# ## 4. Define the models
#
# A node input may be learned embeddings, chemistry/protein features, or both.
# The two-layer encoder applies either GCN or GraphSAGE convolutions. GCN uses a
# dot-product decoder; GraphSAGE uses an MLP over element-wise pair features.

# ###########################################################
# Adapts learned embeddings, chemistry, and target annotations into node vectors for the graph encoder.
class NodeInput(nn.Module):
    # Initializes the learned embedding and feature-projection paths selected by the input mode.
    def __init__(
        self,
        num_nodes: int,
        feature_dim: int,
        input_mode: InputMode,
        latent_dim: int = LATENT_DIM,
        num_target_proteins: int = 0,
        target_embedding_dim: int = TARGET_PROTEIN_EMBEDDING_DIM,
        xavier_init: bool = False,
    ) -> None:
        """Create embeddings and/or feature projections for the selected input mode so all models receive latent-sized nodes."""
        super().__init__()
        self.input_mode = input_mode
        if input_mode in ("embeddings", "both"):
            self.embedding = nn.Embedding(num_nodes, latent_dim)
            if xavier_init:
                nn.init.xavier_uniform_(self.embedding.weight)
        if input_mode in ("features", "both"):
            # CHANGED: removed the feature_dim < 1 check. The fingerprint matrix always has 2049 columns.
            extra_dim = 0
            if num_target_proteins > 0:
                self.target_embedding = nn.Embedding(
                    num_target_proteins + 1,
                    target_embedding_dim,
                    padding_idx=0,
                )
                extra_dim = target_embedding_dim + 1
            input_dim = feature_dim + extra_dim
            if input_mode == "both":
                input_dim += latent_dim
            self.projection = nn.Linear(input_dim, latent_dim)

    # Converts raw chemistry and optional target IDs into the initial node vectors.
    def forward(
        self,
        node_features: torch.Tensor | None,
        target_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        """Combine chemistry and pooled target-protein embeddings as configured, forming the encoder's initial node vectors."""
        if self.input_mode == "embeddings":
            return self.embedding.weight

        # CHANGED: removed four internal-misuse checks here (features missing, target tensor not 2D,
        # row count mismatch, target IDs passed to a model without target embeddings). fit_trial,
        # run_final_tests and the cold-node code always pass consistent tensors.
        features = node_features
        if hasattr(self, "target_embedding"):
            mask = target_indices.ne(0)
            target_vectors = self.target_embedding(target_indices)
            float_mask = mask.unsqueeze(-1).to(target_vectors.dtype)
            pooled = (target_vectors * float_mask).sum(dim=1)
            pooled = pooled / float_mask.sum(dim=1).clamp_min(1.0)
            present = mask.any(dim=1, keepdim=True).to(target_vectors.dtype)
            features = torch.cat((features, pooled, present), dim=-1)
        if self.input_mode == "both":
            features = torch.cat((self.embedding.weight, features), dim=-1)
        return self.projection(features)


# Applies two GNN message-passing layers and architecture-specific normalization to node vectors.
class TwoLayerEncoder(nn.Module):
    # Selects the GCN or GraphSAGE layers and their normalization behavior.
    def __init__(
        self,
        architecture: ModelName,
        node_input: NodeInput,
        dropout: float,
    ) -> None:
        """Build two architecture-specific graph-convolution layers and normalization so GCN and GraphSAGE share one interface."""
        super().__init__()
        self.node_input = node_input
        self.dropout = dropout
        if architecture == "sage":
            self.conv1 = SAGEConv(LATENT_DIM, LATENT_DIM)
            self.conv2 = SAGEConv(LATENT_DIM, LATENT_DIM)
            self.norm1 = nn.BatchNorm1d(LATENT_DIM)
            self.norm2 = nn.BatchNorm1d(LATENT_DIM)
        else:
            self.conv1 = GCNConv(LATENT_DIM, LATENT_DIM, cached=True)
            self.conv2 = GCNConv(LATENT_DIM, LATENT_DIM, cached=True)
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()

    # Runs projected node vectors through two rounds of graph message passing.
    def forward(
        self,
        edge_index: torch.Tensor,
        node_features: torch.Tensor | None,
        target_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        """Project node inputs and propagate them through two graph layers to produce link-scoring embeddings."""
        values = self.node_input(node_features, target_indices)
        values = F.relu(self.norm1(self.conv1(values, edge_index)))
        values = F.dropout(values, p=self.dropout, training=self.training)
        return self.norm2(self.conv2(values, edge_index))


# Provides the dot-product edge scorer used by the GCN model.
class DotProductDecoder(nn.Module):
    # Computes link scores from endpoint embedding similarity.
    def forward(self, embeddings: torch.Tensor, edge_pairs: torch.Tensor) -> torch.Tensor:
        """Score each edge by endpoint similarity; this is the lightweight GCN link decoder."""
        source, target = edge_pairs.unbind(dim=-1)
        return (embeddings[source] * embeddings[target]).sum(dim=-1)


# Provides a trainable multilayer edge scorer used by the GraphSAGE model.
class MLPDecoder(nn.Module):
    # Sets up the trainable edge classifier used with GraphSAGE.
    def __init__(self, dropout: float) -> None:
        """Create a small classifier over paired node embeddings for GraphSAGE link scores."""
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(LATENT_DIM, LATENT_DIM),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(LATENT_DIM, 1),
        )

    # Maps elementwise endpoint products to one prediction logit per edge.
    def forward(self, embeddings: torch.Tensor, edge_pairs: torch.Tensor) -> torch.Tensor:
        """Turn endpoint embedding products into one logit per candidate edge."""
        source, target = edge_pairs.unbind(dim=-1)
        pair_features = embeddings[source] * embeddings[target]
        return self.network(pair_features).squeeze(-1)


# Holds the selected encoder and decoder as one trainable link-prediction model.
class LinkPredictionModel(nn.Module):
    # Combines an encoder and decoder under the common API used by training and evaluation.
    def __init__(self, encoder: nn.Module, decoder: nn.Module) -> None:
        """Bundle a graph encoder and edge decoder so training and evaluation call either architecture uniformly."""
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder


# ########################################################### [markdown]
# ## 5. Build models
#
# ``build_model`` is the single construction point used by search, final
# retraining, and checkpoint diagnostics. This keeps checkpoint architecture
# consistent with the metadata stored beside each state dictionary.

# ###########################################################
# Centralizes architecture and input-mode construction so every phase restores the same model shape.
def build_model(
    model_name: ModelName,
    num_nodes: int,
    feature_dim: int,
    input_mode: InputMode,
    dropout: float,
    num_target_proteins: int,
) -> LinkPredictionModel:
    """Construct the requested architecture/input combination for search, final retraining, or checkpoint restoration."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name}.")
    if input_mode not in INPUT_MODES:
        raise ValueError(f"Unknown input mode: {input_mode}.")
    node_input = NodeInput(
        num_nodes=num_nodes,
        feature_dim=feature_dim,
        input_mode=input_mode,
        num_target_proteins=(
            num_target_proteins if input_mode != "embeddings" else 0
        ),
        xavier_init=model_name == "sage",
    )
    return LinkPredictionModel(
        encoder=TwoLayerEncoder(model_name, node_input, dropout),
        decoder=MLPDecoder(dropout) if model_name == "sage" else DotProductDecoder(),
    )


# ########################################################### [markdown]
# ## 6. Evaluation helpers and leakage boundaries
#
# The encoder always receives the adjacency built from training positives only.
# Training negatives exclude training edges; official validation/test negatives
# are separately validated against all known positives. Validation scores may
# select epochs/configurations. Test scores are never used for selection.

# ###########################################################
# Stores the three tunable values sampled for one search trial.
@dataclass(frozen=True)
class TrialConfig:
    dropout: float
    learning_rate: float
    batch_size: int


# Records validation-selected training results and the checkpoint path for a trial.
@dataclass(frozen=True)
class FitResult:
    best_epoch: int
    best_valid_hits20: float
    best_valid_hits50: float
    checkpoint: Path


# Resets all relevant random generators so experiments can be reproduced.
def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch so trials and split sampling can be reproduced."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Chooses whether the selected input mode receives chemical feature tensors.
def model_features(
    input_mode: InputMode,
    features: torch.Tensor,
) -> torch.Tensor | None:
    """Pass chemistry only to feature-based modes, keeping the embeddings-only baseline independent of node features."""
    return None if input_mode == "embeddings" else features


# Computes ranking accuracy against the top-k negative candidates.
def score_hits_at_k(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    k: int,
) -> float:
    """Compute global Hits@k by comparing positives with the kth-highest negative score."""
    if negative_scores.numel() < k:
        raise ValueError(f"Hits@{k} requires at least {k} negatives.")
    threshold = torch.topk(negative_scores, k).values[-1]
    return float((positive_scores > threshold).float().mean().item())


# Scores held-out edges using embeddings generated only from the training adjacency.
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
    """Score held-out positives and negatives using the train-only graph, returning Hits@20 and Hits@50."""
    model.eval()
    embeddings = model.encoder(train_adjacency, features, target_indices)

    # Chunks candidates to keep prediction memory bounded for large evaluation sets.
    def predict(edges: torch.Tensor) -> torch.Tensor:
        """Score edge candidates in bounded batches to control evaluation memory use."""
        scores = []
        for start in range(0, edges.size(0), PREDICTION_BATCH_SIZE):
            batch = edges[start : start + PREDICTION_BATCH_SIZE].to(device)
            scores.append(model.decoder(embeddings, batch).cpu())
        # CHANGED: removed the empty-edge-set check. torch.cat([]) already raises on an empty list.
        return torch.cat(scores)

    positive_scores = predict(positive_edges)
    negative_scores = predict(negative_edges)
    hits20 = float(
        evaluator.eval(
            {"y_pred_pos": positive_scores, "y_pred_neg": negative_scores}
        )["hits@20"]
    )
    hits50 = score_hits_at_k(positive_scores, negative_scores, 50)
    return hits20, hits50


# Fits one pass over training positives and sampled negatives using train-only graph context.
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
    """Train one pass over training positives with sampled negatives, optionally masking target IDs for cold-start robustness."""
    model.train()
    loader = DataLoader(
        split.train_edges,
        batch_size=config.batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    # CHANGED: removed the negative_exclusion_edges option. Training negatives now always exclude
    # only the training edges. The cold-node run used to pass in ALL known positives (including
    # validation/test ones), which contradicts the project plan's "training positives only" rule.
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
            replace = (
                torch.rand(target_indices.shape, device=target_indices.device)
                < target_mask_probability
            )
            current_targets[known & replace] = unknown_target_index

        optimizer.zero_grad()
        embeddings = model.encoder(train_adjacency, features, current_targets)
        positive_logits = model.decoder(embeddings, positive_batch)
        negative_logits = model.decoder(embeddings, negative_batch)
        loss = F.binary_cross_entropy_with_logits(
            positive_logits,
            torch.ones_like(positive_logits),
        ) + F.binary_cross_entropy_with_logits(
            negative_logits,
            torch.zeros_like(negative_logits),
        )
        if not torch.isfinite(loss).item():
            raise RuntimeError("Training produced a non-finite loss.")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    # CHANGED: removed the "no batches" check. fmean([]) already raises on an empty list.
    return fmean(losses)


# ########################################################### [markdown]
# ## 7. Search and evaluate models
#
# Every trial is trained on one split/model/input combination. The checkpoint
# with the best validation Hits@20 is restored before final test evaluation.

# ###########################################################
# Draws one legal hyperparameter combination from the search space for a given setting.
def sample_trial_config(
    rng: random.Random,
    model_name: ModelName,
    input_mode: InputMode,
) -> TrialConfig:
    """Draw dropout, learning rate, and batch size from the configured search range for one model/input setting."""
    dropout_min, dropout_max, lr_min, lr_max, batch_sizes = SEARCH_SPACES[
        (model_name, input_mode)
    ]
    log_lr = rng.uniform(math.log(lr_min), math.log(lr_max))
    learning_rate = math.trunc(math.exp(log_lr) * 100_000) / 100_000
    dropout = rng.randint(round(dropout_min * 100), round(dropout_max * 100)) / 100
    return TrialConfig(dropout, learning_rate, rng.choice(batch_sizes))


# Trains a setting, monitors validation metrics, and saves the best checkpoint without consulting test data.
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
    """Train one trial, use validation Hits@20 for early stopping/checkpoint choice, and save its best state for later phases."""
    set_seed(seed)
    input_features = model_features(input_mode, features.to(device))
    has_target_features = input_mode != "embeddings" and bool(target_vocab)
    input_targets = target_indices.to(device) if has_target_features else None
    model = build_model(
        model_name,
        split.num_nodes,
        features.size(1),
        input_mode,
        config.dropout,
        len(target_vocab),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loader_generator = torch.Generator(device="cpu").manual_seed(seed)
    # CHANGED: removed the best_state in-memory copy. It was only used for a None check at the end,
    # and torch.save writes the weights immediately, so the copy was never read back.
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
                    "model_state_dict": model.state_dict(),  # CHANGED: was best_state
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
                    "target_protein_vocab": target_vocab,
                    "target_embedding_dim": (
                        TARGET_PROTEIN_EMBEDDING_DIM
                        if has_target_features
                        else 0
                    ),
                },
                checkpoint,
            )
            stale_checks = 0
        else:
            stale_checks += 1
            if stale_checks >= EARLY_STOPPING_CHECKS:
                break

    if best_epoch == 0:  # CHANGED: was "best_state is None"
        raise RuntimeError("Training ended without a validation-selected checkpoint.")
    return FitResult(best_epoch, best_hits20, best_hits50, checkpoint)


TRIAL_CSV_FIELDS = (
    "split", "split_seed", "model", "input_mode", "trial", "seed", "dropout",
    "learning_rate", "batch_size", "best_epoch", "best_valid_hits20",
    "best_valid_hits50", "checkpoint",
)


# Runs the configured split/model/input/trial combinations and records them for later comparison.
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
    """Run every configured split/model/input/trial combination and record validation-selected checkpoints in ``trials.csv``."""
    trial_csv = run_dir / "trials.csv"
    trial_csv.parent.mkdir(parents=True, exist_ok=True)
    with trial_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_CSV_FIELDS)
        writer.writeheader()
        for split in splits:
            rng = random.Random(
                SEARCH_SEED + (split.split_name == "random")
            )
            for model_name in MODEL_NAMES:
                for input_mode in INPUT_MODES:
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


# ########################################################### [markdown]
# ## 8. Save run outputs under Runs/
#
# Each run gets a timestamped directory. Trial checkpoints, logs, validation
# rows, final test rows, and summaries are grouped beneath it.

# ###########################################################
# Creates a unique location under Runs/ so outputs from different executions do not collide.
def new_run_directory() -> Path:
    """Create a unique timestamped run folder so checkpoints and result tables stay together."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_ROOT / f"workflow_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


# Persists result dictionaries as a CSV that can be inspected or reused by later phases.
def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write structured results to CSV with columns inferred from the rows for consistent downstream analysis."""
    if not rows:
        raise ValueError(f"Refusing to write an empty results file: {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# ########################################################### [markdown]
# ## 9. Test selected models
#
# This phase selects one configuration per split/architecture/input mode using
# validation Hits@20 only. It then retrains with ``FINAL_SEEDS`` and tests each
# restored validation-best checkpoint once. The test score does not alter the
# selected configuration.

# ###########################################################
# Selects each configuration by validation Hits@20 and rejects incomplete search tables.
def select_best_trials(
    trial_csv: Path,
    split_names: set[str],
) -> dict[tuple[str, str, str], dict[str, str]]:
    """Choose one validation-best trial per split/model/input setting, requiring complete search results before final testing."""
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    with trial_csv.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["split"] in split_names:
                key = (row["split"], row["model"], row["input_mode"])
                grouped.setdefault(key, []).append(row)
    # CHANGED: removed the "all settings present" and "all trials present" checks. trials.csv is
    # written by run_search in this same process, and final testing only runs right after it
    # finishes, so the table is always complete.
    return {
        key: max(rows, key=lambda row: float(row["best_valid_hits20"]))
        for key, rows in grouped.items()
    }


# Retrains selected settings on final seeds and evaluates the test set only after validation selection.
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
) -> tuple[Path, Path]:
    """Retrain validation-selected configurations with final seeds, test each restored best checkpoint, and save results/summaries."""
    selected = select_best_trials(trial_csv, {split.split_name for split in splits})
    results: list[dict[str, Any]] = []
    for split in splits:
        for model_name in MODEL_NAMES:
            for input_mode in INPUT_MODES:
                chosen = selected[(split.split_name, model_name, input_mode)]
                config = TrialConfig(
                    dropout=float(chosen["dropout"]),
                    learning_rate=float(chosen["learning_rate"]),
                    batch_size=int(chosen["batch_size"]),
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
                        len(target_vocab),
                    ).to(device)
                    model.load_state_dict(state["model_state_dict"])
                    input_features = model_features(input_mode, features.to(device))
                    input_targets = (
                        target_indices.to(device)
                        if input_mode != "embeddings" and target_vocab
                        else None
                    )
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
                            "checkpoint": checkpoint.resolve(),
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
            row for row in results
            if (row["split"], row["model"], row["input_mode"]) == key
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
    return final_csv, summary_csv


# ########################################################### [markdown]
# ## Diagnostic scoring of every search checkpoint
#
# This intentionally scores all trial checkpoints on test. Treat these numbers
# as diagnostics only: never use them to choose models or tune hyperparameters.

# ###########################################################
# Adds diagnostic test metrics to every search checkpoint; these results must not guide selection.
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
    """Add test metrics to every search checkpoint for diagnostics only; these scores must not be used for model selection."""
    split_by_name = {split.split_name: split for split in splits}
    rows = []
    with trial_csv.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            split = split_by_name[row["split"]]
            state = torch.load(row["checkpoint"], map_location=device, weights_only=True)
            model_name: ModelName = row["model"]  # validated by build_model
            input_mode: InputMode = row["input_mode"]
            # CHANGED: removed the stored-vocabulary comparison and the target_embedding_dim lookup.
            # The checkpoints were just written by this same run, so the vocabulary cannot differ.
            # Now uses the same target rule as fit_trial and run_final_tests.
            has_target_features = input_mode != "embeddings" and bool(target_vocab)
            model = build_model(
                model_name,
                split.num_nodes,
                features.size(1),
                input_mode,
                float(row["dropout"]),
                len(target_vocab),
            ).to(device)
            model.load_state_dict(state["model_state_dict"])
            input_features = model_features(input_mode, features.to(device))
            input_targets = (
                target_indices.to(device) if has_target_features else None
            )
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
                    "valid_test_gap_hits20": (
                        float(row["best_valid_hits20"]) - test20
                    ),
                }
            )
    output = run_dir / "checkpoint_test_diagnostics.csv"
    write_rows(output, rows)
    return output


# ########################################################### [markdown]
# ## 10. Test cold nodes
#
# Cold cohorts are removed from fitting and the base message-passing graph.
# At inference, each held-out drug is appended using only a configured number
# of training interaction edges as support; its held-out query positives and
# fixed sampled non-edges remain evaluation labels, not message-passing edges.

# ###########################################################
ColdCategory = Literal["unannotated", "shared_target", "no_shared_target"]
COLD_COHORT_NAMES = ("train", "valid", "test")


# Describes one held-out node cohort, its query labels, and its available training-edge supports.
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


# Collects the cold-start fitting graph and all independent evaluation cohorts.
@dataclass(frozen=True)
class ColdProtocol:
    split: DDIDataset
    known_node_ids: tuple[int, ...]
    train_edges: torch.Tensor
    train_edge_index: torch.Tensor
    # CHANGED: removed all_known_positive_edges. It only existed to build the negative-sampling
    # exclusion set, and cold training negatives now exclude training edges only.
    cohorts: dict[str, ColdCohort]


# Converts edge tensors to Python pairs for node selection and cohort bookkeeping.
def edge_rows(edges: torch.Tensor) -> list[tuple[int, int]]:
    """Convert a tensor of node pairs into Python integer tuples for cold-cohort bookkeeping."""
    return [(int(u), int(v)) for u, v in edges.detach().cpu().tolist()]


# Canonicalizes a cold-start edge so support, positive, and negative edges can be compared.
def cold_pair_key(edge: tuple[int, int], num_nodes: int) -> int:
    """Canonicalize an undirected pair into a stable integer key for leakage and duplicate checks."""
    low, high = sorted(edge)
    return low * num_nodes + high


# Converts original graph node IDs into local IDs after held-out nodes are removed.
def remap_edges(
    edges: list[tuple[int, int]],
    node_to_local: dict[int, int],
) -> torch.Tensor:
    """Translate original node IDs to the compact local IDs used by the cold-start subgraph."""
    if not edges:
        return torch.empty((0, 2), dtype=torch.long)
    return torch.tensor(
        [(node_to_local[u], node_to_local[v]) for u, v in edges],
        dtype=torch.long,
    )


# Builds protein embeddings from fitting nodes and maps unseen proteins to an unknown token.
def remap_annotation_indices(
    indices: torch.Tensor,
    vocabulary: dict[str, int],
    fitting_nodes: set[int],
) -> tuple[torch.Tensor, dict[str, int], int]:
    """Build the protein vocabulary from fitting nodes and map unseen cold-node proteins to a trainable unknown ID."""
    names_by_index = {index: name for name, index in vocabulary.items()}
    fitting_names = sorted(
        {
            names_by_index[int(index)]
            for node in fitting_nodes
            for index in indices[node].tolist()
            if int(index) != 0
        }
    )
    fitting_vocab = {name: index + 1 for index, name in enumerate(fitting_names)}
    unknown_index = len(fitting_vocab) + 1
    mapping = torch.zeros(len(vocabulary) + 1, dtype=torch.long)
    for original_index, name in names_by_index.items():
        mapping[original_index] = fitting_vocab.get(name, unknown_index)
    return mapping[indices], fitting_vocab, unknown_index


# Keeps only edges between held-out nodes and known nodes, orienting them from the held-out endpoint.
def eligible_cold_edges(
    edges: torch.Tensor,
    cold_nodes: set[int],
    known_nodes: set[int],
) -> list[tuple[int, int]]:
    """Keep only cold-to-known interactions and orient each pair from its cold node for support/query evaluation."""
    result = []
    for source, target in edge_rows(edges):
        if source in cold_nodes and target in known_nodes:
            result.append((source, target))
        elif target in cold_nodes and source in known_nodes:
            result.append((target, source))
    return result


# Selects stratified cold cohorts and separates fitting edges, support edges, and held-out queries.
def build_cold_protocol(
    split: DDIDataset,
    target_indices: torch.Tensor,
    target_vocab: dict[str, int],
    seed: int,
) -> ColdProtocol:
    """Select disjoint stratified cold cohorts, remove their nodes from fitting, and prepare isolated support/query edges."""
    names_by_index = {index: name for name, index in target_vocab.items()}
    target_sets = [
        {
            names_by_index[int(value)]
            for value in row.tolist()
            if int(value) != 0
        }
        for row in target_indices
    ]
    global_counts = Counter(
        target for node_targets in target_sets for target in node_targets
    )
    categories = {}
    for node, targets in enumerate(target_sets):
        categories[node] = (
            "unannotated"
            if not targets
            else (
                "shared_target"
                if any(global_counts[target] > 1 for target in targets)
                else "no_shared_target"
            )
        )

    # CHANGED: one helper for the category rule that was written out twice below
    # (once when checking quotas, once when labeling the final cohorts).
    def target_category(node: int, fitting_targets: set[str]) -> ColdCategory:
        if not target_sets[node]:
            return "unannotated"
        return (
            "shared_target"
            if target_sets[node] & fitting_targets
            else "no_shared_target"
        )

    split_edges = {
        "train": split.train_edges,
        "valid": split.valid_edges,
        "test": split.test_edges,
    }
    candidate_nodes = {
        cohort: {node for edge in edge_rows(edges) for node in edge}
        for cohort, edges in split_edges.items()
    }
    train_degree = Counter(node for edge in edge_rows(split.train_edges) for node in edge)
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
                    if categories[node] == category
                    and train_degree[node] > max(COLD_SUPPORT_LEVELS)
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
        known = set(range(split.num_nodes)) - used
        fitting_targets = set().union(*(target_sets[node] for node in known))
        for cohort, nodes in attempt_selected.items():
            actual = Counter(target_category(node, fitting_targets) for node in nodes)
            if actual != Counter(COLD_TARGET_QUOTAS):
                failed = True
                break
            support_counts = Counter(
                cold
                for cold, _ in eligible_cold_edges(split.train_edges, set(nodes), known)
            )
            if any(
                support_counts[node] < max(COLD_SUPPORT_LEVELS) + int(cohort == "train")
                for node in nodes
            ):
                failed = True
                break
            query_counts = Counter(
                node
                for node, _ in eligible_cold_edges(
                    split_edges[cohort], set(nodes), known
                )
            )
            if any(query_counts[node] == 0 for node in nodes):
                failed = True
                break
        if not failed:
            selected = attempt_selected
            cold_nodes = used
            break
    if selected is None:
        raise ValueError(
            "Could not select cold cohorts matching target quotas and support/query "
            "requirements; reduce COLD_TARGET_QUOTAS or COLD_SUPPORT_LEVELS."
        )

    known_ids = tuple(sorted(set(range(split.num_nodes)) - cold_nodes))
    known_set = set(known_ids)
    local_ids = {node: index for index, node in enumerate(known_ids)}
    known_train_edges = [
        (u, v)
        for u, v in edge_rows(split.train_edges)
        if u in known_set and v in known_set
    ]
    local_train_edges = remap_edges(known_train_edges, local_ids)
    train_edge_index = to_undirected(
        local_train_edges.t().contiguous(),
        num_nodes=len(known_ids),
    )
    all_positive = (
        edge_rows(split.train_edges)
        + edge_rows(split.valid_edges)
        + edge_rows(split.test_edges)
    )
    positive_keys = {
        cold_pair_key(edge, split.num_nodes) for edge in all_positive
    }
    # CHANGED: removed the all_known_positive list (see ColdProtocol).
    fitting_targets = set().union(*(target_sets[node] for node in known_ids))
    cohorts: dict[str, ColdCohort] = {}

    for cohort_name in COLD_COHORT_NAMES:
        node_ids = selected[cohort_name]
        support_candidates: dict[int, tuple[tuple[int, int], ...]] = {}
        train_rng = random.Random(seed + 11)
        for node in node_ids:
            support = eligible_cold_edges(split.train_edges, {node}, known_set)
            if cohort_name == "train":
                train_rng.shuffle(support)
                support = support[: min(len(support) - 1, 2 * max(COLD_SUPPORT_LEVELS))]
            support_candidates[node] = tuple(support)

        queries = eligible_cold_edges(
            split_edges[cohort_name],
            set(node_ids),
            known_set,
        )
        if cohort_name == "train":
            reserved = {
                cold_pair_key(edge, split.num_nodes)
                for candidates in support_candidates.values()
                for edge in candidates
            }
            queries = [
                edge for edge in queries
                if cold_pair_key(edge, split.num_nodes) not in reserved
            ]
        queries.sort()
        # CHANGED: removed the "no query positives" check. Node selection above already requires every
        # cohort node to keep at least one query edge (the train cohort keeps one unreserved edge too).
        query_count = Counter(node for node, _ in queries)
        negatives = []
        negative_rng = random.Random(seed + 101 + COLD_COHORT_NAMES.index(cohort_name))
        for cold_node, count in sorted(query_count.items()):
            candidates = [
                partner
                for partner in known_ids
                if partner != cold_node
                and cold_pair_key((cold_node, partner), split.num_nodes)
                not in positive_keys
            ]
            if len(candidates) < count:
                raise ValueError(f"Not enough known non-edges for cold node {cold_node}.")
            negatives.extend(
                (cold_node, partner)
                for partner in negative_rng.sample(candidates, count)
            )
        node_categories = {
            node: target_category(node, fitting_targets) for node in node_ids
        }
        cohorts[cohort_name] = ColdCohort(
            name=cohort_name,
            node_ids=node_ids,
            target_categories=node_categories,
            support_candidates=support_candidates,
            positive_edges=torch.tensor(queries, dtype=torch.long).reshape(-1, 2),
            positive_nodes=tuple(node for node, _ in queries),
            negative_edges=torch.tensor(negatives, dtype=torch.long).reshape(-1, 2),
            negative_nodes=tuple(node for node, _ in negatives),
        )

    return ColdProtocol(
        split=split,
        known_node_ids=known_ids,
        train_edges=local_train_edges,
        train_edge_index=train_edge_index,
        cohorts=cohorts,
    )


# Samples a reproducible number of support interactions per cold node for a specific repeat.
def choose_cold_support(
    cohort: ColdCohort,
    nodes: tuple[int, ...],
    support_level: int,
    seed: int,
) -> list[tuple[int, int]]:
    """Sample a fixed number of known training interactions per eligible cold node for a repeatable support-level comparison."""
    rng = random.Random(seed)
    chosen = []
    for node in nodes:
        candidates = list(cohort.support_candidates[node])
        rng.shuffle(candidates)
        chosen.extend(candidates[:support_level])
    return chosen


# Scores held-out cold-node queries after adding support edges, never adding query edges to message passing.
@torch.no_grad()
def evaluate_cold_cohort(
    model: LinkPredictionModel,
    protocol: ColdProtocol,
    cohort: ColdCohort,
    features: torch.Tensor,
    target_indices: torch.Tensor,
    device: torch.device,
    support_level: int,
    support_seed: int,
) -> list[dict[str, Any]]:
    """Evaluate cold-node queries after adding only sampled support edges to inference; held-out query edges never enter message passing."""
    model.eval()
    eligible = tuple(
        node for node in cohort.node_ids
        if len(cohort.support_candidates[node]) >= support_level
    )
    eligible_set = set(eligible)
    pos_indices = [
        i for i, node in enumerate(cohort.positive_nodes) if node in eligible_set
    ]
    neg_indices = [
        i for i, node in enumerate(cohort.negative_nodes) if node in eligible_set
    ]
    # CHANGED: removed the "no queries at this support level" check. Cohort nodes are selected to have
    # at least max(COLD_SUPPORT_LEVELS) support edges, so every node stays eligible at every level.
    positive_edges = cohort.positive_edges[pos_indices]
    negative_edges = cohort.negative_edges[neg_indices]
    positive_nodes = [cohort.positive_nodes[i] for i in pos_indices]
    negative_nodes = [cohort.negative_nodes[i] for i in neg_indices]
    support_edges = choose_cold_support(cohort, eligible, support_level, support_seed)

    known_nodes = list(protocol.known_node_ids)
    inference_nodes = known_nodes + list(eligible)
    node_to_local = {node: index for index, node in enumerate(inference_nodes)}
    support_local = remap_edges(support_edges, node_to_local)
    combined_edge_index = protocol.train_edge_index
    if support_local.numel():
        combined_edge_index = torch.cat(
            (combined_edge_index, support_local.t().contiguous()),
            dim=1,
        )
    inference_edge_index = to_undirected(
        combined_edge_index,
        num_nodes=len(inference_nodes),
    ).to(device)
    node_embeddings = model.encoder(
        inference_edge_index,
        features[inference_nodes].to(device),
        target_indices[inference_nodes].to(device),
    )

    # Remaps original node IDs and scores each candidate against the cold inference embeddings.
    def predict(edges: torch.Tensor) -> torch.Tensor:
        """Remap and score cold-node candidate pairs against the inference embeddings."""
        local_edges = remap_edges(edge_rows(edges), node_to_local).to(device)
        return model.decoder(node_embeddings, local_edges).cpu()

    positive_scores = predict(positive_edges)
    negative_scores = predict(negative_edges)
    groups = {
        "overall": eligible_set,
        **{
            category: {
                node for node in eligible_set
                if cohort.target_categories[node] == category
            }
            for category in COLD_TARGET_QUOTAS
        },
    }
    results = []
    for group_name, group_nodes in groups.items():
        pos = [i for i, node in enumerate(positive_nodes) if node in group_nodes]
        neg = [i for i, node in enumerate(negative_nodes) if node in group_nodes]
        if not pos:
            continue
        node_accuracy = []
        for node in group_nodes:
            node_pos = [i for i, value in enumerate(positive_nodes) if value == node]
            node_neg = [i for i, value in enumerate(negative_nodes) if value == node]
            if node_pos and len(node_pos) == len(node_neg):
                node_accuracy.append(
                    float(
                        (positive_scores[node_pos] > negative_scores[node_neg])
                        .float().mean().item()
                    )
                )
        results.append(
            {
                "cohort": cohort.name,
                "support_level": support_level,
                "support_seed": support_seed,
                "target_group": group_name,
                "num_nodes": len(group_nodes),
                "num_positive_edges": len(pos),
                "num_negative_edges": len(neg),
                "hits20": (
                    score_hits_at_k(positive_scores[pos], negative_scores[neg], 20)
                    if len(neg) >= 20
                    else None
                ),
                "hits50": (
                    score_hits_at_k(positive_scores[pos], negative_scores[neg], 50)
                    if len(neg) >= 50
                    else None
                ),
                "mean_node_pairwise_accuracy": (
                    fmean(node_accuracy) if node_accuracy else None
                ),
            }
        )
    return results


# Trains a model without the selected nodes, selects it on cold validation, and saves support-level metrics.
def run_cold_node_tests(
    split: DDIDataset,
    all_features: torch.Tensor,
    all_targets: torch.Tensor,
    target_vocab: dict[str, int],
    device: torch.device,
    run_dir: Path,
) -> None:
    """Train GraphSAGE with stratified nodes excluded, select by cold validation, and report cohort metrics across support levels."""
    protocol = build_cold_protocol(
        split,
        all_targets,
        target_vocab,
        RANDOM_SPLIT_SEED if split.split_seed is None else split.split_seed,
    )
    mapped_targets, fitting_vocab, unknown_index = remap_annotation_indices(
        all_targets,
        target_vocab,
        set(protocol.known_node_ids),
    )
    known_ids = list(protocol.known_node_ids)
    # CHANGED: removed known_to_local / all_known_pairs / negative_exclusion. Cold training negatives now
    # exclude only the training edges, the same rule as the main experiments (train_epoch default).
    train_adjacency = make_sparse_adjacency(
        protocol.train_edge_index,
        len(known_ids),
        device,
    )
    train_features = all_features[known_ids].to(device)
    train_targets = mapped_targets[known_ids].to(device)
    cold_train_split = DDIDataset(
        num_nodes=len(known_ids),
        train_edges=protocol.train_edges,
        train_edge_index=protocol.train_edge_index,
        valid_edges=protocol.cohorts["valid"].positive_edges,
        valid_negatives=protocol.cohorts["valid"].negative_edges,
        test_edges=protocol.cohorts["test"].positive_edges,
        test_negatives=protocol.cohorts["test"].negative_edges,
        split_name=split.split_name,
        split_seed=split.split_seed,
    )

    set_seed(SEARCH_SEED)
    config = TrialConfig(
        dropout=COLD_DROPOUT,
        learning_rate=COLD_LEARNING_RATE,
        batch_size=COLD_BATCH_SIZE,
    )
    cold_model = build_model(
        "sage",
        len(known_ids),
        all_features.size(1),
        "features",
        config.dropout,
        len(fitting_vocab) + 1,
    ).to(device)
    optimizer = torch.optim.Adam(cold_model.parameters(), lr=config.learning_rate)
    loader_generator = torch.Generator(device="cpu").manual_seed(SEARCH_SEED)
    best_state = None
    best_valid = float("-inf")
    best_epoch = 0
    stale = 0
    # CHANGED: removed the cold_adjacency / cold_feature_batch / cold_target_batch aliases and pass
    # train_adjacency, train_features and train_targets directly.

    for epoch in range(1, MAX_EPOCHS + 1):
        loss = train_epoch(
            cold_model,
            cold_train_split,
            train_adjacency,
            train_features,
            train_targets,
            config,
            optimizer,
            device,
            loader_generator,
            unknown_target_index=unknown_index,
            target_mask_probability=COLD_TARGET_MASK_PROBABILITY,
        )
        if epoch != 1 and epoch % VALIDATION_INTERVAL:
            continue
        valid_rows = evaluate_cold_cohort(
            cold_model,
            protocol,
            protocol.cohorts["valid"],
            all_features,
            mapped_targets,
            device,
            0,
            SEARCH_SEED,
        )
        valid_overall = next(row for row in valid_rows if row["target_group"] == "overall")
        valid20 = valid_overall["hits20"]
        if valid20 is None:
            raise ValueError("Cold validation has fewer than 20 negatives.")
        print(f"cold epoch={epoch} loss={loss:.4f} valid@20={valid20:.4f}")
        if valid20 > best_valid:
            best_valid = valid20
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in cold_model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= EARLY_STOPPING_CHECKS:
                break
    if best_state is None:
        raise RuntimeError("Cold-start run did not produce a validation checkpoint.")
    cold_model.load_state_dict(best_state)

    cold_dir = run_dir / "cold_nodes"
    cold_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = cold_dir / "best_cold_sage_features.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "model": "sage",
            "input_mode": "features",
            "dropout": config.dropout,
            "best_epoch": best_epoch,
            "best_valid_cold_hits20": best_valid,
            "known_node_ids": protocol.known_node_ids,
            "target_protein_vocab": fitting_vocab,
            "target_unknown_index": unknown_index,
        },
        checkpoint,
    )
    metrics = []
    support_rows = []
    for cohort_name, cohort in protocol.cohorts.items():
        for repeat in range(COLD_SUPPORT_REPEATS):
            support_seed = SEARCH_SEED + 10_000 * (repeat + 1)
            for support_level in COLD_SUPPORT_LEVELS:
                rows = evaluate_cold_cohort(
                    cold_model,
                    protocol,
                    cohort,
                    all_features,
                    mapped_targets,
                    device,
                    support_level,
                    support_seed,
                )
                metrics.extend(
                    {
                        **row,
                        "split": split.split_name,
                        "seed": SEARCH_SEED,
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
                    for source, target in choose_cold_support(
                        cohort,
                        tuple(
                            node for node in cohort.node_ids
                            if len(cohort.support_candidates[node]) >= support_level
                        ),
                        support_level,
                        support_seed,
                    )
                )
    write_rows(cold_dir / "metrics_by_support_seed.csv", metrics)
    write_rows(cold_dir / "support_edges.csv", support_rows)
    write_rows(
        cold_dir / "cohorts.csv",
        [
            {
                "cohort": name,
                "node_id": node,
                "target_group": cohort.target_categories[node],
                "train_support_edges": len(cohort.support_candidates[node]),
            }
            for name, cohort in protocol.cohorts.items()
            for node in cohort.node_ids
        ],
    )
    grouped_metrics: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    metric_keys = ("cohort", "support_level", "target_group")
    for row in metrics:
        key = tuple(row[field] for field in metric_keys)
        grouped_metrics.setdefault(key, []).append(row)
    summary_rows = []
    for key, rows in sorted(grouped_metrics.items()):
        summary: dict[str, Any] = dict(zip(metric_keys, key))
        for field in ("num_nodes", "num_positive_edges", "num_negative_edges"):
            summary[field] = rows[0][field]
        for field in ("hits20", "hits50", "mean_node_pairwise_accuracy"):
            values = [row[field] for row in rows if row[field] is not None]
            summary[f"{field}_mean"] = fmean(values) if values else None
            summary[f"{field}_std"] = stdev(values) if len(values) > 1 else 0.0
        summary_rows.append(summary)
    write_rows(cold_dir / "metrics_summary.csv", summary_rows)
    print(f"Cold-node metrics and checkpoint saved under {cold_dir}")


# ########################################################### [markdown]
# ## 11. Run the enabled phases
#
# This is the only top-level execution path. It reads no CLI arguments: set
# ``SPLIT_PROTOCOLS`` and the ``RUN_*`` constants above to choose what happens.

# ###########################################################
# Runs enabled workflow sections in order using the constants configured at the top of the file.
def run_all() -> None:
    """Execute enabled workflow phases from the constants, loading data once and saving outputs under the run directory."""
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
                "search_spaces": [
                    {
                        "model": model,
                        "input_mode": mode,
                        "dropout_min": search_space[0],
                        "dropout_max": search_space[1],
                        "learning_rate_min": search_space[2],
                        "learning_rate_max": search_space[3],
                        "batch_sizes": search_space[4],
                    }
                    for (model, mode), search_space in SEARCH_SPACES.items()
                ],
                "validation_interval": VALIDATION_INTERVAL,
                "early_stopping_checks": EARLY_STOPPING_CHECKS,
                "cold_support_levels": COLD_SUPPORT_LEVELS,
                "cold_support_repeats": COLD_SUPPORT_REPEATS,
                "cold_target_quotas": COLD_TARGET_QUOTAS,
                "cold_dropout": COLD_DROPOUT,
                "cold_learning_rate": COLD_LEARNING_RATE,
                "cold_batch_size": COLD_BATCH_SIZE,
                "run_search": RUN_SEARCH,
                "run_final_testing": RUN_FINAL_TESTING,
                "run_all_checkpoint_diagnostics": RUN_ALL_CHECKPOINT_DIAGNOSTICS,
                "run_cold_node_testing": RUN_COLD_NODE_TESTING,
            },
            file,
            indent=2,
        )

    benchmark = load_dataset(DATASET_ROOT)
    print(f"Loaded official split with {benchmark.num_nodes:,} nodes.")

    features = load_node_features(ENRICHED_NODES_CSV, benchmark.num_nodes)
    print(f"Node feature coverage: {features.stats}")

    split_by_name = {
        "benchmark": benchmark,
        "random": make_random_split(benchmark, RANDOM_SPLIT_SEED),
    }
    # CHANGED: removed the unknown-split-name check; a typo in SPLIT_PROTOCOLS already raises a KeyError here.
    splits = [split_by_name[name] for name in SPLIT_PROTOCOLS]
    for split in splits:
        print(
            f"{split.split_name}: train={len(split.train_edges):,}, "
            f"valid={len(split.valid_edges):,}, test={len(split.test_edges):,}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    target_indices = features.target_indices.to(device)
    adjacencies = {
        split.split_name: make_sparse_adjacency(
            split.train_edge_index,
            split.num_nodes,
            device,
        )
        for split in splits
    }
    evaluator = Evaluator(name="ogbl-ddi")

    trial_csv: Path | None = None
    if RUN_SEARCH:
        trial_csv = run_search(
            splits,
            features.fingerprints,
            target_indices,
            features.target_vocab,
            adjacencies,
            evaluator,
            device,
            run_dir,
        )
        print(f"Search trial table: {trial_csv.resolve()}")

    # CHANGED: removed the two "trial_csv is None" checks below. The checks at the top of run_all already
    # require RUN_SEARCH whenever final testing or diagnostics are enabled.
    if RUN_FINAL_TESTING:
        final_csv, summary_csv = run_final_tests(
            trial_csv,
            splits,
            features.fingerprints,
            target_indices,
            features.target_vocab,
            adjacencies,
            evaluator,
            device,
            run_dir,
        )
        print(f"Final test results: {final_csv.resolve()}")
        print(f"Final summary: {summary_csv.resolve()}")

    if RUN_ALL_CHECKPOINT_DIAGNOSTICS:
        diagnostic_csv = score_search_checkpoints(
            trial_csv,
            splits,
            features.fingerprints,
            target_indices,
            features.target_vocab,
            adjacencies,
            evaluator,
            device,
            run_dir,
        )
        print(f"Diagnostic test scores (not for selection): {diagnostic_csv.resolve()}")

    if RUN_COLD_NODE_TESTING:
        cold_split = next(
            (split for split in splits if split.split_name == "benchmark"),
            splits[0],
        )
        run_cold_node_tests(
            cold_split,
            features.fingerprints,
            features.target_indices,
            features.target_vocab,
            device,
            run_dir,
        )

    print("Workflow complete.")


if __name__ == "__main__":
    run_all()