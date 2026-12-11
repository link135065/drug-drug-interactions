"""Run single-seed GCN and GraphSAGE comparisons on OGB-DDI."""

from __future__ import annotations

# ##################################################################################### [markdown]
# # DDI model search and final evaluation
#
# ## Run sequence
# 1. Parse run options (`main`): choose `search` or `final`, the split protocol,
#    seeds, and input/output paths.
# 2. Load OGB's official split (`_run`). Optionally derive a notebook-style
#    random split from the official training positives.
# 3. Load Morgan fingerprints and target-protein annotations; build and cache
#    the train-only message-passing adjacency for each split.
# 4. In `run`, train one model for each architecture/input-mode combination
#    with seed 42, select checkpoints using validation, and score test once.
# 5. Save all validation/test metrics, checkpoints, and the run log together.
#
# The test split is not used to choose search settings or checkpoints.

# #####################################################################################
# Imports
import argparse
import csv
import math
import os
import random
import subprocess
import sys
from contextlib import contextmanager
from statistics import fmean, stdev
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter
from typing import Iterator
from sklearn.metrics import roc_auc_score

import torch
from ogb.linkproppred import Evaluator
from torch.nn import functional as F
from torch.utils.data import DataLoader

from part2.data import (
    DDISplit,
    PROJECT_ROOT,
    load_ogb_ddi,
    make_random_split,
    make_sparse_adjacency,
    sample_undirected_negatives,
)
from part2.features import load_morgan_features, load_target_protein_indices
from part2.models import (
    InputMode,
    LATENT_DIM,
    TARGET_PROTEIN_EMBEDDING_DIM,
    GCNModel,
    ModelName,
    SAGEModel,
    build_model,
)


# ##################################################################################### [markdown]
# ## Run settings
#
# `MODEL_NAMES` and `INPUT_MODES` define the configured model/input combinations.
# Each combination uses one sampled configuration and the same training seed.

# #####################################################################################
# MODEL_NAMES: tuple[ModelName, ...] = ("gcn", "sage-mean", "sage-pool")
MODEL_NAMES: tuple[ModelName, ...] = ("sage-pool",)
INPUT_MODES: tuple[InputMode, ...] = ("embeddings", "features", "both")
TRIALS_PER_SETTING = 1
RUN_SEED = 42
MAX_EPOCHS = 100
VALIDATION_INTERVAL = 5
EARLY_STOPPING_CHECKS = 3
PREDICTION_BATCH_SIZE = 65_536


@dataclass(frozen=True)
class SearchSpace:
    dropout_min: float
    dropout_max: float
    learning_rate_min: float
    learning_rate_max: float
    batch_sizes: tuple[int, ...]


SEARCH_SPACES: dict[tuple[ModelName, InputMode], SearchSpace] = {
    # ("gcn", "embeddings"): SearchSpace(0.20, 0.30, 0.0006, 0.0015, (32_768,)),
    # ("gcn", "features"): SearchSpace(0.50, 0.65, 0.0003, 0.0004, (16_384,)),
    # ("gcn", "both"): SearchSpace(0.10, 0.20, 0.0001, 0.0002, (65_536,)),
    # ("sage-mean", "embeddings"): SearchSpace(
    #     0.25, 0.40, 0.0002, 0.0010, (16_384,)
    # ),
    # ("sage-mean", "features"): SearchSpace(0.50, 0.75, 0.0003, 0.0015, (16_384,)),
    # ("sage-mean", "both"): SearchSpace(
    #     0.10, 0.40, 0.0003, 0.0060, (32_768,)
    # ),
    ("sage-pool", "embeddings"): SearchSpace(
        0.25, 0.40, 0.0004, 0.0005, (16_384,)
    ),
    ("sage-pool", "features"): SearchSpace(
        0.50, 0.75, 0.0003, 0.0004, (16_384,)
    ),
    ("sage-pool", "both"): SearchSpace(
        0.3, 0.40, 0.001, 0.0008, (16_384,)
    ),
}

TRIAL_FIELDS = (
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
    "checkpoint",
)
FINAL_FIELDS = (
    "split",
    "split_seed",
    "model",
    "input_mode",
    "trial",
    "seed",
    "dropout",
    "learning_rate",
    "batch_size",
    "target_vocab_size",
    "target_embedding_dim",
    "best_epoch",
    "valid_hits20",
    "valid_hits50",
    "valid_roc_auc",
    "test_hits20",
    "test_hits50",
    "test_roc_auc",
    "checkpoint",
)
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
SUMMARY_FIELDS = (
    "split",
    "split_seed",
    "model",
    "input_mode",
    "seeds",
    "mean_valid_hits20",
    "std_valid_hits20",
    "mean_valid_hits50",
    "std_valid_hits50",
    "mean_test_hits20",
    "std_test_hits20",
    "mean_test_hits50",
    "std_test_hits50",
    "mean_valid_roc_auc",
    "std_valid_roc_auc",
    "mean_test_roc_auc",
    "std_test_roc_auc",
)


# ##################################################################################### [markdown]
# ## Trial records and logging

# #####################################################################################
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
    """Mirror stdout/stderr, including native-library output, to a run log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    saved_stdout = os.dup(1)
    saved_stderr = os.dup(2)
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
        raise

    if tee_process.stdin is None:
        os.close(saved_stdout)
        os.close(saved_stderr)
        raise RuntimeError("Failed to open the run log stream.")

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
    return (
        math.trunc(learning_rate * 100_000)
        / 100_000
    )


def sample_trial_config(
    rng: random.Random,
    model_name: ModelName,
    input_mode: InputMode,
) -> TrialConfig:
    """Draw from the search space configured for this model/input pair."""
    # Learning rates are sampled uniformly in log space; dropout is sampled
    # in whole percentage points, and batch size is selected from its options.
    search_space = SEARCH_SPACES[(model_name, input_mode)]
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
    """Keep chemistry out of the embedding-only baseline."""
    return None if input_mode == "embeddings" else node_features


def message_passing_graph(
    model_name: ModelName,
    split: DDISplit,
    train_adj_t: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Use COO edges for pooling SAGE and cached CSR adjacency otherwise."""
    if model_name == "sage-pool":
        return split.train_edge_index.to(device)
    return train_adj_t


# ##################################################################################### [markdown]
# ## One training epoch and evaluation
#
# Training batches positive training edges and samples matching negative edges.
# The encoder always sees the fixed training-only graph. Validation/test edges
# are scored as candidates; they are never added to message passing.

# #####################################################################################
def sample_training_negatives(
    train_edge_index: torch.Tensor,
    num_nodes: int,
    count: int,
) -> torch.Tensor:
    """Sample training non-edges while excluding training positives only."""
    return sample_undirected_negatives(
        train_edge_index,
        num_nodes,
        count,
    )


def train_epoch(
    model: GCNModel | SAGEModel,
    split: DDISplit,
    train_adj_t: torch.Tensor,
    node_features: torch.Tensor | None,
    target_protein_indices: torch.Tensor,
    batch_size: int,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loader_generator: torch.Generator,
) -> float:
    """Train one full graph-encoder pass over positive edge batches."""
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
        # Held-out positives are intentionally unknown to the training sampler.
        negative_batch = sample_training_negatives(
            split.train_edge_index,
            split.num_nodes,
            positive_batch.size(0),
        ).to(device)
        optimizer.zero_grad()
        # Encode all nodes from the fixed train-only graph, then score this batch.
        node_embeddings = model.encoder(
            train_adj_t, node_features, target_protein_indices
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
    """Return Hits@k, precision@k, and recall@k for the scored candidates."""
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
    model: GCNModel | SAGEModel,
    train_adj_t: torch.Tensor,
    positive_edges: torch.Tensor,
    negative_edges: torch.Tensor,
    node_features: torch.Tensor | None,
    target_protein_indices: torch.Tensor | None,
    evaluator: Evaluator,
    device: torch.device,
) -> EvaluationMetrics:
    """Score candidates using Hits@k, precision/recall, and ROC-AUC."""
    model.eval()
    node_embeddings = model.encoder(
        train_adj_t, node_features, target_protein_indices
    )

    def predict(edge_pairs: torch.Tensor) -> torch.Tensor:
        predictions = []
        # Chunk candidate scoring to keep evaluation memory use bounded.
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
    model_name: ModelName,
    input_mode: InputMode,
    config: TrialConfig,
    split: DDISplit,
    train_adj_t: torch.Tensor,
    features: torch.Tensor,
    target_protein_indices: torch.Tensor,
    target_protein_vocab: dict[str, int],
    evaluator: Evaluator,
    device: torch.device,
    seed: int,
    checkpoint: Path,
) -> FitResult:
    """Train one configuration, selecting and saving checkpoints by validation only."""
    _set_seed(seed)
    # The input mode determines whether the model receives learned node
    # embeddings, Morgan/protein features, or both. `build_model` chooses GCN
    # versus GraphSAGE and constructs that input pipeline.
    node_features = _model_features(input_mode, features.to(device))
    model = build_model(
        model_name=model_name,
        num_nodes=split.num_nodes,
        feature_dim=features.size(1),
        input_mode=input_mode,
        dropout=config.dropout,
        num_target_proteins=(
            len(target_protein_vocab) if input_mode != "embeddings" else 0
        ),
    ).to(device)
    train_graph = message_passing_graph(model_name, split, train_adj_t, device)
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

    # Save the best validation checkpoint; the test split is not consulted here.
    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_started_at = perf_counter()
        mean_loss = train_epoch(
            model,
            split,
            train_graph,
            node_features,
            target_protein_indices,
            config.batch_size,
            optimizer,
            device,
            loader_generator,
        )
        should_validate = epoch == 1 or epoch % VALIDATION_INTERVAL == 0
        if not should_validate:
            print(
                f"{model_name}/{input_mode} epoch {epoch:03d} "
                f"loss={mean_loss:.4f} "
                f"epoch_time={perf_counter() - epoch_started_at:.1f}s",
                flush=True,
            )
            continue

        valid_metrics = evaluate_hits(
            model,
            train_graph,
            split.valid_edges,
            split.valid_negatives,
            node_features,
            target_protein_indices,
            evaluator,
            device,
        )
        valid_hits20 = valid_metrics.ogb_hits20
        valid_hits50 = valid_metrics.hits_at_50
        valid_roc_auc = valid_metrics.roc_auc
        print(
            f"{model_name}/{input_mode} epoch {epoch:03d} "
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
                    "model": model_name,
                    "input_mode": input_mode,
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
            # Stop after three validation checks without a new best score.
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


# ##################################################################################### [markdown]
# ## Optional search phase
#
# For each requested split, run all configured model/input-mode combinations
# and `TRIALS_PER_SETTING` sampled configurations. `trials.csv` records the
# sampled settings and each trial's validation-selected checkpoint.

# #####################################################################################
def _as_model_name(value: str) -> ModelName:
    if value not in MODEL_NAMES:
        raise ValueError(f"Unknown model name in trial results: {value}.")
    return value


def _as_input_mode(value: str) -> InputMode:
    if value not in INPUT_MODES:
        raise ValueError(f"Unknown input mode in trial results: {value}.")
    return value


def run_search(
    splits: list[DDISplit],
    train_adj_by_split: dict[str, torch.Tensor],
    features: torch.Tensor,
    target_protein_indices: torch.Tensor,
    target_protein_vocab: dict[str, int],
    evaluator: Evaluator,
    device: torch.device,
    seed: int,
    output_dir: Path,
) -> Path:
    """Run the configured number of trials per model/input pair."""
    trial_csv = output_dir / "trials.csv"
    trial_csv.parent.mkdir(parents=True, exist_ok=True)
    with trial_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        for split in splits:
            # Keep config sampling reproducible and independent per split.
            split_offset = 0 if split.split_name == "benchmark" else 1
            split_rng = random.Random(seed + split_offset)
            train_adj_t = train_adj_by_split[split.split_name]
            for model_name in MODEL_NAMES:
                for input_mode in INPUT_MODES:
                    for trial in range(1, TRIALS_PER_SETTING + 1):
                        # This is where the concrete hyperparameters for one
                        # model/input/trial combination are chosen.
                        config = sample_trial_config(
                            split_rng, model_name, input_mode
                        )
                        checkpoint = (
                            output_dir
                            / "checkpoints"
                            / split.split_name
                            / f"{model_name}_{input_mode}_trial{trial:02d}.pt"
                        )
                        print(
                            f"\nTrial {trial}/{TRIALS_PER_SETTING}: "
                            f"{split.split_name}/{model_name}/{input_mode} "
                            f"dropout={config.dropout:.2f} "
                            f"learning_rate={config.learning_rate:.5f} "
                            f"batch_size={config.batch_size}",
                            flush=True,
                        )
                        fit = fit_trial(
                            model_name=model_name,
                            input_mode=input_mode,
                            config=config,
                            split=split,
                            train_adj_t=train_adj_t,
                            features=features,
                            target_protein_indices=target_protein_indices,
                            target_protein_vocab=target_protein_vocab,
                            evaluator=evaluator,
                            device=device,
                            seed=seed,
                            checkpoint=checkpoint,
                        )
                        writer.writerow(
                            {
                                "split": split.split_name,
                                "split_seed": split.split_seed,
                                "model": model_name,
                                "input_mode": input_mode,
                                "trial": trial,
                                "seed": seed,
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
                                "checkpoint": fit.checkpoint.resolve(),
                            },
                        )
                        file.flush()
    return trial_csv


def run_once(
    splits: list[DDISplit],
    train_adj_by_split: dict[str, torch.Tensor],
    features: torch.Tensor,
    target_protein_indices: torch.Tensor,
    target_protein_vocab: dict[str, int],
    evaluator: Evaluator,
    device: torch.device,
    seed: int,
    output_dir: Path,
) -> Path:
    """Train and evaluate each architecture/input combination once."""
    scores_csv = output_dir / "scores.csv"
    scores_csv.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    with scores_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        for split in splits:
            train_adj_t = train_adj_by_split[split.split_name]
            for model_name in MODEL_NAMES:
                for input_mode in INPUT_MODES:
                    config = sample_trial_config(rng, model_name, input_mode)
                    checkpoint = (
                        output_dir
                        / "checkpoints"
                        / split.split_name
                        / f"{model_name}_{input_mode}_seed{seed}.pt"
                    )
                    print(
                        f"\nRun {split.split_name}/{model_name}/{input_mode} "
                        f"seed={seed} dropout={config.dropout:.2f} "
                        f"learning_rate={config.learning_rate:.5f} "
                        f"batch_size={config.batch_size}",
                        flush=True,
                    )
                    fit = fit_trial(
                        model_name=model_name,
                        input_mode=input_mode,
                        config=config,
                        split=split,
                        train_adj_t=train_adj_t,
                        features=features,
                        target_protein_indices=target_protein_indices,
                        target_protein_vocab=target_protein_vocab,
                        evaluator=evaluator,
                        device=device,
                        seed=seed,
                        checkpoint=checkpoint,
                    )
                    model = build_model(
                        model_name=model_name,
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
                    node_features = _model_features(input_mode, features.to(device))
                    test_metrics = evaluate_hits(
                        model,
                        message_passing_graph(
                            model_name, split, train_adj_t, device
                        ),
                        split.test_edges,
                        split.test_negatives,
                        node_features,
                        target_protein_indices,
                        evaluator,
                        device,
                    )
                    result: dict[str, object] = {
                        "split": split.split_name,
                        "split_seed": split.split_seed,
                        "model": model_name,
                        "input_mode": input_mode,
                        "trial": 1,
                        "seed": seed,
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
                        f"Completed {split.split_name}/{model_name}/{input_mode}: "
                        f"valid_hits@20={fit.best_valid_hits20:.4f} "
                        f"valid_roc_auc={fit.best_valid_roc_auc:.4f} "
                        f"test_hits@20={test_metrics.ogb_hits20:.4f} "
                        f"test_roc_auc={test_metrics.roc_auc:.4f}",
                        flush=True,
                    )
    return scores_csv


# ##################################################################################### [markdown]
# ## Final phase
#
# Read the completed search table, select settings by validation Hits@20, and
# evaluate the validation-selected checkpoint on the held-out test split.

# #####################################################################################
def _best_trials(
    trial_csv: Path,
    split_names: set[str],
) -> dict[tuple[str, str, str], dict[str, str]]:
    """Require a complete search before using validation results to choose configs."""
    best: dict[tuple[str, str, str], dict[str, str]] = {}
    trials_by_setting: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    with trial_csv.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["split"] not in split_names:
                continue
            key = (row["split"], row["model"], row["input_mode"])
            trials_by_setting.setdefault(key, []).append(row)
            if key not in best or float(row["best_valid_hits20"]) > float(
                best[key]["best_valid_hits20"]
            ):
                best[key] = row
    expected = {
        (split_name, model, mode)
        for split_name in split_names
        for model in MODEL_NAMES
        for mode in INPUT_MODES
    }
    if set(trials_by_setting) != expected:
        missing = sorted(expected - set(trials_by_setting))
        raise ValueError(
            f"Trial results are missing split/model/input settings: {missing}."
        )
    expected_trial_ids = list(range(1, TRIALS_PER_SETTING + 1))
    for key, rows in trials_by_setting.items():
        trial_ids = sorted(int(row["trial"]) for row in rows)
        if trial_ids != expected_trial_ids:
            raise ValueError(
                f"Expected trials {expected_trial_ids} for {key}, got {trial_ids}."
            )
    return best


def run_final_evaluation(
    trial_csv: Path,
    splits: list[DDISplit],
    train_adj_by_split: dict[str, torch.Tensor],
    features: torch.Tensor,
    target_protein_indices: torch.Tensor,
    target_protein_vocab: dict[str, int],
    evaluator: Evaluator,
    device: torch.device,
    seeds: list[int],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Retrain each split's selected configs, then test once per final seed."""
    split_names = {split.split_name for split in splits}
    selected_trials = _best_trials(trial_csv, split_names)
    final_csv = output_dir / "final_results.csv"
    summary_csv = output_dir / "final_summary.csv"
    final_csv.parent.mkdir(parents=True, exist_ok=True)
    grouped_results: dict[tuple[str, str, str], list[dict[str, object]]] = {}

    with final_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FINAL_FIELDS)
        writer.writeheader()
        for split in splits:
            train_adj_t = train_adj_by_split[split.split_name]
            for model_name in MODEL_NAMES:
                for input_mode in INPUT_MODES:
                    row = selected_trials[(split.split_name, model_name, input_mode)]
                    row_split_seed = (
                        int(row["split_seed"]) if row["split_seed"] else None
                    )
                    if row_split_seed != split.split_seed:
                        raise ValueError(
                            f"Trial split seed {row_split_seed} does not match "
                            f"the requested {split.split_name} split seed "
                            f"{split.split_seed}."
                        )
                    config = TrialConfig(
                        dropout=float(row["dropout"]),
                        learning_rate=_truncate_learning_rate(
                            float(row["learning_rate"])
                        ),
                        batch_size=int(row["batch_size"]),
                    )
                    for seed in seeds:
                        # The chosen trial supplies hyperparameters; this seed
                        # supplies a fresh initialization/training run.
                        checkpoint = (
                            output_dir
                            / "final_checkpoints"
                            / split.split_name
                            / f"{model_name}_{input_mode}_seed{seed}.pt"
                        )
                        fit = fit_trial(
                            model_name=model_name,
                            input_mode=input_mode,
                            config=config,
                            split=split,
                            train_adj_t=train_adj_t,
                            features=features,
                            target_protein_indices=target_protein_indices,
                            target_protein_vocab=target_protein_vocab,
                            evaluator=evaluator,
                            device=device,
                            seed=seed,
                            checkpoint=checkpoint,
                        )
                        model = build_model(
                            model_name=model_name,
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
                        test_metrics = evaluate_hits(
                            model,
                            message_passing_graph(
                                model_name, split, train_adj_t, device
                            ),
                            split.test_edges,
                            split.test_negatives,
                            node_features,
                            target_protein_indices,
                            evaluator,
                            device,
                        )
                        result = {
                            "split": split.split_name,
                            "split_seed": split.split_seed,
                            "model": model_name,
                            "input_mode": input_mode,
                            "trial": row["trial"],
                            "seed": seed,
                            "dropout": config.dropout,
                            "learning_rate": f"{config.learning_rate:.5f}",
                            "batch_size": config.batch_size,
                            "target_vocab_size": len(target_protein_vocab),
                            "target_embedding_dim": (
                                TARGET_PROTEIN_EMBEDDING_DIM
                                if input_mode != "embeddings"
                                else 0
                            ),
                            "best_epoch": fit.best_epoch,
                            "valid_hits20": fit.best_valid_hits20,
                            "valid_hits50": fit.best_valid_hits50,
                            "valid_roc_auc": fit.best_valid_roc_auc,
                            "test_hits20": test_metrics.ogb_hits20,
                            "test_hits50": test_metrics.hits_at_50,
                            "test_roc_auc": test_metrics.roc_auc,
                            "checkpoint": fit.checkpoint.resolve(),
                        }
                        writer.writerow(result)
                        file.flush()
                        grouped_results.setdefault(
                            (split.split_name, model_name, input_mode), []
                        ).append(result)
                        print(
                            f"Final {split.split_name}/{model_name}/{input_mode} "
                            f"seed={seed}: valid_hits@20={fit.best_valid_hits20:.4f} "
                            f"valid_hits@50={fit.best_valid_hits50:.4f} "
                            f"valid_roc_auc={fit.best_valid_roc_auc:.4f} "
                            f"test_hits@20={test_metrics.ogb_hits20:.4f} "
                            f"test_hits@50={test_metrics.hits_at_50:.4f} "
                            f"test_roc_auc={test_metrics.roc_auc:.4f}",
                            flush=True,
                        )

    with summary_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for (split_name, model_name, input_mode), results in sorted(
            grouped_results.items()
        ):
            valid_scores = [float(row["valid_hits20"]) for row in results]
            valid_hits50_scores = [
                float(row["valid_hits50"]) for row in results
            ]
            test_scores = [float(row["test_hits20"]) for row in results]
            test_hits50_scores = [
                float(row["test_hits50"]) for row in results
            ]
            valid_roc_auc_scores = [
                float(row["valid_roc_auc"]) for row in results
            ]
            test_roc_auc_scores = [
                float(row["test_roc_auc"]) for row in results
            ]
            writer.writerow(
                {
                    "split": split_name,
                    "split_seed": results[0]["split_seed"],
                    "model": model_name,
                    "input_mode": input_mode,
                    "seeds": ",".join(str(seed) for seed in seeds),
                    "mean_valid_hits20": fmean(valid_scores),
                    "std_valid_hits20": (
                        stdev(valid_scores) if len(valid_scores) > 1 else 0.0
                    ),
                    "mean_valid_hits50": fmean(valid_hits50_scores),
                    "std_valid_hits50": (
                        stdev(valid_hits50_scores)
                        if len(valid_hits50_scores) > 1
                        else 0.0
                    ),
                    "mean_test_hits20": fmean(test_scores),
                    "std_test_hits20": (
                        stdev(test_scores) if len(test_scores) > 1 else 0.0
                    ),
                    "mean_test_hits50": fmean(test_hits50_scores),
                    "std_test_hits50": (
                        stdev(test_hits50_scores)
                        if len(test_hits50_scores) > 1
                        else 0.0
                    ),
                    "mean_valid_roc_auc": fmean(valid_roc_auc_scores),
                    "std_valid_roc_auc": (
                        stdev(valid_roc_auc_scores)
                        if len(valid_roc_auc_scores) > 1
                        else 0.0
                    ),
                    "mean_test_roc_auc": fmean(test_roc_auc_scores),
                    "std_test_roc_auc": (
                        stdev(test_roc_auc_scores)
                        if len(test_roc_auc_scores) > 1
                        else 0.0
                    ),
                }
            )
    return final_csv, summary_csv


# ##################################################################################### [markdown]
# ## Run options and orchestration
#
# `_run` creates the split(s), loads features, and dispatches to the selected
# phase. `main` creates a timestamped run directory and mirrors console output
# to `run.log`; the default run writes `scores.csv` and checkpoints beside it.

# #####################################################################################
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run GCN, mean-GraphSAGE, and pooling-GraphSAGE once per input mode."
        )
    )
    parser.add_argument(
        "--phase",
        choices=("run", "search", "final"),
        default="run",
        help="Run all nine settings once, search trials, or evaluate search results.",
    )
    parser.add_argument(
        "--split",
        choices=("both", "benchmark", "random"),
        default="benchmark",
        help="Split protocol(s) to run or evaluate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        choices=(RUN_SEED,),
        default=RUN_SEED,
        help="Training seed (fixed at 42).",
    )
    parser.add_argument(
        "--random-split-seed",
        type=int,
        default=RUN_SEED,
        help="Seed used to reproduce the notebook-style random split.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "dataset",
        help="Directory containing the OGB dataset.",
    )
    parser.add_argument(
        "--feature-csv",
        type=Path,
        default=PROJECT_ROOT / "enriched_nodes.csv",
        help="Node-ID-aligned CSV containing SMILES fields.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "part2" / "runs",
        help="Directory for CSV results and checkpoints.",
    )
    parser.add_argument(
        "--trials-csv",
        type=Path,
        help="Required for --phase final: path to completed search trials.csv.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        help="Path for a copy of terminal output (defaults to a timestamped log).",
    )
    return parser.parse_args()


def _run(args: argparse.Namespace, run_dir: Path) -> None:
    if args.phase == "final" and args.trials_csv is None:
        raise SystemExit("--trials-csv is required for --phase final.")

    # 1. Start with the validated official OGB split. `make_random_split`
    #    derives a separate protocol from its official training positives.
    benchmark = load_ogb_ddi(args.dataset_root)
    splits: list[DDISplit] = []
    if args.split in ("benchmark", "both"):
        splits.append(benchmark)
    if args.split in ("random", "both"):
        splits.append(make_random_split(benchmark, args.random_split_seed))

    # 2. Load node-aligned chemistry and target-protein features once; both
    #    split protocols and all model/input combinations reuse them.
    features, feature_stats = load_morgan_features(
        args.feature_csv, benchmark.num_nodes
    )
    target_protein_indices, target_protein_vocab, target_stats = (
        load_target_protein_indices(args.feature_csv, benchmark.num_nodes)
    )
    print(
        f"Loaded {benchmark.num_nodes} nodes; Morgan fingerprints: "
        f"{feature_stats.smiles_available} available, "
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
    # 3. Build message-passing adjacency from each split's training edges only.
    #    Reuse it across trials so validation/test edges cannot enter the graph.
    train_adj_by_split = {
        split.split_name: make_sparse_adjacency(
            split.train_edge_index,
            split.num_nodes,
            device,
        )
        for split in splits
    }
    evaluator = Evaluator(name="ogbl-ddi")

    if args.phase == "run":
        results = run_once(
            splits,
            train_adj_by_split,
            features,
            target_protein_indices,
            target_protein_vocab,
            evaluator,
            device,
            args.seed,
            run_dir,
        )
        print(f"All validation/test scores: {results.resolve()}", flush=True)
    elif args.phase == "search":
        # 4a. Sample and train trial configurations; test scores are not read.
        results = run_search(
            splits,
            train_adj_by_split,
            features,
            target_protein_indices,
            target_protein_vocab,
            evaluator,
            device,
            args.seed,
            run_dir,
        )
        print(f"Search results: {results.resolve()}", flush=True)
    else:
        if args.trials_csv is None:
            raise RuntimeError("Final evaluation requires a trials CSV.")
        # 4b. Select by validation from `trials.csv`, retrain with final seeds,
        #     and evaluate test edges only after checkpoint selection.
        final_results, summary_results = run_final_evaluation(
            args.trials_csv,
            splits,
            train_adj_by_split,
            features,
            target_protein_indices,
            target_protein_vocab,
            evaluator,
            device,
            [args.seed],
            args.output_dir,
        )
        print(f"Final results: {final_results.resolve()}", flush=True)
        print(f"Final summary: {summary_results.resolve()}", flush=True)


def main() -> None:
    args = _parse_args()
    run_started_at = perf_counter()
    started_at = datetime.now()
    # A unique directory keeps this search's CSVs, checkpoints, and log
    # together, even when multiple runs use the same output root.
    run_dir_prefix = "search" if args.phase == "search" else "run"
    run_dir = args.output_dir / started_at.strftime(
        f"{run_dir_prefix}_{args.split}_seed{args.seed}_%Y%m%d_%H%M%S"
    )
    if args.log_file is not None:
        log_path = args.log_file
    elif args.phase != "final":
        log_path = run_dir / "run.log"
    else:
        log_path = args.output_dir / "logs" / started_at.strftime(
            f"final_seed{args.seed}_%Y%m%d_%H%M%S.log"
        )

    with _tee_output(log_path):
        print(f"Saving terminal output to: {log_path.resolve()}", flush=True)
        try:
            _run(args, run_dir)
        finally:
            print(
                f"Total run time: {_format_elapsed(perf_counter() - run_started_at)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
