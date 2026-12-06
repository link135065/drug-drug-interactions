"""Search GCN/GraphSAGE settings on the official OGB DDI benchmark."""

from __future__ import annotations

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
from datetime import datetime
from pathlib import Path
from typing import Iterator, Literal

import torch
from ogb.linkproppred import Evaluator
from torch.nn import functional as F
from torch_geometric.utils import negative_sampling
from torch.utils.data import DataLoader

from part2.data import (
    OGBDDIData,
    PROJECT_ROOT,
    load_ogb_ddi,
    make_sparse_adjacency,
)
from part2.features import load_morgan_features
from part2.models import InputMode, LATENT_DIM, GCNModel, SAGEModel, build_model


# The Cartesian product of these lists gives the six comparisons in PLAN2.md.
MODEL_NAMES: tuple[Literal["gcn", "sage"], ...] = ("gcn", "sage")
INPUT_MODES: tuple[InputMode, ...] = ("embeddings", "features", "both")
BATCH_SIZES = (16_384, 32_768, 65_536)
TRIALS_PER_SETTING = 8
MAX_EPOCHS = 100
VALIDATION_INTERVAL = 15
EARLY_STOPPING_CHECKS = 3
LEARNING_RATE_MIN = 1e-4
LEARNING_RATE_MAX = 1e-2
DROPOUT_MIN = 0.1
DROPOUT_MAX = 0.8
PREDICTION_BATCH_SIZE = 65_536

TRIAL_FIELDS = (
    "model",
    "input_mode",
    "trial",
    "seed",
    "dropout",
    "learning_rate",
    "batch_size",
    "embedding_dim",
    "max_epochs",
    "best_epoch",
    "best_valid_hits20",
    "checkpoint",
)
FINAL_FIELDS = (
    "model",
    "input_mode",
    "trial",
    "seed",
    "dropout",
    "learning_rate",
    "batch_size",
    "best_epoch",
    "valid_hits20",
    "test_hits20",
    "checkpoint",
)
SUMMARY_FIELDS = (
    "model",
    "input_mode",
    "seeds",
    "mean_valid_hits20",
    "std_valid_hits20",
    "mean_test_hits20",
    "std_test_hits20",
)


@dataclass(frozen=True)
class TrialConfig:
    dropout: float
    learning_rate: float
    batch_size: int


@dataclass(frozen=True)
class FitResult:
    best_epoch: int
    best_valid_hits20: float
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
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_trial_config(rng: random.Random) -> TrialConfig:
    """Draw one random configuration from the fixed search space."""
    log_learning_rate = rng.uniform(
        math.log(LEARNING_RATE_MIN), math.log(LEARNING_RATE_MAX)
    )
    return TrialConfig(
        dropout=rng.uniform(DROPOUT_MIN, DROPOUT_MAX),
        learning_rate=math.exp(log_learning_rate),
        batch_size=rng.choice(BATCH_SIZES),
    )


def _model_features(
    input_mode: InputMode, node_features: torch.Tensor
) -> torch.Tensor | None:
    """Keep chemistry out of the embedding-only baseline."""
    return None if input_mode == "embeddings" else node_features


def sample_training_negatives(
    train_edge_index: torch.Tensor,
    num_nodes: int,
    count: int,
) -> torch.Tensor:
    """Sample undirected training non-edges, returning [count, 2] pairs."""
    # Exclude only the training adjacency; held-out labels are not used to train.
    # PyG returns both directions for undirected samples, so request an even count.
    requested_count = count + count % 2
    sampled = negative_sampling(
        edge_index=train_edge_index,
        num_nodes=num_nodes,
        num_neg_samples=requested_count,
        force_undirected=True,
    )
    negatives = sampled[:, :count].t().contiguous()
    if negatives.size(0) != count:
        raise RuntimeError(
            f"Requested {count} training negatives but sampled {negatives.size(0)}."
        )
    if (negatives[:, 0] == negatives[:, 1]).any().item():
        raise RuntimeError("Negative sampler returned a self-pair.")
    return negatives


def train_epoch(
    model: GCNModel | SAGEModel,
    benchmark: OGBDDIData,
    train_adj_t: torch.Tensor,
    node_features: torch.Tensor | None,
    batch_size: int,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loader_generator: torch.Generator,
) -> float:
    """Train one full graph-encoder pass over positive edge batches."""
    model.train()
    edge_loader = DataLoader(
        benchmark.train_edges,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    total_loss = 0.0
    num_batches = len(edge_loader)

    for positive_batch in edge_loader:
        positive_batch = positive_batch.to(device)
        # Fresh negatives each batch provide varied examples without sampling
        # known training positives as false negatives.
        negative_batch = sample_training_negatives(
            benchmark.train_edge_index,
            benchmark.num_nodes,
            positive_batch.size(0),
        ).to(device)
        optimizer.zero_grad()
        # Encode all nodes from the fixed train-only graph, then score this batch.
        node_embeddings = model.encoder(train_adj_t, node_features)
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
def evaluate_hits20(
    model: GCNModel | SAGEModel,
    train_adj_t: torch.Tensor,
    positive_edges: torch.Tensor,
    negative_edges: torch.Tensor,
    node_features: torch.Tensor | None,
    evaluator: Evaluator,
    device: torch.device,
) -> float:
    """Score official positive/negative candidates with the OGB Hits@20 evaluator."""
    model.eval()
    node_embeddings = model.encoder(train_adj_t, node_features)

    def predict(edge_pairs: torch.Tensor) -> torch.Tensor:
        predictions = []
        # Chunk candidate scoring to keep evaluation memory use bounded.
        for start in range(0, edge_pairs.size(0), PREDICTION_BATCH_SIZE):
            batch = edge_pairs[start : start + PREDICTION_BATCH_SIZE].to(device)
            predictions.append(model.decoder(node_embeddings, batch).cpu())
        return torch.cat(predictions)

    positive_predictions = predict(positive_edges)
    negative_predictions = predict(negative_edges)
    result = evaluator.eval(
        {
            "y_pred_pos": positive_predictions,
            "y_pred_neg": negative_predictions,
        }
    )
    return float(result["hits@20"])


def fit_trial(
    model_name: Literal["gcn", "sage"],
    input_mode: InputMode,
    config: TrialConfig,
    benchmark: OGBDDIData,
    train_adj_t: torch.Tensor,
    features: torch.Tensor,
    evaluator: Evaluator,
    device: torch.device,
    seed: int,
    checkpoint: Path,
) -> FitResult:
    """Train one configuration, selecting and saving checkpoints by validation only."""
    _set_seed(seed)
    node_features = _model_features(input_mode, features.to(device))
    model = build_model(
        model_name=model_name,
        num_nodes=benchmark.num_nodes,
        feature_dim=features.size(1),
        input_mode=input_mode,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loader_generator = torch.Generator(device="cpu")
    loader_generator.manual_seed(seed)

    best_valid_hits20 = float("-inf")
    best_epoch = 0
    stale_checks = 0
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, MAX_EPOCHS + 1):
        mean_loss = train_epoch(
            model,
            benchmark,
            train_adj_t,
            node_features,
            config.batch_size,
            optimizer,
            device,
            loader_generator,
        )
        if epoch != 1 and epoch % VALIDATION_INTERVAL != 0:
            continue

        valid_hits20 = evaluate_hits20(
            model,
            train_adj_t,
            benchmark.valid_edges,
            benchmark.valid_negatives,
            node_features,
            evaluator,
            device,
        )
        print(
            f"{model_name}/{input_mode} epoch {epoch:03d} "
            f"loss={mean_loss:.4f} valid_hits@20={valid_hits20:.4f}",
            flush=True,
        )

        if valid_hits20 > best_valid_hits20:
            best_valid_hits20 = valid_hits20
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
                    "best_epoch": best_epoch,
                    "best_valid_hits20": best_valid_hits20,
                },
                checkpoint,
            )
        else:
            # Stop after three validation checks without a new best score.
            stale_checks += 1
            if stale_checks >= EARLY_STOPPING_CHECKS:
                break

    if best_epoch == 0:
        raise RuntimeError("Training completed without a validation checkpoint.")
    return FitResult(best_epoch, best_valid_hits20, checkpoint)


def _as_model_name(value: str) -> Literal["gcn", "sage"]:
    if value not in MODEL_NAMES:
        raise ValueError(f"Unknown model name in trial results: {value}.")
    return value


def _as_input_mode(value: str) -> InputMode:
    if value not in INPUT_MODES:
        raise ValueError(f"Unknown input mode in trial results: {value}.")
    return value


def run_search(
    benchmark: OGBDDIData,
    train_adj_t: torch.Tensor,
    features: torch.Tensor,
    evaluator: Evaluator,
    device: torch.device,
    seed: int,
    output_dir: Path,
) -> Path:
    """Run the same five-trial random search for each model/input combination."""
    rng = random.Random(seed)
    trial_csv = output_dir / "trials.csv"
    trial_csv.parent.mkdir(parents=True, exist_ok=True)
    with trial_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        for model_name in MODEL_NAMES:
            for input_mode in INPUT_MODES:
                for trial in range(1, TRIALS_PER_SETTING + 1):
                    config = sample_trial_config(rng)
                    checkpoint = (
                        output_dir
                        / "checkpoints"
                        / f"{model_name}_{input_mode}_trial{trial:02d}.pt"
                    )
                    print(
                        f"\nTrial {trial}/{TRIALS_PER_SETTING}: "
                        f"{model_name}/{input_mode} {config}",
                        flush=True,
                    )
                    fit = fit_trial(
                        model_name=model_name,
                        input_mode=input_mode,
                        config=config,
                        benchmark=benchmark,
                        train_adj_t=train_adj_t,
                        features=features,
                        evaluator=evaluator,
                        device=device,
                        seed=seed,
                        checkpoint=checkpoint,
                    )
                    writer.writerow(
                        {
                            "model": model_name,
                            "input_mode": input_mode,
                            "trial": trial,
                            "seed": seed,
                            "dropout": config.dropout,
                            "learning_rate": config.learning_rate,
                            "batch_size": config.batch_size,
                            "embedding_dim": LATENT_DIM,
                            "max_epochs": MAX_EPOCHS,
                            "best_epoch": fit.best_epoch,
                            "best_valid_hits20": fit.best_valid_hits20,
                            "checkpoint": fit.checkpoint.resolve(),
                        },
                    )
                    file.flush()
    return trial_csv


def _best_trials(trial_csv: Path) -> dict[tuple[str, str], dict[str, str]]:
    """Require a complete search before using validation results to choose configs."""
    best: dict[tuple[str, str], dict[str, str]] = {}
    trials_by_setting: dict[tuple[str, str], list[dict[str, str]]] = {}
    with trial_csv.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = (row["model"], row["input_mode"])
            trials_by_setting.setdefault(key, []).append(row)
            if key not in best or float(row["best_valid_hits20"]) > float(
                best[key]["best_valid_hits20"]
            ):
                best[key] = row
    expected = {(model, mode) for model in MODEL_NAMES for mode in INPUT_MODES}
    if set(trials_by_setting) != expected:
        missing = sorted(expected - set(trials_by_setting))
        raise ValueError(f"Trial results are missing model/input settings: {missing}.")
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
    benchmark: OGBDDIData,
    train_adj_t: torch.Tensor,
    features: torch.Tensor,
    evaluator: Evaluator,
    device: torch.device,
    seeds: list[int],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Retrain each selected config on several seeds, then test once per seed."""
    selected_trials = _best_trials(trial_csv)
    final_csv = output_dir / "final_results.csv"
    summary_csv = output_dir / "final_summary.csv"
    final_csv.parent.mkdir(parents=True, exist_ok=True)
    grouped_results: dict[tuple[str, str], list[dict[str, object]]] = {}

    with final_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FINAL_FIELDS)
        writer.writeheader()
        for _, row in sorted(selected_trials.items()):
            model_name = _as_model_name(row["model"])
            input_mode = _as_input_mode(row["input_mode"])
            config = TrialConfig(
                dropout=float(row["dropout"]),
                learning_rate=float(row["learning_rate"]),
                batch_size=int(row["batch_size"]),
            )
            for seed in seeds:
                checkpoint = (
                    output_dir
                    / "final_checkpoints"
                    / f"{model_name}_{input_mode}_seed{seed}.pt"
                )
                fit = fit_trial(
                    model_name=model_name,
                    input_mode=input_mode,
                    config=config,
                    benchmark=benchmark,
                    train_adj_t=train_adj_t,
                    features=features,
                    evaluator=evaluator,
                    device=device,
                    seed=seed,
                    checkpoint=checkpoint,
                )
                model = build_model(
                    model_name=model_name,
                    num_nodes=benchmark.num_nodes,
                    feature_dim=features.size(1),
                    input_mode=input_mode,
                    dropout=config.dropout,
                ).to(device)
                state = torch.load(fit.checkpoint, map_location=device, weights_only=True)
                model.load_state_dict(state["model_state_dict"])
                node_features = _model_features(input_mode, features.to(device))
                test_hits20 = evaluate_hits20(
                    model,
                    train_adj_t,
                    benchmark.test_edges,
                    benchmark.test_negatives,
                    node_features,
                    evaluator,
                    device,
                )
                result = {
                    "model": model_name,
                    "input_mode": input_mode,
                    "trial": row["trial"],
                    "seed": seed,
                    "dropout": config.dropout,
                    "learning_rate": config.learning_rate,
                    "batch_size": config.batch_size,
                    "best_epoch": fit.best_epoch,
                    "valid_hits20": fit.best_valid_hits20,
                    "test_hits20": test_hits20,
                    "checkpoint": fit.checkpoint.resolve(),
                }
                writer.writerow(result)
                file.flush()
                grouped_results.setdefault((model_name, input_mode), []).append(result)
                print(
                    f"Final {model_name}/{input_mode} seed={seed}: "
                    f"valid_hits@20={fit.best_valid_hits20:.4f} "
                    f"test_hits@20={test_hits20:.4f}",
                    flush=True,
                )

    with summary_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for (model_name, input_mode), results in sorted(grouped_results.items()):
            valid_scores = [float(row["valid_hits20"]) for row in results]
            test_scores = [float(row["test_hits20"]) for row in results]
            writer.writerow(
                {
                    "model": model_name,
                    "input_mode": input_mode,
                    "seeds": ",".join(str(seed) for seed in seeds),
                    "mean_valid_hits20": fmean(valid_scores),
                    "std_valid_hits20": stdev(valid_scores),
                    "mean_test_hits20": fmean(test_scores),
                    "std_test_hits20": stdev(test_scores),
                }
            )
    return final_csv, summary_csv


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Random-search GCN and GraphSAGE models on official ogbl-ddi."
    )
    parser.add_argument("--phase", choices=("search", "final"), default="search")
    parser.add_argument("--seed", type=int, default=42, help="Search/training seed.")
    parser.add_argument(
        "--final-seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Seeds used by --phase final (3 to 5 recommended).",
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
        help="Required for --phase final: path to the completed trials.csv.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        help="Path for a copy of terminal output (defaults to a timestamped log).",
    )
    return parser.parse_args()


def _run(args: argparse.Namespace, search_run_dir: Path) -> None:
    if args.phase == "final" and args.trials_csv is None:
        raise SystemExit("--trials-csv is required for --phase final.")
    if args.phase == "final" and not 3 <= len(args.final_seeds) <= 5:
        raise SystemExit("--final-seeds must contain 3 to 5 seeds.")

    # Load the split and features once so every trial sees identical candidates.
    benchmark = load_ogb_ddi(args.dataset_root)
    features, feature_stats = load_morgan_features(
        args.feature_csv, benchmark.num_nodes
    )
    print(
        f"Loaded {benchmark.num_nodes} nodes; Morgan fingerprints: "
        f"{feature_stats.smiles_available} available, "
        f"{feature_stats.smiles_missing} missing, "
        f"{feature_stats.smiles_invalid} invalid.",
        flush=True,
    )
    print(
        f"Official split: {benchmark.train_edges.size(0)} train positives, "
        f"{benchmark.valid_edges.size(0)} validation positives/"
        f"{benchmark.valid_negatives.size(0)} negatives, "
        f"{benchmark.test_edges.size(0)} test positives/"
        f"{benchmark.test_negatives.size(0)} negatives.",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    # Keep one sparse CSR adjacency on the selected device across all trials;
    # sparse-dense multiplication avoids materializing one vector per edge.
    train_adj_t = make_sparse_adjacency(
        benchmark.train_edge_index,
        benchmark.num_nodes,
        device,
    )
    evaluator = Evaluator(name="ogbl-ddi")

    if args.phase == "search":
        # Search never reads test scores; the separate final phase does that later.
        results = run_search(
            benchmark,
            train_adj_t,
            features,
            evaluator,
            device,
            args.seed,
            search_run_dir,
        )
        print(f"Search results: {results.resolve()}", flush=True)
    else:
        if args.trials_csv is None:
            raise RuntimeError("Final evaluation requires a trials CSV.")
        final_results, summary_results = run_final_evaluation(
            args.trials_csv,
            benchmark,
            train_adj_t,
            features,
            evaluator,
            device,
            args.final_seeds,
            args.output_dir,
        )
        print(f"Final results: {final_results.resolve()}", flush=True)
        print(f"Final summary: {summary_results.resolve()}", flush=True)


def main() -> None:
    args = _parse_args()
    started_at = datetime.now()
    search_run_dir = args.output_dir / started_at.strftime(
        f"search_seed{args.seed}_%Y%m%d_%H%M%S"
    )
    if args.log_file is not None:
        log_path = args.log_file
    elif args.phase == "search":
        log_path = search_run_dir / "run.log"
    else:
        log_path = args.output_dir / "logs" / started_at.strftime(
            f"final_seed{args.seed}_%Y%m%d_%H%M%S.log"
        )

    with _tee_output(log_path):
        print(f"Saving terminal output to: {log_path.resolve()}", flush=True)
        _run(args, search_run_dir)


if __name__ == "__main__":
    main()
