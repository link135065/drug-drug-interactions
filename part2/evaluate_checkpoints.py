"""Add diagnostic test metrics for saved search checkpoints to their CSVs."""

from __future__ import annotations

import argparse
import csv
import os
import re
import stat
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from ogb.linkproppred import Evaluator

from part2.data import (
    DDISplit,
    PROJECT_ROOT,
    load_ogb_ddi,
    make_random_split,
    make_sparse_adjacency,
)
from part2.features import load_morgan_features, load_target_protein_indices
from part2.hyperparameter_search import evaluate_hits, message_passing_graph
from part2.models import InputMode, build_model


TEST_FIELDS = (
    "test_hits20",
    "test_hits50",
    "test_roc_auc",
    "valid_test_gap_hits20",
)
ModelName = Literal["gcn", "sage", "sage-mean", "sage-pool", "sage-lstm"]


def _as_model_name(value: str) -> ModelName:
    if value in ("gcn", "sage", "sage-mean", "sage-pool", "sage-lstm"):
        return value
    raise ValueError(f"Unknown model name {value!r}.")


def _as_input_mode(value: str) -> InputMode:
    if value == "embeddings":
        return "embeddings"
    if value == "features":
        return "features"
    if value == "both":
        return "both"
    raise ValueError(f"Unknown input mode {value!r}.")


@dataclass
class RunCsv:
    path: Path
    fields: list[str]
    rows: list[dict[str, str]]
    pending_indices: list[int]
    checkpoint_paths: dict[int, Path]


class CheckpointEvaluator:
    def __init__(
        self,
        dataset_root: Path,
        feature_csv: Path,
        device: torch.device,
    ) -> None:
        benchmark = load_ogb_ddi(dataset_root)
        self.device = device
        self.features, _ = load_morgan_features(feature_csv, benchmark.num_nodes)
        self.target_indices, self.target_vocab, _ = load_target_protein_indices(
            feature_csv, benchmark.num_nodes
        )
        self.features = self.features.to(device)
        self.target_indices = self.target_indices.to(device)
        self.evaluator = Evaluator(name="ogbl-ddi")
        self.splits: dict[tuple[str, int | None], DDISplit] = {
            ("benchmark", None): benchmark,
        }
        self.adjacencies: dict[tuple[str, int | None], torch.Tensor] = {}

    def evaluate(
        self,
        row: dict[str, str],
        state: dict[str, object],
        run_dir: Path,
    ) -> tuple[float, float, float]:
        model_name = _as_model_name(
            str(state.get("model") or row.get("model", ""))
        )
        input_mode = _as_input_mode(
            str(state.get("input_mode") or row.get("input_mode", ""))
        )
        if row.get("model") and row["model"] != model_name:
            raise ValueError("CSV model does not match checkpoint metadata.")
        if row.get("input_mode") and row["input_mode"] != input_mode:
            raise ValueError("CSV input_mode does not match checkpoint metadata.")

        split_name, split_seed = _split_details(row, state, run_dir)
        split_key = (split_name, split_seed)
        if split_key not in self.splits:
            if split_name != "random" or split_seed is None:
                raise ValueError(
                    f"Cannot reconstruct split {split_name!r} with seed "
                    f"{split_seed!r} for {run_dir}."
                )
            benchmark = self.splits[("benchmark", None)]
            self.splits[split_key] = make_random_split(benchmark, split_seed)
        split = self.splits[split_key]

        if split_key not in self.adjacencies:
            self.adjacencies[split_key] = make_sparse_adjacency(
                split.train_edge_index,
                split.num_nodes,
                self.device,
            )

        target_embedding_dim = int(
            state.get("target_embedding_dim", row.get("target_embedding_dim") or 0)
        )
        target_vocab = state.get("target_protein_vocab")
        uses_target_ids = (
            input_mode != "embeddings" and target_embedding_dim > 0
        )
        if uses_target_ids:
            if not isinstance(target_vocab, dict) or not target_vocab:
                raise ValueError(
                    "Checkpoint has a target embedding dimension but no vocabulary."
                )
            if target_vocab != self.target_vocab:
                raise ValueError(
                    "Checkpoint target vocabulary does not match the current "
                    "feature CSV; refusing to score mismatched embedding rows."
                )
            target_indices: torch.Tensor | None = self.target_indices
            num_target_proteins = len(target_vocab)
        else:
            target_indices = None
            num_target_proteins = 0

        model = build_model(
            model_name=model_name,
            num_nodes=split.num_nodes,
            feature_dim=self.features.size(1),
            input_mode=input_mode,
            dropout=float(state.get("dropout", row["dropout"])),
            num_target_proteins=num_target_proteins,
            target_embedding_dim=max(target_embedding_dim, 1),
        ).to(self.device)
        model.load_state_dict(state["model_state_dict"])
        node_features = None if input_mode == "embeddings" else self.features
        scores = evaluate_hits(
            model,
            message_passing_graph(
                model_name,
                split,
                self.adjacencies[split_key],
                self.device,
            ),
            split.test_edges,
            split.test_negatives,
            node_features,
            target_indices,
            self.evaluator,
            self.device,
        )
        return scores.ogb_hits20, scores.hits_at_50, scores.roc_auc


def _resolve_checkpoint(value: str, run_dir: Path) -> Path:
    checkpoint = Path(value).expanduser()
    candidates = (
        (checkpoint,)
        if checkpoint.is_absolute()
        else (run_dir / checkpoint, PROJECT_ROOT / checkpoint)
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def _read_run_csv(path: Path, overwrite: bool) -> RunCsv | None:
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no CSV header.")
        fields = list(reader.fieldnames)
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} contains no trial rows.")
    for field in ("model", "input_mode", "checkpoint", "best_valid_hits20"):
        if field not in fields:
            raise ValueError(f"{path} is missing required column {field!r}.")

    pending_indices = [
        index
        for index, row in enumerate(rows)
        if overwrite
        or not row.get("test_hits20")
        or not row.get("test_hits50")
        or not row.get("test_roc_auc")
    ]
    if not pending_indices:
        print(f"Already scored, skipping {path}.", flush=True)
        return None

    checkpoint_paths: dict[int, Path] = {}
    for index in pending_indices:
        value = rows[index].get("checkpoint", "").strip()
        if not value:
            raise ValueError(f"{path} row {index + 2} has no checkpoint path.")
        checkpoint = _resolve_checkpoint(value, path.parent)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"{path} row {index + 2} references missing checkpoint "
                f"{checkpoint}; this run was not modified."
            )
        checkpoint_paths[index] = checkpoint
    return RunCsv(path, fields, rows, pending_indices, checkpoint_paths)


def _split_details(
    row: dict[str, str],
    state: dict[str, object],
    run_dir: Path,
) -> tuple[str, int | None]:
    split_name = str(state.get("split") or row.get("split") or "").strip().lower()
    split_seed_value = state.get("split_seed") or row.get("split_seed")
    split_seed = int(split_seed_value) if split_seed_value not in (None, "") else None

    if not split_name:
        log_path = run_dir / "run.log"
        log_text = log_path.read_text(encoding="utf-8").lower() if log_path.is_file() else ""
        if "official split:" in log_text or "benchmark split" in log_text:
            split_name = "benchmark"
        else:
            random_match = re.search(r"random split(?:\s+seed=(\d+))?", log_text)
            if random_match is None:
                raise ValueError(
                    f"{run_dir} has no split metadata in its CSV/checkpoint or log."
                )
            split_name = "random"
            if split_seed is None and random_match.group(1):
                split_seed = int(random_match.group(1))

    if split_name == "benchmark":
        return split_name, None
    if split_name == "random" and split_seed is not None:
        return split_name, split_seed
    raise ValueError(
        f"Invalid split metadata in {run_dir}: {split_name!r}, {split_seed!r}."
    )


def _write_run_csv(run: RunCsv) -> None:
    fieldnames = run.fields + [field for field in TEST_FIELDS if field not in run.fields]
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            newline="",
            encoding="utf-8",
            dir=run.path.parent,
            prefix=f".{run.path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temp_path = Path(file.name)
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(run.rows)
        os.chmod(temp_path, stat.S_IMODE(run.path.stat().st_mode))
        os.replace(temp_path, run.path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _find_csvs(runs_root: Path, run_dirs: list[Path]) -> list[Path]:
    if run_dirs:
        csv_paths = [
            path / "trials.csv" if path.is_dir() else path
            for path in run_dirs
        ]
    else:
        csv_paths = sorted(runs_root.glob("search_*/trials.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No search trials.csv files found under {runs_root}.")
    return list(dict.fromkeys(path.resolve() for path in csv_paths))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate every saved search checkpoint on its held-out test split "
            "and add diagnostic metrics to each trials.csv."
        )
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=PROJECT_ROOT / "part2" / "runs",
        help="Search-run root; all search_*/trials.csv files are processed by default.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        action="append",
        default=[],
        help="Process this run directory or trials.csv instead of discovering all runs.",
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
        help="Node-ID-aligned feature CSV used to create the checkpoints.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Evaluation device.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute scores even if test metrics are already present.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")
    device = torch.device(
        "cuda"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    print(
        "WARNING: test scores for every trial are diagnostics only; do not use "
        "them to select models or tune hyperparameters.",
        file=sys.stderr,
        flush=True,
    )

    failures: list[str] = []
    runs: list[RunCsv] = []
    for csv_path in _find_csvs(args.runs_root, args.run_dir):
        try:
            run = _read_run_csv(csv_path, args.overwrite)
        except (OSError, ValueError) as error:
            failures.append(str(error))
            print(f"Could not prepare {csv_path}: {error}", file=sys.stderr, flush=True)
            continue
        if run is not None:
            runs.append(run)

    if not runs:
        return 1 if failures else 0

    tester = CheckpointEvaluator(args.dataset_root, args.feature_csv, device)
    for run in runs:
        try:
            for index in run.pending_indices:
                checkpoint = run.checkpoint_paths[index]
                state = torch.load(checkpoint, map_location=device, weights_only=True)
                hits20, hits50, roc_auc = tester.evaluate(
                    run.rows[index],
                    state,
                    run.path.parent,
                )
                valid_hits20 = float(run.rows[index]["best_valid_hits20"])
                run.rows[index]["test_hits20"] = f"{hits20:.6f}"
                run.rows[index]["test_hits50"] = f"{hits50:.6f}"
                run.rows[index]["test_roc_auc"] = f"{roc_auc:.6f}"
                run.rows[index]["valid_test_gap_hits20"] = (
                    f"{valid_hits20 - hits20:.6f}"
                )
                print(
                    f"{run.path.parent.name} row {index + 2}: "
                    f"test_hits@20={hits20:.4f} test_hits@50={hits50:.4f} "
                    f"test_roc_auc={roc_auc:.4f}",
                    flush=True,
                )
                del state
            _write_run_csv(run)
            print(
                f"Updated {run.path} with {len(run.pending_indices)} test evaluations.",
                flush=True,
            )
        except (OSError, KeyError, RuntimeError, ValueError) as error:
            message = f"{run.path} was not updated: {error}"
            failures.append(message)
            print(message, file=sys.stderr, flush=True)

    if failures:
        print(
            f"Finished with {len(failures)} run error(s); see messages above.",
            file=sys.stderr,
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
