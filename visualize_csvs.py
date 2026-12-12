"""Plot hyperparameter-search results from ``Runs/*/trials.csv`` files."""

from __future__ import annotations

import argparse
import csv
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from visualize_logs import EpochScore, Trial, plot_hyperparameters


REQUIRED_COLUMNS = {
    "split",
    "model",
    "input_mode",
    "trial",
    "dropout",
    "learning_rate",
    "batch_size",
    "best_epoch",
    "best_valid_hits20",
}


def load_trials(csv_path: Path) -> list[Trial]:
    """Load trial settings and their best validation scores from a CSV."""
    trials: list[Trial] = []

    with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        columns = set(reader.fieldnames or ())
        missing_columns = REQUIRED_COLUMNS - columns
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{csv_path} is missing required columns: {missing}")

        for line_number, row in enumerate(reader, start=2):
            try:
                split = (row["split"] or "").strip()
                model = (row["model"] or "").strip().lower()
                input_mode = (row["input_mode"] or "").strip().lower()
                if not split or not model or not input_mode:
                    raise ValueError("split, model, and input_mode must not be empty")
                group = f"{split}/{model}/{input_mode}"
                group = f"{split}/{model}/{input_mode}"
                trials.append(
                    Trial(
                        group=group,
                        model=model,
                        input_mode=input_mode,
                        order=int(row["trial"]),
                        dropout=float(row["dropout"]),
                        learning_rate=float(row["learning_rate"]),
                        batch_size=int(float(row["batch_size"])),
                        scores=[
                            EpochScore(
                                epoch=int(row["best_epoch"]),
                                hits20=float(row["best_valid_hits20"]),
                            )
                        ],
                    )
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid trial at {csv_path}:{line_number}: {error}"
                ) from error

    if not trials:
        warnings.warn(f"No trials found in {csv_path}", stacklevel=2)
    return trials


def plot_best_scores_by_epoch(
    trials: list[Trial], csv_path: Path, output_path: Path
) -> None:
    """Plot mean per-trial best Hits@20 grouped by setting and best epoch."""
    groups = list(dict.fromkeys(trial.group for trial in trials))
    color_map = plt.get_cmap("tab20")
    colors = {group: color_map(index % 20) for index, group in enumerate(groups)}
    scores_by_group: dict[str, dict[int, list[float]]] = {
        group: defaultdict(list) for group in groups
    }

    for trial in trials:
        for score in trial.scores:
            scores_by_group[trial.group][score.epoch].append(score.hits20)

    figure, axis = plt.subplots(figsize=(12, 7), constrained_layout=True)
    for group in groups:
        scores_by_epoch = scores_by_group[group]
        epochs = sorted(scores_by_epoch)
        if not epochs:
            continue
        axis.plot(
            epochs,
            [fmean(scores_by_epoch[epoch]) for epoch in epochs],
            color=colors[group],
            marker="o",
            linewidth=2,
        )

    handles = [Line2D([0], [0], color=colors[group], label=group) for group in groups]
    if handles:
        axis.legend(handles=handles, title="Model / input setting")
    axis.set_title(
        f"Mean best validation Hits@20 by best epoch: {csv_path.parent.name}"
    )
    axis.set_xlabel("Best epoch")
    axis.set_ylabel("Mean best validation Hits@20")
    axis.grid(alpha=0.25)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def visualize_runs(runs_dir: Path, output_dir: Path) -> int:
    """Create two PNG graphs for every trials.csv found recursively."""
    csv_paths = sorted(runs_dir.rglob("trials.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No trials.csv files found under {runs_dir}")

    plots_created = 0
    for csv_path in csv_paths:
        try:
            trials = load_trials(csv_path)
        except ValueError as error:
            warnings.warn(f"Skipping {csv_path}: {error}", stacklevel=2)
            continue
        if not trials:
            continue

        output_stem = csv_path.parent.name
        hyperparameter_plot = output_dir / f"{output_stem}_hyperparameters.png"
        best_scores_plot = output_dir / f"{output_stem}_best_scores_by_epoch.png"
        plot_hyperparameters(trials, csv_path, hyperparameter_plot)
        plot_best_scores_by_epoch(trials, csv_path, best_scores_plot)
        plots_created += 2
        print(f"{csv_path}: parsed {len(trials)} trials")
        print(f"  Wrote {hyperparameter_plot}")
        print(f"  Wrote {best_scores_plot}")

    if plots_created == 0:
        raise ValueError(f"No usable trials found in CSV files under {runs_dir}")
    return plots_created


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Plot hyperparameter search results from Runs/*/trials.csv."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=project_dir / "Runs",
        help="Directory containing run subdirectories (default: Runs).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "Runs" / "plots",
        help="Directory for generated PNG graphs (default: Runs/plots).",
    )
    args = parser.parse_args()
    count = visualize_runs(args.runs_dir, args.output_dir)
    print(f"Created {count} plots in {args.output_dir}")


if __name__ == "__main__":
    main()
