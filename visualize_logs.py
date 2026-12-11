"""Plot run logs and validation/test score CSVs under ``part2/runs``."""

from __future__ import annotations

import argparse
import csv
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
MODEL = r"gcn|sage(?:-mean|-pool|-lstm)?"
TRIAL_HEADER = re.compile(
    r"^\s*(?:Trial\s+(\d+)(?:/\d+)?\s*:\s*|Run\s+)(.*?)\s*$"
)
SETTING = re.compile(
    r"(?:(?P<split>[^/\s]+)/)?"
    rf"(?P<model>{MODEL})/(?P<input_mode>embeddings|features|both)\b",
    re.IGNORECASE,
)
HYPERPARAMETERS = {
    name: re.compile(rf"\b{name}\s*=\s*({NUMBER})", re.IGNORECASE)
    for name in ("dropout", "learning_rate", "batch_size")
}
EPOCH = re.compile(
    rf"\b(?P<model>{MODEL})/(?P<input_mode>embeddings|features|both)"
    r"\s+epoch\s+(?P<epoch>\d+)\b",
    re.IGNORECASE,
)
VALID_HITS20 = re.compile(
    rf"\bvalid_hits(?:@|_)?20\s*=\s*({NUMBER})", re.IGNORECASE
)


@dataclass
class EpochScore:
    epoch: int
    hits20: float


@dataclass
class Trial:
    group: str
    model: str
    input_mode: str
    order: int
    dropout: float
    learning_rate: float
    batch_size: int
    scores: list[EpochScore] = field(default_factory=list)

    @property
    def best_hits20(self) -> float | None:
        if not self.scores:
            return None
        return max(score.hits20 for score in self.scores)


def parse_log(log_path: Path) -> list[Trial]:
    """Parse trial settings and validation scores from one run log."""
    trials: list[Trial] = []
    current: Trial | None = None
    group_counts: dict[str, int] = {}

    with log_path.open(encoding="utf-8", errors="replace") as log_file:
        for line_number, line in enumerate(log_file, start=1):
            header = TRIAL_HEADER.match(line)
            if header:
                details = header.group(2)
                setting = SETTING.search(details)
                dropout = HYPERPARAMETERS["dropout"].search(details)
                learning_rate = HYPERPARAMETERS["learning_rate"].search(details)
                batch_size = HYPERPARAMETERS["batch_size"].search(details)
                if (
                    setting is None
                    or dropout is None
                    or learning_rate is None
                    or batch_size is None
                ):
                    warnings.warn(
                        f"Skipping unrecognized trial header at "
                        f"{log_path}:{line_number}: {line.strip()}",
                        stacklevel=2,
                    )
                    current = None
                    continue

                split = setting.group("split")
                model = setting.group("model").lower()
                input_mode = setting.group("input_mode").lower()
                group = "/".join(part for part in (split, model, input_mode) if part)
                order = group_counts.get(group, 0) + 1
                group_counts[group] = order
                current = Trial(
                    group=group,
                    model=model,
                    input_mode=input_mode,
                    order=order,
                    dropout=float(dropout.group(1)),
                    learning_rate=float(learning_rate.group(1)),
                    batch_size=int(float(batch_size.group(1))),
                )
                trials.append(current)
                continue

            if current is None:
                continue
            epoch_match = EPOCH.search(line)
            score_match = VALID_HITS20.search(line)
            if (
                epoch_match is not None
                and score_match is not None
                and epoch_match.group("model").lower() == current.model
                and epoch_match.group("input_mode").lower() == current.input_mode
            ):
                current.scores.append(
                    EpochScore(
                        epoch=int(epoch_match.group("epoch")),
                        hits20=float(score_match.group(1)),
                    )
                )

    return trials


def plot_scores_by_hyperparameter(
    scores_path: Path, output_dir: Path
) -> int:
    """Write one three-axis plot for each valid/test metric in a scores CSV."""
    required_columns = {
        "model",
        "input_mode",
        "dropout",
        "learning_rate",
        "batch_size",
    }
    with scores_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        columns = list(reader.fieldnames or ())
        missing_columns = required_columns - set(columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{scores_path} is missing required columns: {missing}")
        metric_columns = [
            column
            for column in columns
            if column.startswith(("valid_", "test_"))
            and column not in {"test_hits20", "test_hits50"}
        ]
        if not metric_columns:
            raise ValueError(f"{scores_path} has no validation/test metric columns.")
        rows = list(reader)

    if not rows:
        raise ValueError(f"{scores_path} contains no score rows.")

    parsed_rows: list[dict[str, object]] = []
    for line_number, row in enumerate(rows, start=2):
        try:
            model = (row["model"] or "").strip().lower()
            input_mode = (row["input_mode"] or "").strip().lower()
            if not model or not input_mode:
                raise ValueError("model and input_mode must not be empty")
            parsed_row: dict[str, object] = {
                "model": model,
                "input_mode": input_mode,
                "dropout": float(row["dropout"]),
                "learning_rate": float(row["learning_rate"]),
                "batch_size": float(row["batch_size"]),
            }
            parsed_row.update(
                {metric: float(row[metric]) for metric in metric_columns}
            )
            parsed_rows.append(parsed_row)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid score row at {scores_path}:{line_number}: {error}"
            ) from error

    model_names = list(dict.fromkeys(str(row["model"]) for row in parsed_rows))
    color_map = plt.get_cmap("tab20")
    model_colors = {
        model: color_map(index % 20) for index, model in enumerate(model_names)
    }
    input_markers = {"embeddings": "o", "features": "s", "both": "^"}
    hyperparameters = (
        ("dropout", "Dropout"),
        ("learning_rate", "Learning rate"),
        ("batch_size", "Batch size"),
    )
    group_rows = {
        f"{row['model']}/{row['input_mode']}": row for row in parsed_rows
    }
    legend_handles = [
        Line2D(
            [],
            [],
            color=model_colors[str(row["model"])],
            marker=input_markers.get(str(row["input_mode"]), "D"),
            linestyle="None",
            label=group,
        )
        for group, row in group_rows.items()
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    for metric in metric_columns:
        phase, metric_name = metric.split("_", maxsplit=1)
        metric_label = f"{phase.title()} {metric_name.replace('_', ' ').title()}"
        figure, axes = plt.subplots(
            1, len(hyperparameters), figsize=(18, 5), constrained_layout=True
        )
        figure.suptitle(f"{metric_label} by hyperparameter: {scores_path.parent.name}")

        for axis, (attribute, label) in zip(axes, hyperparameters):
            for row in parsed_rows:
                axis.scatter(
                    [float(row[attribute])],
                    [float(row[metric])],
                    color=model_colors[str(row["model"])],
                    marker=input_markers.get(str(row["input_mode"]), "D"),
                    s=65,
                )
            axis.set_title(f"{metric_label} vs {label.lower()}")
            axis.set_xlabel(label)
            axis.set_ylabel(metric_label)
            axis.set_ylim(0, 1.05)
            axis.grid(alpha=0.25)
            if attribute == "learning_rate":
                axis.set_xscale("log")
            elif attribute == "batch_size":
                axis.set_xscale("log", base=2)

        figure.legend(
            handles=legend_handles,
            loc="outside lower center",
            ncol=min(4, len(legend_handles)),
            title="Model / input setting",
        )
        output_path = output_dir / (
            f"{scores_path.parent.name}_{metric}_by_hyperparameter.png"
        )
        figure.savefig(output_path, dpi=160)
        plt.close(figure)

    return len(metric_columns)


def plot_hyperparameters(trials: list[Trial], log_path: Path, output_path: Path) -> None:
    """Plot trial-to-trial settings and their association with best validation score."""
    color_map = plt.get_cmap("tab20")
    colors = {
        group: color_map(index % 20)
        for index, group in enumerate(dict.fromkeys(trial.group for trial in trials))
    }
    parameters = (
        ("dropout", "Dropout"),
        ("learning_rate", "Learning rate"),
        ("batch_size", "Batch size"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    figure.suptitle(f"Hyperparameter search: {log_path.parent.name}")

    groups: dict[str, list[Trial]] = {}
    for trial in trials:
        groups.setdefault(trial.group, []).append(trial)

    for column, (attribute, label) in enumerate(parameters):
        tuning_axis = axes[0, column]
        score_axis = axes[1, column]
        for group, group_trials in groups.items():
            ordered = sorted(group_trials, key=lambda trial: trial.order)
            x_values = [trial.order for trial in ordered]
            values = [getattr(trial, attribute) for trial in ordered]
            color = colors[group]
            tuning_axis.plot(
                x_values, values, marker="o", color=color, label=group
            )

            scored_trials = [
                trial for trial in ordered if trial.best_hits20 is not None
            ]
            if scored_trials:
                score_axis.scatter(
                    [getattr(trial, attribute) for trial in scored_trials],
                    [trial.best_hits20 for trial in scored_trials],
                    color=color,
                    label=group,
                    alpha=0.8,
                )

        tuning_axis.set_title(f"{label} over trials")
        tuning_axis.set_xlabel("Trial order within setting")
        tuning_axis.set_ylabel(label)
        tuning_axis.grid(alpha=0.25)
        if attribute == "learning_rate":
            tuning_axis.set_yscale("log")
        if attribute == "batch_size":
            tuning_axis.set_yscale("log", base=2)

        score_axis.set_title(f"Best validation Hits@20 vs {label.lower()}")
        score_axis.set_xlabel(label)
        score_axis.set_ylabel("Best validation Hits@20")
        score_axis.grid(alpha=0.25)
        if attribute == "learning_rate":
            score_axis.set_xscale("log")
        if attribute == "batch_size":
            score_axis.set_xscale("log", base=2)

    handles = [
        Line2D([0], [0], color=color, marker="o", label=group)
        for group, color in colors.items()
    ]
    if handles:
        figure.legend(
            handles=handles,
            loc="outside lower center",
            ncol=min(4, len(handles)),
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_learning_curves(
    trials: list[Trial], log_path: Path, output_path: Path
) -> None:
    """Plot the mean validation Hits@20 per setting across its trials."""
    groups = list(dict.fromkeys(trial.group for trial in trials))
    color_map = plt.get_cmap("tab20")
    colors = {group: color_map(index % 20) for index, group in enumerate(groups)}
    scores_by_group: dict[str, dict[int, list[float]]] = {
        group: {} for group in groups
    }
    for trial in trials:
        for score in trial.scores:
            scores_by_group[trial.group].setdefault(score.epoch, []).append(
                score.hits20
            )

    figure, axis = plt.subplots(figsize=(12, 7), constrained_layout=True)
    for group in groups:
        scores_by_epoch = scores_by_group[group]
        if not scores_by_epoch:
            continue
        epochs = sorted(scores_by_epoch)
        axis.plot(
            epochs,
            [fmean(scores_by_epoch[epoch]) for epoch in epochs],
            color=colors[group],
            linewidth=2,
        )

    handles = [Line2D([0], [0], color=colors[group], label=group) for group in groups]
    if handles:
        axis.legend(handles=handles, title="Model / input setting")
    axis.set_title(f"Validation learning curves: {log_path.parent.name}")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Validation Hits@20")
    axis.grid(alpha=0.25)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def visualize_runs(runs_dir: Path, output_dir: Path) -> int:
    """Plot recognized run logs and metric/hyperparameter graphs from scores CSVs."""
    log_paths = sorted(runs_dir.rglob("run.log"))
    scores_paths = sorted(runs_dir.rglob("scores.csv"))
    if not log_paths and not scores_paths:
        raise FileNotFoundError(
            f"No run.log or scores.csv files found under {runs_dir}"
        )

    plots_created = 0
    for log_path in log_paths:
        trials = parse_log(log_path)
        if not trials:
            warnings.warn(f"No recognized trials found in {log_path}", stacklevel=2)
            continue

        output_stem = log_path.parent.name
        hyperparameter_plot = output_dir / f"{output_stem}_hyperparameters.png"
        learning_curve_plot = output_dir / f"{output_stem}_learning_curves.png"
        plot_hyperparameters(trials, log_path, hyperparameter_plot)
        plot_learning_curves(trials, log_path, learning_curve_plot)
        plots_created += 2
        scored = sum(trial.best_hits20 is not None for trial in trials)
        print(
            f"{log_path}: parsed {len(trials)} trials "
            f"({scored} with validation scores)"
        )
        print(f"  Wrote {hyperparameter_plot}")
        print(f"  Wrote {learning_curve_plot}")

    for scores_path in scores_paths:
        try:
            count = plot_scores_by_hyperparameter(scores_path, output_dir)
        except ValueError as error:
            warnings.warn(f"Skipping {scores_path}: {error}", stacklevel=2)
            continue
        plots_created += count
        print(f"{scores_path}: wrote {count} metric/hyperparameter graphs")

    if plots_created == 0:
        raise ValueError(f"No usable trials found in run logs under {runs_dir}")
    return plots_created


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Plot run logs and metric/hyperparameter graphs from scores.csv files."
        )
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=project_dir / "part2" / "runs",
        help="Directory containing one subdirectory per run (default: part2/runs).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "part2" / "runs" / "plots",
        help="Directory for generated PNG graphs (default: part2/runs/plots).",
    )
    args = parser.parse_args()
    count = visualize_runs(args.runs_dir, args.output_dir)
    print(f"Created {count} plots in {args.output_dir}")


if __name__ == "__main__":
    main()