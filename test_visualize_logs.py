import csv
import tempfile
import unittest
from pathlib import Path

from visualize_logs import parse_log, plot_scores_by_hyperparameter, visualize_runs


class VisualizeLogsTests(unittest.TestCase):
    def test_parse_log_recognizes_run_headers_and_sage_pool(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "run.log"
            log_path.write_text(
                "Run benchmark/sage-pool/features seed=42 dropout=0.25 "
                "learning_rate=0.001 batch_size=16384\n"
                "sage-pool/features epoch 001 loss=0.9 "
                "valid_hits@20=0.2 epoch_time=1.0s\n",
                encoding="utf-8",
            )

            trials = parse_log(log_path)

        self.assertEqual(len(trials), 1)
        self.assertEqual(trials[0].model, "sage-pool")
        self.assertEqual(trials[0].best_hits20, 0.2)

    def test_plots_each_validation_and_test_metric_against_hyperparameters(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "run_seed42"
            run_dir.mkdir()
            scores_path = run_dir / "scores.csv"
            columns = (
                "model",
                "input_mode",
                "dropout",
                "learning_rate",
                "batch_size",
                "valid_hits_at_20",
                "test_roc_auc",
            )
            with scores_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=columns)
                writer.writeheader()
                writer.writerows(
                    (
                        {
                            "model": "gcn",
                            "input_mode": "embeddings",
                            "dropout": 0.2,
                            "learning_rate": 0.001,
                            "batch_size": 16384,
                            "valid_hits_at_20": 0.4,
                            "test_roc_auc": 0.8,
                        },
                        {
                            "model": "sage-pool",
                            "input_mode": "features",
                            "dropout": 0.5,
                            "learning_rate": 0.0005,
                            "batch_size": 32768,
                            "valid_hits_at_20": 0.6,
                            "test_roc_auc": 0.9,
                        },
                    )
                )

            output_dir = Path(temp_dir) / "plots"
            plot_count = plot_scores_by_hyperparameter(scores_path, output_dir)

            self.assertEqual(plot_count, 2)
            for metric in ("valid_hits_at_20", "test_roc_auc"):
                image = output_dir / (
                    f"{run_dir.name}_{metric}_by_hyperparameter.png"
                )
                self.assertTrue(image.is_file())
                self.assertGreater(image.stat().st_size, 0)

    def test_visualize_runs_skips_scores_csv_with_missing_columns(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_dir = Path(temp_dir) / "runs"
            output_dir = Path(temp_dir) / "plots"
            bad_path = runs_dir / "bad" / "scores.csv"
            good_path = runs_dir / "good" / "scores.csv"
            bad_path.parent.mkdir(parents=True)
            good_path.parent.mkdir(parents=True)
            bad_path.write_text("model,input_mode\n", encoding="utf-8")
            with good_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=(
                        "model",
                        "input_mode",
                        "dropout",
                        "learning_rate",
                        "batch_size",
                        "valid_hits20",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "model": "sage",
                        "input_mode": "features",
                        "dropout": 0.2,
                        "learning_rate": 0.001,
                        "batch_size": 1024,
                        "valid_hits20": 0.4,
                    }
                )

            with self.assertWarnsRegex(UserWarning, "Skipping .*bad/scores.csv"):
                plot_count = visualize_runs(runs_dir, output_dir)

            self.assertEqual(plot_count, 1)
            self.assertTrue(
                (output_dir / "good_valid_hits20_by_hyperparameter.png").is_file()
            )


if __name__ == "__main__":
    unittest.main()
