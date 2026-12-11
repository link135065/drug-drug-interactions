import csv
import tempfile
import unittest
from pathlib import Path

from visualize_trials import visualize_runs


class VisualizeTrialsTests(unittest.TestCase):
    def test_visualize_runs_skips_trials_csv_with_missing_columns(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_dir = Path(temp_dir) / "runs"
            bad_path = runs_dir / "bad" / "trials.csv"
            good_path = runs_dir / "good" / "trials.csv"
            bad_path.parent.mkdir(parents=True)
            good_path.parent.mkdir(parents=True)
            bad_path.write_text("split,model\n", encoding="utf-8")
            with good_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=(
                        "split",
                        "model",
                        "input_mode",
                        "trial",
                        "dropout",
                        "learning_rate",
                        "batch_size",
                        "best_epoch",
                        "best_valid_hits20",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "split": "benchmark",
                        "model": "sage",
                        "input_mode": "features",
                        "trial": 1,
                        "dropout": 0.2,
                        "learning_rate": 0.001,
                        "batch_size": 1024,
                        "best_epoch": 3,
                        "best_valid_hits20": 0.4,
                    }
                )

            output_dir = Path(temp_dir) / "plots"
            with self.assertWarnsRegex(UserWarning, "Skipping .*bad/trials.csv"):
                plot_count = visualize_runs(runs_dir, output_dir)

            self.assertEqual(plot_count, 2)
            self.assertTrue((output_dir / "good_hyperparameters.png").is_file())
            self.assertTrue(
                (output_dir / "good_best_scores_by_epoch.png").is_file()
            )


if __name__ == "__main__":
    unittest.main()
