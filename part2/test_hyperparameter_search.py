import csv
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from part2.data import make_sparse_adjacency
from part2.hyperparameter_search import (
    EvaluationMetrics,
    FitResult,
    INPUT_MODES,
    MODEL_NAMES,
    SCORE_FIELDS,
    _compute_hits_at_k,
    _parse_args,
    evaluate_hits,
    run_once,
)
from part2.models import build_model


class HyperparameterSearchTests(unittest.TestCase):
    def test_hits_precision_and_recall_at_k(self) -> None:
        positive_scores = torch.tensor([0.9, 0.2])
        negative_scores = torch.tensor([0.8, 0.1, 0.0])

        self.assertEqual(
            _compute_hits_at_k(positive_scores, negative_scores, k=2),
            (1.0, 0.5, 0.5),
        )

    def test_hits_at_k_rejects_too_few_negatives(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 2 negatives"):
            _compute_hits_at_k(
                torch.tensor([0.9]),
                torch.tensor([0.1]),
                k=2,
            )

    def test_cli_uses_only_seed_42(self) -> None:
        with patch("sys.argv", ["hyperparameter_search.py"]):
            self.assertEqual(_parse_args().seed, 42)

        with (
            patch("sys.argv", ["hyperparameter_search.py", "--seed", "43"]),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            _parse_args()

    def test_run_matrix_and_csv_include_all_validation_test_scores(self) -> None:
        self.assertGreater(len(MODEL_NAMES), 0)
        self.assertEqual(len(INPUT_MODES), 3)
        self.assertEqual(len(SCORE_FIELDS), len(set(SCORE_FIELDS)))
        self.assertIn("best_valid_roc_auc", SCORE_FIELDS)
        for split in ("valid", "test"):
            self.assertIn(f"{split}_roc_auc", SCORE_FIELDS)
            for k in (20, 50, 100):
                for metric in ("hits", "precision", "recall"):
                    self.assertIn(f"{split}_{metric}_at_{k}", SCORE_FIELDS)

    def test_run_once_writes_seed_42_rows_with_model_specific_graph_inputs(self) -> None:
        metrics = EvaluationMetrics(
            ogb_hits20=0.1,
            hits_at_20=0.2,
            precision_at_20=0.3,
            recall_at_20=0.4,
            hits_at_50=0.5,
            precision_at_50=0.6,
            recall_at_50=0.7,
            hits_at_100=0.8,
            precision_at_100=0.9,
            recall_at_100=1.0,
            roc_auc=0.75,
        )
        split = SimpleNamespace(
            split_name="benchmark",
            split_seed=None,
            num_nodes=2,
            train_edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
            valid_edges=torch.tensor([[0, 1]]),
            valid_negatives=torch.tensor([[0, 0]]),
            test_edges=torch.tensor([[0, 1]]),
            test_negatives=torch.tensor([[0, 0]]),
        )
        message_passing_graphs: list[torch.Tensor] = []

        def fake_fit_trial(*, checkpoint: Path, **kwargs: object) -> FitResult:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model_state_dict": torch.nn.Linear(1, 1).state_dict()},
                checkpoint,
            )
            return FitResult(
                1,
                metrics.ogb_hits20,
                metrics.hits_at_50,
                metrics.roc_auc,
                metrics,
                checkpoint,
            )

        def fake_evaluate_hits(
            _model: torch.nn.Module,
            graph: torch.Tensor,
            *_args: object,
        ) -> EvaluationMetrics:
            message_passing_graphs.append(graph)
            return metrics

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch(
                    "part2.hyperparameter_search.fit_trial",
                    side_effect=fake_fit_trial,
                ),
                patch(
                    "part2.hyperparameter_search.build_model",
                    side_effect=lambda **kwargs: torch.nn.Linear(1, 1),
                ),
                patch(
                    "part2.hyperparameter_search.evaluate_hits",
                    side_effect=fake_evaluate_hits,
                ),
            ):
                scores_path = run_once(
                    splits=[split],
                    train_adj_by_split={
                        "benchmark": make_sparse_adjacency(
                            split.train_edge_index,
                            split.num_nodes,
                            torch.device("cpu"),
                        )
                    },
                    features=torch.zeros(2, 1),
                    target_protein_indices=torch.zeros(2, 1, dtype=torch.long),
                    target_protein_vocab={},
                    evaluator=None,
                    device=torch.device("cpu"),
                    seed=42,
                    output_dir=Path(temp_dir),
                )

            with scores_path.open("r", newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

        expected_row_count = len(MODEL_NAMES) * len(INPUT_MODES)
        pool_run_count = MODEL_NAMES.count("sage-pool") * len(INPUT_MODES)
        self.assertEqual(len(rows), expected_row_count)
        self.assertEqual({row["seed"] for row in rows}, {"42"})
        self.assertEqual(
            {(row["model"], row["input_mode"]) for row in rows},
            {(model, mode) for model in MODEL_NAMES for mode in INPUT_MODES},
        )
        self.assertEqual(rows[0]["valid_precision_at_20"], "0.3")
        self.assertEqual(rows[0]["test_recall_at_100"], "1.0")
        self.assertEqual(rows[0]["valid_roc_auc"], "0.75")
        self.assertEqual(rows[0]["test_roc_auc"], "0.75")
        self.assertEqual(len(message_passing_graphs), expected_row_count)
        self.assertEqual(
            sum(graph.layout == torch.strided for graph in message_passing_graphs),
            pool_run_count,
        )
        self.assertEqual(
            sum(graph.layout == torch.sparse_csr for graph in message_passing_graphs),
            expected_row_count - pool_run_count,
        )
        for graph in message_passing_graphs:
            if graph.layout == torch.strided:
                self.assertTrue(torch.equal(graph, split.train_edge_index))

    def test_evaluate_hits_computes_roc_auc_from_positive_and_negative_scores(
        self,
    ) -> None:
        class RankingModel:
            def eval(self) -> None:
                return None

            def encoder(
                self,
                adjacency: torch.Tensor,
                features: torch.Tensor | None,
                target_indices: torch.Tensor | None,
            ) -> torch.Tensor:
                return torch.empty(0)

            def decoder(
                self,
                node_embeddings: torch.Tensor,
                edge_pairs: torch.Tensor,
            ) -> torch.Tensor:
                return edge_pairs[:, 0].to(torch.float32)

        class FixedEvaluator:
            def eval(self, predictions: dict[str, torch.Tensor]) -> dict[str, float]:
                return {"hits@20": 0.5}

        positive_edges = torch.tensor([[100, 0], [101, 0]], dtype=torch.long)
        negative_edges = torch.stack(
            (torch.arange(100, dtype=torch.long), torch.zeros(100, dtype=torch.long)),
            dim=1,
        )

        scores = evaluate_hits(
            RankingModel(),  # type: ignore[arg-type]
            torch.empty(0),
            positive_edges,
            negative_edges,
            None,
            None,
            FixedEvaluator(),  # type: ignore[arg-type]
            torch.device("cpu"),
        )

        self.assertEqual(scores.roc_auc, 1.0)

    def test_sage_pool_encodes_edge_index(self) -> None:
        edge_index = torch.tensor(
            [[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]],
            dtype=torch.long,
        )
        model = build_model(
            "sage-pool",
            num_nodes=4,
            feature_dim=3,
            input_mode="features",
            dropout=0.1,
        )

        embeddings = model.encoder(edge_index, torch.randn(4, 3))

        self.assertEqual(tuple(embeddings.shape), (4, 128))
        self.assertEqual(model.encoder.conv1.aggr, "max")
        self.assertTrue(model.encoder.conv1.project)

    def test_sage_mean_encodes_csr_graph(self) -> None:
        edge_index = torch.tensor(
            [[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]],
            dtype=torch.long,
        )
        adjacency = make_sparse_adjacency(
            edge_index,
            num_nodes=4,
            device=torch.device("cpu"),
        )
        model = build_model(
            "sage-mean",
            num_nodes=4,
            feature_dim=3,
            input_mode="features",
            dropout=0.1,
        )

        embeddings = model.encoder(adjacency, torch.randn(4, 3))

        self.assertEqual(tuple(embeddings.shape), (4, 128))


if __name__ == "__main__":
    unittest.main()
