import unittest

import torch

from part2.cold_starts import (
    ColdCohort,
    ColdProtocol,
    _evaluate_cohort,
    _choose_support_edges,
    _train_epoch,
    _training_target_inputs,
    _mask_training_targets,
)
from part2.models import SAGEModel
from part2.data import make_sparse_adjacency


class ColdStartHelpersTests(unittest.TestCase):
    def test_unseen_proteins_map_to_trainable_unknown_index(self) -> None:
        original_indices = torch.tensor([[1], [0], [2]], dtype=torch.long)
        mapped, vocabulary, unknown_index = _training_target_inputs(
            original_indices,
            {"shared-protein": 1, "novel-protein": 2},
            {0},
        )

        self.assertEqual(vocabulary, {"shared-protein": 1})
        self.assertEqual(unknown_index, 2)
        self.assertEqual(mapped[:, 0].tolist(), [1, 0, 2])

    def test_target_masking_preserves_padding_and_masks_known_ids(self) -> None:
        indices = torch.tensor([[1, 0], [2, 0]], dtype=torch.long)
        masked = _mask_training_targets(indices, unknown_index=2, probability=1.0)

        self.assertEqual(masked.tolist(), [[2, 0], [2, 0]])

    def test_support_sets_are_nested_for_a_fixed_seed(self) -> None:
        cohort = ColdCohort(
            name="valid",
            node_ids=(10,),
            target_categories={10: "shared_target"},
            support_candidates={
                10: ((10, 1), (10, 2), (10, 3), (10, 4))
            },
            positive_edges=torch.tensor([[10, 5]], dtype=torch.long),
            positive_nodes=(10,),
            negative_edges=torch.tensor([[10, 6]], dtype=torch.long),
            negative_nodes=(10,),
        )

        one_edge = set(_choose_support_edges(cohort, (10,), 1, 42))
        two_edges = set(_choose_support_edges(cohort, (10,), 2, 42))

        self.assertEqual(len(one_edge), 1)
        self.assertEqual(len(two_edges), 2)
        self.assertTrue(one_edge.issubset(two_edges))

    def test_feature_model_scores_a_cold_node_with_support_context(self) -> None:
        cohort = ColdCohort(
            name="valid",
            node_ids=(3,),
            target_categories={3: "unannotated"},
            support_candidates={3: ((3, 0),)},
            positive_edges=torch.tensor([[3, 1]], dtype=torch.long),
            positive_nodes=(3,),
            negative_edges=torch.tensor([[3, 2]], dtype=torch.long),
            negative_nodes=(3,),
        )
        protocol = ColdProtocol(
            split_name="benchmark",
            split_seed=None,
            num_nodes=4,
            known_node_ids=(0, 1, 2),
            train_edges=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
            train_edge_index=torch.tensor(
                [[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long
            ),
            all_known_positive_edges=torch.tensor(
                [[0, 1], [1, 2]], dtype=torch.long
            ),
            cohorts={"valid": cohort},
        )
        model = SAGEModel(
            num_nodes=3,
            feature_dim=4,
            input_mode="features",
            dropout=0.15,
            num_target_proteins=2,
        )
        features = torch.randn(4, 4)
        target_indices = torch.zeros((4, 1), dtype=torch.long)

        rows, node_rows, supports = _evaluate_cohort(
            model,
            protocol,
            cohort,
            features,
            target_indices,
            torch.device("cpu"),
            support_level=1,
            support_seed=42,
        )

        self.assertEqual(supports, [(3, 0)])
        self.assertEqual(rows[0]["num_positive_edges"], 1)
        self.assertEqual(rows[0]["num_negative_edges"], 1)
        self.assertEqual(node_rows[0]["node_id"], 3)

    def test_graphsage_training_step_updates_feature_model(self) -> None:
        model = SAGEModel(
            num_nodes=4,
            feature_dim=4,
            input_mode="features",
            dropout=0.15,
            num_target_proteins=1,
        )
        features = torch.randn(4, 4)
        target_indices = torch.zeros((4, 1), dtype=torch.long)
        train_edges = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        edge_index = torch.tensor(
            [[0, 1, 1, 2], [1, 0, 2, 1]],
            dtype=torch.long,
        )
        adjacency = make_sparse_adjacency(
            edge_index,
            num_nodes=4,
            device=torch.device("cpu"),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0051)
        initial_weight = model.encoder.node_input.feature_projection.weight.detach().clone()
        loader_generator = torch.Generator(device="cpu").manual_seed(7)

        loss = _train_epoch(
            model,
            train_edges,
            edge_index,
            adjacency,
            features,
            target_indices,
            unknown_target_index=1,
            optimizer=optimizer,
            loader_generator=loader_generator,
            device=torch.device("cpu"),
        )

        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertFalse(
            torch.equal(
                initial_weight,
                model.encoder.node_input.feature_projection.weight.detach(),
            )
        )


if __name__ == "__main__":
    unittest.main()
