import unittest

import torch

from part2.cold_starts import (
    ColdCohort,
    _choose_support_edges,
    _training_target_inputs,
    _mask_training_targets,
)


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


if __name__ == "__main__":
    unittest.main()
