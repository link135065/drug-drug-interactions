"""Evaluate feature-driven GraphSAGE link prediction on held-out drugs."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter
from typing import Any, Literal

import torch
from torch.nn import functional as F
from torch_geometric.utils import to_undirected
from torch.utils.data import DataLoader

from part2.data import (
    DDISplit,
    PROJECT_ROOT,
    load_ogb_ddi,
    make_random_split,
    make_sparse_adjacency,
    sample_undirected_negatives,
)
from part2.models import TARGET_PROTEIN_EMBEDDING_DIM, SAGEModel


MODEL_NAME = "sage"
INPUT_MODE = "features"
DROPOUT = 0.15
LEARNING_RATE = 0.0051
BATCH_SIZE = 65_536
MAX_EPOCHS = 100
VALIDATION_INTERVAL = 5
EARLY_STOPPING_CHECKS = 3
PREDICTION_BATCH_SIZE = 65_536
SUPPORT_LEVELS = (0, 1, 2, 5, 10, 20, 50, 100, 200)
SUPPORT_REPEATS = 3
TARGET_UNK_MASK_PROBABILITY = 0.15
TARGET_QUOTAS = {
    "unannotated": 10,
    "shared_target": 5,
    "no_shared_target": 5,
}
COHORT_NAMES = ("train", "valid", "test")
TargetCategory = Literal["unannotated", "shared_target", "no_shared_target"]


@dataclass(frozen=True)
class ColdCohort:
    """Held-out nodes, allowed support edges, and fixed query candidates."""

    name: str
    node_ids: tuple[int, ...]
    target_categories: dict[int, TargetCategory]
    support_candidates: dict[int, tuple[tuple[int, int], ...]]
    positive_edges: torch.Tensor
    positive_nodes: tuple[int, ...]
    negative_edges: torch.Tensor
    negative_nodes: tuple[int, ...]


@dataclass(frozen=True)
class ColdProtocol:
    """One split protocol after removing all held-out nodes from fitting."""

    split_name: str
    split_seed: int | None
    num_nodes: int
    known_node_ids: tuple[int, ...]
    train_edges: torch.Tensor
    train_edge_index: torch.Tensor
    all_known_positive_edges: torch.Tensor
    cohorts: dict[str, ColdCohort]


def _pair_key(edge: tuple[int, int], num_nodes: int) -> int:
    source, target = edge
    lower, upper = sorted((source, target))
    return lower * num_nodes + upper


def _edge_rows(edges: torch.Tensor) -> list[tuple[int, int]]:
    return [
        (int(source), int(target))
        for source, target in edges.detach().cpu().tolist()
    ]


def _get_target_sets(
    target_indices: torch.Tensor,
    target_vocab: dict[str, int],
) -> list[set[str]]:
    vocab_by_index = {index: name for name, index in target_vocab.items()}
    return [
        {
            vocab_by_index[int(index)]
            for index in row.tolist()
            if int(index) != 0
        }
        for row in target_indices
    ]


def _training_target_set(
    target_sets: list[set[str]],
    training_node_ids: set[int],
) -> set[str]:
    if not training_node_ids:
        return set()
    return set().union(*(target_sets[node] for node in training_node_ids))


def _category_from_training_targets(
    node_id: int,
    target_sets: list[set[str]],
    training_targets: set[str],
) -> TargetCategory:
    node_targets = target_sets[node_id]
    if not node_targets:
        return "unannotated"
    if node_targets & training_targets:
        return "shared_target"
    return "no_shared_target"


def _candidate_categories(target_sets: list[set[str]]) -> dict[int, TargetCategory]:
    target_counts = Counter(
        target for node_targets in target_sets for target in node_targets
    )
    categories: dict[int, TargetCategory] = {}
    for node_id, node_targets in enumerate(target_sets):
        if not node_targets:
            categories[node_id] = "unannotated"
        elif any(target_counts[target] > 1 for target in node_targets):
            categories[node_id] = "shared_target"
        else:
            categories[node_id] = "no_shared_target"
    return categories


def _eligible_query_edges(
    edges: torch.Tensor,
    cold_nodes: set[int],
    known_nodes: set[int],
) -> list[tuple[int, int]]:
    result = []
    for source, target in _edge_rows(edges):
        if source in cold_nodes and target in known_nodes:
            result.append((source, target))
        elif target in cold_nodes and source in known_nodes:
            result.append((target, source))
    return result


def _select_cold_nodes(
    split: DDISplit,
    target_sets: list[set[str]],
    seed: int,
    max_support: int,
    attempts: int = 500,
) -> tuple[dict[str, tuple[int, ...]], set[int], set[int]]:
    """Choose disjoint, target-stratified cohorts with enough support edges."""
    split_edges = {
        "train": split.train_edges,
        "valid": split.valid_edges,
        "test": split.test_edges,
    }
    candidates = {
        name: set(int(node) for node in edges.reshape(-1).tolist())
        for name, edges in split_edges.items()
    }
    potential_categories = _candidate_categories(target_sets)
    train_degree = Counter(
        int(node) for node in split.train_edges.reshape(-1).tolist()
    )

    for attempt in range(attempts):
        rng = random.Random(seed + attempt)
        selected: dict[str, tuple[int, ...]] = {}
        used_nodes: set[int] = set()
        selection_failed = False

        for cohort_name in COHORT_NAMES:
            cohort_nodes: list[int] = []
            cohort_candidates = candidates[cohort_name]
            for category, count in TARGET_QUOTAS.items():
                eligible = [
                    node
                    for node in cohort_candidates - used_nodes
                    if potential_categories[node] == category
                    and train_degree[node] > max_support
                ]
                rng.shuffle(eligible)
                if len(eligible) < count:
                    selection_failed = True
                    break
                chosen = eligible[:count]
                cohort_nodes.extend(chosen)
                used_nodes.update(chosen)
            if selection_failed:
                break
            selected[cohort_name] = tuple(cohort_nodes)

        if selection_failed:
            continue

        cold_nodes = used_nodes
        known_nodes = set(range(split.num_nodes)) - cold_nodes
        fit_target_ids = _training_target_set(target_sets, known_nodes)

        categories_are_valid = True
        for cohort_name, node_ids in selected.items():
            observed = Counter(
                _category_from_training_targets(node, target_sets, fit_target_ids)
                for node in node_ids
            )
            if observed != Counter(TARGET_QUOTAS):
                categories_are_valid = False
                break

            support_count = Counter()
            for source, target in _edge_rows(split.train_edges):
                if source in node_ids and target in known_nodes:
                    support_count[source] += 1
                elif target in node_ids and source in known_nodes:
                    support_count[target] += 1
            minimum_support = max_support + int(cohort_name == "train")
            if any(support_count[node] < minimum_support for node in node_ids):
                categories_are_valid = False
                break

            query_edges = _eligible_query_edges(
                split_edges[cohort_name], set(node_ids), known_nodes
            )
            query_counts = Counter(source for source, _ in query_edges)
            if any(query_counts[node] == 0 for node in node_ids):
                categories_are_valid = False
                break

        if not categories_are_valid:
            continue

        return selected, cold_nodes, known_nodes

    raise ValueError(
        "Could not select 20 disjoint nodes per split with the requested "
        "10-unannotated/5-shared-target/5-no-shared-target strata, at least "
        f"{max_support} training support edges, and query edges after "
        f"{attempts} deterministic attempts. Reduce cohort/support requirements "
        "or inspect target annotations and split coverage."
    )


def _remap_edges(
    edges: list[tuple[int, int]],
    node_to_local: dict[int, int],
) -> torch.Tensor:
    if not edges:
        return torch.empty((0, 2), dtype=torch.long)
    return torch.tensor(
        [(node_to_local[source], node_to_local[target]) for source, target in edges],
        dtype=torch.long,
    )


def _sample_negative_pairs(
    query_edges: list[tuple[int, int]],
    known_node_ids: tuple[int, ...],
    all_positive_keys: set[int],
    num_nodes: int,
    seed: int,
) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    query_counts = Counter(source for source, _ in query_edges)
    negatives: list[tuple[int, int]] = []
    for cold_node, count in sorted(query_counts.items()):
        candidates = [
            partner
            for partner in known_node_ids
            if partner != cold_node
            and _pair_key((cold_node, partner), num_nodes) not in all_positive_keys
        ]
        if len(candidates) < count:
            raise RuntimeError(
                f"Cold node {cold_node} has {count} positive queries but only "
                f"{len(candidates)} known non-interacting partners."
            )
        sampled = rng.sample(candidates, count)
        negatives.extend((cold_node, partner) for partner in sampled)
    return negatives


def _make_protocol(
    split: DDISplit,
    benchmark: DDISplit,
    target_sets: list[set[str]],
    selected_nodes: dict[str, tuple[int, ...]],
    cold_nodes: set[int],
    training_node_ids: set[int],
    seed: int,
    max_support: int,
) -> ColdProtocol:
    num_nodes = split.num_nodes
    known_nodes = tuple(sorted(set(range(num_nodes)) - cold_nodes))
    known_node_set = set(known_nodes)
    train_edges = [
        edge
        for edge in _edge_rows(split.train_edges)
        if edge[0] in known_node_set and edge[1] in known_node_set
    ]
    train_edge_tensor = torch.tensor(train_edges, dtype=torch.long)
    node_to_local = {node: index for index, node in enumerate(known_nodes)}
    train_edge_tensor_local = _remap_edges(train_edges, node_to_local)
    train_edge_index = to_undirected(
        train_edge_tensor_local.t().contiguous(),
        num_nodes=len(known_nodes),
    )

    all_positive_edges = torch.cat(
        (
            benchmark.train_edges,
            benchmark.valid_edges,
            benchmark.test_edges,
        ),
        dim=0,
    )
    all_known_positive_edges = [
        edge
        for edge in _edge_rows(all_positive_edges)
        if edge[0] in known_node_set and edge[1] in known_node_set
    ]
    all_positive_keys = {
        _pair_key(edge, num_nodes) for edge in _edge_rows(all_positive_edges)
    }

    cohorts: dict[str, ColdCohort] = {}
    for cohort_name in COHORT_NAMES:
        node_ids = selected_nodes[cohort_name]
        cohort_node_set = set(node_ids)
        support_candidates: dict[int, tuple[tuple[int, int], ...]] = {}
        positive_edges: list[tuple[int, int]] = []
        positive_nodes: list[int] = []
        train_support_rng = random.Random(seed + 11)

        for node in node_ids:
            support_edges = _eligible_query_edges(
                split.train_edges,
                {node},
                known_node_set,
            )
            if cohort_name == "train":
                train_support_rng.shuffle(support_edges)
                reserve_count = min(len(support_edges) - 1, max_support * 2)
                reserved_support = support_edges[:reserve_count]
                support_candidates[node] = tuple(reserved_support)
            else:
                support_candidates[node] = tuple(support_edges)

        source_edges = {
            "train": split.train_edges,
            "valid": split.valid_edges,
            "test": split.test_edges,
        }[cohort_name]
        query_edges = _eligible_query_edges(
            source_edges,
            cohort_node_set,
            known_node_set,
        )
        if cohort_name == "train":
            reserved_keys = {
                _pair_key(edge, num_nodes)
                for candidates in support_candidates.values()
                for edge in candidates
            }
            query_edges = [
                edge
                for edge in query_edges
                if _pair_key(edge, num_nodes) not in reserved_keys
            ]
        query_edges.sort()
        for source, target in query_edges:
            positive_edges.append((source, target))
            positive_nodes.append(source)

        if not positive_edges:
            raise ValueError(f"{cohort_name} cold-start cohort has no query positives.")
        reserved_keys = {
            _pair_key(edge, num_nodes)
            for candidates in support_candidates.values()
            for edge in candidates
        }
        if any(
            _pair_key(edge, num_nodes) in reserved_keys
            for edge in positive_edges
        ):
            raise RuntimeError(
                f"{cohort_name} cold-start support edges overlap query positives."
            )

        negative_edges = _sample_negative_pairs(
            positive_edges,
            known_nodes,
            all_positive_keys,
            num_nodes,
            seed + 101 + COHORT_NAMES.index(cohort_name),
        )
        negative_nodes = tuple(source for source, _ in negative_edges)
        fit_target_ids = _training_target_set(target_sets, training_node_ids)
        categories = {
            node: _category_from_training_targets(node, target_sets, fit_target_ids)
            for node in node_ids
        }
        cohorts[cohort_name] = ColdCohort(
            name=cohort_name,
            node_ids=node_ids,
            target_categories=categories,
            support_candidates=support_candidates,
            positive_edges=torch.tensor(positive_edges, dtype=torch.long),
            positive_nodes=tuple(positive_nodes),
            negative_edges=torch.tensor(negative_edges, dtype=torch.long),
            negative_nodes=negative_nodes,
        )

    return ColdProtocol(
        split_name=split.split_name,
        split_seed=split.split_seed,
        num_nodes=num_nodes,
        known_node_ids=known_nodes,
        train_edges=train_edge_tensor_local,
        train_edge_index=train_edge_index,
        all_known_positive_edges=torch.tensor(
            all_known_positive_edges, dtype=torch.long
        ),
        cohorts=cohorts,
    )


def _training_target_inputs(
    all_target_indices: torch.Tensor,
    full_vocab: dict[str, int],
    training_node_ids: set[int],
) -> tuple[torch.Tensor, dict[str, int], int]:
    """Reindex target IDs from fitting nodes and map unseen proteins to UNK."""
    proteins_by_original_index = {
        index: name for name, index in full_vocab.items()
    }
    fit_proteins = sorted(
        {
            proteins_by_original_index[int(index)]
            for node_id in training_node_ids
            for index in all_target_indices[node_id].tolist()
            if int(index) != 0
        }
    )
    fit_vocab = {protein: index + 1 for index, protein in enumerate(fit_proteins)}
    unknown_index = len(fit_vocab) + 1

    index_mapping = torch.zeros(len(full_vocab) + 1, dtype=torch.long)
    for original_index, protein in proteins_by_original_index.items():
        index_mapping[original_index] = fit_vocab.get(protein, unknown_index)
    remapped = index_mapping[all_target_indices]
    return remapped, fit_vocab, unknown_index


def _mask_training_targets(
    target_indices: torch.Tensor,
    unknown_index: int,
    probability: float,
) -> torch.Tensor:
    if probability <= 0 or unknown_index <= 1:
        return target_indices
    masked = target_indices.clone()
    known_target_mask = (masked > 0) & (masked < unknown_index)
    replace_mask = torch.rand(masked.shape, device=masked.device) < probability
    masked[known_target_mask & replace_mask] = unknown_index
    return masked


def _hits_at_k(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    k: int,
) -> float | None:
    if negative_scores.numel() < k:
        return None
    threshold = torch.topk(negative_scores, k).values[-1]
    return float((positive_scores > threshold).float().mean().item())


def _candidate_scores(
    model: SAGEModel,
    node_embeddings: torch.Tensor,
    edge_pairs: torch.Tensor,
) -> torch.Tensor:
    predictions: list[torch.Tensor] = []
    for start in range(0, edge_pairs.size(0), PREDICTION_BATCH_SIZE):
        batch = edge_pairs[start : start + PREDICTION_BATCH_SIZE].to(
            node_embeddings.device
        )
        predictions.append(model.decoder(node_embeddings, batch).cpu())
    return torch.cat(predictions) if predictions else torch.empty(0)


def _choose_support_edges(
    cohort: ColdCohort,
    eligible_nodes: tuple[int, ...],
    support_level: int,
    support_seed: int,
) -> list[tuple[int, int]]:
    rng = random.Random(support_seed)
    selected: list[tuple[int, int]] = []
    for node in eligible_nodes:
        candidates = list(cohort.support_candidates[node])
        rng.shuffle(candidates)
        selected.extend(candidates[:support_level])
    return selected


@torch.no_grad()
def _evaluate_cohort(
    model: SAGEModel,
    protocol: ColdProtocol,
    cohort: ColdCohort,
    features: torch.Tensor,
    target_indices: torch.Tensor,
    device: torch.device,
    support_level: int,
    support_seed: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[tuple[int, int]],
]:
    model.eval()
    eligible_nodes = tuple(
        node
        for node in cohort.node_ids
        if len(cohort.support_candidates[node]) >= support_level
    )
    eligible_set = set(eligible_nodes)
    query_indices = [
        index
        for index, node in enumerate(cohort.positive_nodes)
        if node in eligible_set
    ]
    negative_indices = [
        index
        for index, node in enumerate(cohort.negative_nodes)
        if node in eligible_set
    ]
    if not query_indices:
        raise ValueError(
            f"{cohort.name} has no query edges with {support_level} support edges."
        )

    positive_edges = cohort.positive_edges[query_indices]
    negative_edges = cohort.negative_edges[negative_indices]
    positive_nodes = [cohort.positive_nodes[index] for index in query_indices]
    negative_nodes = [cohort.negative_nodes[index] for index in negative_indices]

    selected_support = _choose_support_edges(
        cohort,
        eligible_nodes,
        support_level,
        support_seed,
    )

    known_nodes = list(protocol.known_node_ids)
    inference_nodes = known_nodes + list(eligible_nodes)
    node_to_local = {node: index for index, node in enumerate(inference_nodes)}
    support_edges_local = _remap_edges(selected_support, node_to_local)
    fitting_edges_local = protocol.train_edges
    combined_edges = torch.cat((fitting_edges_local, support_edges_local), dim=0)
    edge_index = to_undirected(
        combined_edges.t().contiguous(),
        num_nodes=len(inference_nodes),
    )
    adjacency = make_sparse_adjacency(
        edge_index,
        len(inference_nodes),
        device,
    )
    inference_features = features[inference_nodes].to(device)
    inference_targets = target_indices[inference_nodes].to(device)
    node_embeddings = model.encoder(
        adjacency,
        inference_features,
        inference_targets,
    )

    positive_local = _remap_edges(_edge_rows(positive_edges), node_to_local)
    negative_local = _remap_edges(_edge_rows(negative_edges), node_to_local)
    positive_scores = _candidate_scores(model, node_embeddings, positive_local)
    negative_scores = _candidate_scores(model, node_embeddings, negative_local)

    category_by_node = cohort.target_categories
    groups: dict[str, set[int]] = {
        "overall": eligible_set,
        "unannotated": {
            node for node in eligible_set
            if category_by_node[node] == "unannotated"
        },
        "shared_target": {
            node for node in eligible_set
            if category_by_node[node] == "shared_target"
        },
        "no_shared_target": {
            node for node in eligible_set
            if category_by_node[node] == "no_shared_target"
        },
    }
    metric_rows: list[dict[str, Any]] = []
    for group_name, group_nodes in groups.items():
        positive_group_indices = [
            i for i, node in enumerate(positive_nodes) if node in group_nodes
        ]
        negative_group_indices = [
            i for i, node in enumerate(negative_nodes) if node in group_nodes
        ]
        group_positive_scores = positive_scores[positive_group_indices]
        group_negative_scores = negative_scores[negative_group_indices]
        if group_positive_scores.numel() == 0:
            continue
        node_pairwise: list[float] = []
        for node in sorted(group_nodes):
            pos_i = [i for i, candidate in enumerate(positive_nodes) if candidate == node]
            neg_i = [i for i, candidate in enumerate(negative_nodes) if candidate == node]
            if pos_i and len(pos_i) == len(neg_i):
                node_pairwise.append(
                    float(
                        (
                            positive_scores[pos_i]
                            > negative_scores[neg_i]
                        ).float().mean().item()
                    )
                )
        metric_rows.append(
            {
                "cohort": cohort.name,
                "support_level": support_level,
                "support_seed": support_seed,
                "target_group": group_name,
                "num_nodes": len(group_nodes),
                "num_positive_edges": int(group_positive_scores.numel()),
                "num_negative_edges": int(group_negative_scores.numel()),
                "hits20": _hits_at_k(group_positive_scores, group_negative_scores, 20),
                "hits50": _hits_at_k(group_positive_scores, group_negative_scores, 50),
                "mean_node_pairwise_accuracy": (
                    fmean(node_pairwise) if node_pairwise else None
                ),
            }
        )

    overall_negatives = negative_scores
    threshold20 = (
        torch.topk(overall_negatives, 20).values[-1]
        if overall_negatives.numel() >= 20
        else None
    )
    threshold50 = (
        torch.topk(overall_negatives, 50).values[-1]
        if overall_negatives.numel() >= 50
        else None
    )
    per_node_rows = []
    for node in eligible_nodes:
        pos_indices = [i for i, candidate in enumerate(positive_nodes) if candidate == node]
        neg_indices = [i for i, candidate in enumerate(negative_nodes) if candidate == node]
        if not pos_indices:
            continue
        per_node_rows.append(
            {
                "cohort": cohort.name,
                "support_level": support_level,
                "support_seed": support_seed,
                "node_id": node,
                "target_group": category_by_node[node],
                "num_support_edges": support_level,
                "num_positive_edges": len(pos_indices),
                "num_negative_edges": len(neg_indices),
                "pairwise_accuracy": (
                    float(
                        (
                            positive_scores[pos_indices]
                            > negative_scores[neg_indices]
                        ).float().mean().item()
                    )
                    if len(pos_indices) == len(neg_indices)
                    else None
                ),
                "hits20_rate": (
                    float((positive_scores[pos_indices] > threshold20).float().mean().item())
                    if threshold20 is not None
                    else None
                ),
                "hits50_rate": (
                    float((positive_scores[pos_indices] > threshold50).float().mean().item())
                    if threshold50 is not None
                    else None
                ),
            }
        )
    return metric_rows, per_node_rows, selected_support


def _train_epoch(
    model: SAGEModel,
    train_edges: torch.Tensor,
    negative_exclusion_edge_index: torch.Tensor,
    adjacency: torch.Tensor,
    node_features: torch.Tensor,
    target_indices: torch.Tensor,
    unknown_target_index: int,
    optimizer: torch.optim.Optimizer,
    loader_generator: torch.Generator,
    device: torch.device,
) -> float:
    model.train()
    loader = DataLoader(
        train_edges,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
    )
    total_loss = 0.0
    batches = 0
    for positive_batch in loader:
        positive_batch = positive_batch.to(device)
        negative_batch = sample_undirected_negatives(
            negative_exclusion_edge_index,
            node_features.size(0),
            positive_batch.size(0),
        ).to(device)
        optimizer.zero_grad()
        targets = _mask_training_targets(
            target_indices,
            unknown_target_index,
            TARGET_UNK_MASK_PROBABILITY,
        )
        node_embeddings = model.encoder(adjacency, node_features, targets)
        positive_logits = model.decoder(node_embeddings, positive_batch)
        negative_logits = model.decoder(node_embeddings, negative_batch)
        loss = F.binary_cross_entropy_with_logits(
            positive_logits, torch.ones_like(positive_logits)
        ) + F.binary_cross_entropy_with_logits(
            negative_logits, torch.zeros_like(negative_logits)
        )
        if not torch.isfinite(loss).item():
            raise RuntimeError("GraphSAGE training produced a non-finite loss.")
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        batches += 1
    if batches == 0:
        raise RuntimeError("Cold-start training produced no positive batches.")
    return total_loss / batches


def _construct_protocol(
    split: DDISplit,
    benchmark: DDISplit,
    all_target_indices: torch.Tensor,
    full_target_vocab: dict[str, int],
    seed: int,
    max_support: int,
) -> tuple[ColdProtocol, torch.Tensor, dict[str, int], int]:
    target_sets = _get_target_sets(all_target_indices, full_target_vocab)
    selected_nodes, cold_nodes, training_node_ids = _select_cold_nodes(
        split,
        target_sets,
        seed,
        max_support=max_support,
    )
    protocol = _make_protocol(
        split,
        benchmark,
        target_sets,
        selected_nodes,
        cold_nodes,
        training_node_ids,
        seed,
        max_support=max_support,
    )
    mapped_targets, fit_target_vocab, unknown_target_index = (
        _training_target_inputs(
            all_target_indices,
            full_target_vocab,
            training_node_ids,
        )
    )
    return protocol, mapped_targets, fit_target_vocab, unknown_target_index


def _train_and_evaluate(
    protocol: ColdProtocol,
    features: torch.Tensor,
    target_indices: torch.Tensor,
    fit_target_vocab: dict[str, int],
    unknown_target_index: int,
    device: torch.device,
    seed: int,
    output_dir: Path,
    max_epochs: int,
    support_levels: tuple[int, ...],
    support_repeats: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    known_node_ids = list(protocol.known_node_ids)
    node_to_local = {node: index for index, node in enumerate(known_node_ids)}
    node_features = features[known_node_ids].to(device)
    training_targets = target_indices[known_node_ids].to(device)
    train_edges = protocol.train_edges
    train_edge_index = protocol.train_edge_index
    adjacency = make_sparse_adjacency(
        train_edge_index,
        len(known_node_ids),
        device,
    )
    exclusion_edges = [
        edge
        for edge in _edge_rows(protocol.all_known_positive_edges)
        if edge[0] in node_to_local and edge[1] in node_to_local
    ]
    exclusion_edge_index = to_undirected(
        _remap_edges(exclusion_edges, node_to_local).t().contiguous(),
        num_nodes=len(known_node_ids),
    )
    model = SAGEModel(
        num_nodes=len(known_node_ids),
        feature_dim=features.size(1),
        input_mode=INPUT_MODE,
        dropout=DROPOUT,
        num_target_proteins=len(fit_target_vocab) + 1,
        target_embedding_dim=TARGET_PROTEIN_EMBEDDING_DIM,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loader_generator = torch.Generator(device="cpu")
    loader_generator.manual_seed(seed)

    validation_cohort = protocol.cohorts["valid"]
    best_valid_hits20 = float("-inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_checks = 0

    for epoch in range(1, max_epochs + 1):
        started = perf_counter()
        mean_loss = _train_epoch(
            model,
            train_edges,
            exclusion_edge_index,
            adjacency,
            node_features,
            training_targets,
            unknown_target_index,
            optimizer,
            loader_generator,
            device,
        )
        should_validate = epoch == 1 or epoch % VALIDATION_INTERVAL == 0
        if not should_validate:
            print(
                f"{protocol.split_name} GraphSAGE epoch {epoch:03d} "
                f"loss={mean_loss:.4f} "
                f"elapsed={perf_counter() - started:.1f}s",
                flush=True,
            )
            continue

        validation_rows, _, _ = _evaluate_cohort(
            model,
            protocol,
            validation_cohort,
            features,
            target_indices,
            device,
            support_level=0,
            support_seed=seed,
        )
        validation_overall = next(
            row for row in validation_rows if row["target_group"] == "overall"
        )
        valid_hits20 = validation_overall["hits20"]
        if valid_hits20 is None:
            raise RuntimeError(
                "Validation cold-start cohort has fewer than 20 negatives; "
                "Hits@20 cannot be calculated."
            )
        print(
            f"{protocol.split_name} GraphSAGE epoch {epoch:03d} "
            f"loss={mean_loss:.4f} valid_cold_hits@20={valid_hits20:.4f} "
            f"elapsed={perf_counter() - started:.1f}s",
            flush=True,
        )
        if valid_hits20 > best_valid_hits20:
            best_valid_hits20 = valid_hits20
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale_checks = 0
        else:
            stale_checks += 1
            if stale_checks >= EARLY_STOPPING_CHECKS:
                break

    if best_state is None:
        raise RuntimeError("Training completed without a validation checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    checkpoint_path = output_dir / "best_sage_features.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "model": MODEL_NAME,
            "input_mode": INPUT_MODE,
            "dropout": DROPOUT,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "seed": seed,
            "split": protocol.split_name,
            "split_seed": protocol.split_seed,
            "best_epoch": best_epoch,
            "best_valid_cold_hits20_k0": best_valid_hits20,
            "target_protein_vocab": fit_target_vocab,
            "target_unknown_index": unknown_target_index,
            "target_unk_mask_probability": TARGET_UNK_MASK_PROBABILITY,
            "known_node_ids": protocol.known_node_ids,
        },
        checkpoint_path,
    )

    raw_metrics: list[dict[str, Any]] = []
    per_node_metrics: list[dict[str, Any]] = []
    support_edge_rows: list[dict[str, Any]] = []
    for cohort_name in COHORT_NAMES:
        cohort = protocol.cohorts[cohort_name]
        for support_repeat in range(support_repeats):
            support_seed = seed + 10_000 * (support_repeat + 1)
            for support_level in support_levels:
                metric_rows, node_rows, selected_support = _evaluate_cohort(
                    model,
                    protocol,
                    cohort,
                    features,
                    target_indices,
                    device,
                    support_level,
                    support_seed,
                )
                for row in metric_rows:
                    raw_metrics.append(
                        {
                            **row,
                            "split": protocol.split_name,
                            "seed": seed,
                            "best_epoch": best_epoch,
                        }
                    )
                for row in node_rows:
                    per_node_metrics.append(
                        {
                            **row,
                            "split": protocol.split_name,
                            "seed": seed,
                        }
                    )
                support_edge_rows.extend(
                    {
                        "cohort": cohort_name,
                        "support_level": support_level,
                        "support_seed": support_seed,
                        "source_node_id": source,
                        "target_node_id": target,
                    }
                    for source, target in selected_support
                )

    _write_csv(
        output_dir / "metrics_by_support_seed.csv",
        raw_metrics,
    )
    _write_csv(
        output_dir / "per_node_metrics.csv",
        per_node_metrics,
    )
    _write_csv(
        output_dir / "support_edges.csv",
        support_edge_rows,
    )
    _write_csv(
        output_dir / "metrics_summary.csv",
        _summarize_support_repeats(raw_metrics),
    )
    _write_csv(
        output_dir / "cohorts.csv",
        [
            {
                "cohort": cohort_name,
                "node_id": node,
                "target_group": protocol.cohorts[cohort_name].target_categories[node],
                "train_support_edges": len(
                    protocol.cohorts[cohort_name].support_candidates[node]
                ),
                "query_positive_edges": sum(
                    query_node == node
                    for query_node in protocol.cohorts[cohort_name].positive_nodes
                ),
            }
            for cohort_name in COHORT_NAMES
            for node in protocol.cohorts[cohort_name].node_ids
        ],
    )
    print(
        f"Saved best checkpoint (epoch {best_epoch}, validation cold "
        f"Hits@20 at K=0: {best_valid_hits20:.4f}) to {checkpoint_path}",
        flush=True,
    )


def _summarize_support_repeats(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    key_fields = (
        "split",
        "seed",
        "cohort",
        "support_level",
        "target_group",
    )
    for row in rows:
        key = tuple(row[field] for field in key_fields)
        grouped.setdefault(key, []).append(row)

    summaries = []
    for key, group_rows in sorted(grouped.items()):
        summary: dict[str, Any] = dict(zip(key_fields, key))
        for field in ("num_nodes", "num_positive_edges", "num_negative_edges"):
            summary[field] = group_rows[0][field]
        for field in ("hits20", "hits50", "mean_node_pairwise_accuracy"):
            values = [row[field] for row in group_rows if row[field] is not None]
            summary[f"{field}_mean"] = fmean(values) if values else None
            summary[f"{field}_std"] = stdev(values) if len(values) > 1 else 0.0
        summaries.append(summary)
    return summaries


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty results file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _save_cohort_selection(
    protocol: ColdProtocol,
    path: Path,
) -> None:
    rows = [
        {
            "cohort": cohort_name,
            "node_id": node,
            "target_group": protocol.cohorts[cohort_name].target_categories[node],
        }
        for cohort_name in COHORT_NAMES
        for node in protocol.cohorts[cohort_name].node_ids
    ]
    _write_csv(path, rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train feature-only GraphSAGE and evaluate cold-start DDI "
            "predictions with increasing known-interaction context."
        )
    )
    parser.add_argument(
        "--split",
        choices=("benchmark", "random", "both"),
        default="benchmark",
        help="Split protocol(s) to evaluate independently.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--feature-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=MAX_EPOCHS,
        help="Maximum epochs; validation early stopping still applies.",
    )
    parser.add_argument(
        "--support-levels",
        type=int,
        nargs="+",
        default=SUPPORT_LEVELS,
        help="Known-interaction counts to test (default: all planned levels).",
    )
    parser.add_argument(
        "--support-repeats",
        type=int,
        default=SUPPORT_REPEATS,
        help="Number of seeded support-edge samples per level.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build and validate cold cohorts and write their metadata without training.",
    )
    return parser.parse_args()


def _run(args: argparse.Namespace) -> None:
    if args.max_epochs < 1:
        raise SystemExit("--max-epochs must be positive.")
    support_levels = tuple(args.support_levels)
    if (
        not support_levels
        or support_levels[0] != 0
        or tuple(sorted(set(support_levels))) != support_levels
        or any(level < 0 for level in support_levels)
    ):
        raise SystemExit(
            "--support-levels must be unique, increasing nonnegative integers "
            "starting with 0."
        )
    if args.support_repeats < 1:
        raise SystemExit("--support-repeats must be positive.")
    benchmark = load_ogb_ddi(args.dataset_root)
    if args.split == "benchmark":
        splits = [benchmark]
    elif args.split == "random":
        splits = [make_random_split(benchmark, args.seed)]
    else:
        splits = [benchmark, make_random_split(benchmark, args.seed)]

    # Import lazily so helper tests do not require RDKit at module import time.
    from part2.features import load_morgan_features, load_target_protein_indices

    features, feature_stats = load_morgan_features(
        args.feature_csv,
        benchmark.num_nodes,
    )
    all_target_indices, full_target_vocab, target_stats = (
        load_target_protein_indices(args.feature_csv, benchmark.num_nodes)
    )
    print(
        f"Loaded {benchmark.num_nodes} nodes; Morgan fingerprints: "
        f"{feature_stats.smiles_available} available, "
        f"{feature_stats.smiles_missing} missing, "
        f"{feature_stats.smiles_invalid} invalid; target annotations: "
        f"{target_stats.annotated_nodes}.",
        flush=True,
    )

    root = args.output_dir or (
        PROJECT_ROOT
        / "part2"
        / "runs"
        / f"cold_start_seed{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    for split in splits:
        split_dir = root / split.split_name
        protocol, mapped_targets, fit_target_vocab, unknown_target_index = (
            _construct_protocol(
                split,
                benchmark,
                all_target_indices,
                full_target_vocab,
                args.seed,
                max(support_levels),
            )
        )
        config: dict[str, Any] = {
            "model": MODEL_NAME,
            "input_mode": INPUT_MODE,
            "dropout": DROPOUT,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "max_epochs": args.max_epochs,
            "seed": args.seed,
            "split": protocol.split_name,
            "split_seed": protocol.split_seed,
            "support_levels": support_levels,
            "support_repeats": args.support_repeats,
            "target_unk_mask_probability": TARGET_UNK_MASK_PROBABILITY,
            "target_vocab_size": len(fit_target_vocab),
            "target_unknown_index": unknown_target_index,
            "device": str(device),
        }
        split_dir.mkdir(parents=True, exist_ok=True)
        with (split_dir / "config.json").open("w", encoding="utf-8") as file:
            json.dump(config, file, indent=2)
        _save_cohort_selection(protocol, split_dir / "selected_nodes.csv")
        for name, cohort in protocol.cohorts.items():
            counts = Counter(cohort.target_categories.values())
            print(
                f"{protocol.split_name}/{name}: {len(cohort.node_ids)} cold "
                f"nodes, targets={dict(counts)}, "
                f"queries={cohort.positive_edges.size(0)}",
                flush=True,
            )
        if args.prepare_only:
            print(f"Prepared cold-start protocol in {split_dir}", flush=True)
            continue
        _train_and_evaluate(
            protocol,
            features,
            mapped_targets,
            fit_target_vocab,
            unknown_target_index,
            device,
            args.seed,
            split_dir,
            args.max_epochs,
            support_levels,
            args.support_repeats,
        )


def main() -> None:
    args = _parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    _run(args)


if __name__ == "__main__":
    main()
