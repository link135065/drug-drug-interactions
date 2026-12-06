"""Load OGB DDI data and construct validated, reproducible split protocols."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from ogb.linkproppred import LinkPropPredDataset
from torch_geometric.utils import negative_sampling, to_undirected


PROJECT_ROOT = Path(__file__).resolve().parents[1]


SplitName = Literal["benchmark", "random"]


@dataclass(frozen=True)
class DDISplit:
    """Keep one split protocol's labels and train-only message-passing graph."""

    num_nodes: int
    train_edges: torch.Tensor
    train_edge_index: torch.Tensor
    valid_edges: torch.Tensor
    valid_negatives: torch.Tensor
    test_edges: torch.Tensor
    test_negatives: torch.Tensor
    known_positive_edge_index: torch.Tensor
    split_name: SplitName
    split_seed: int | None


OGBDDIData = DDISplit


def _edge_pairs(value: Any, name: str) -> torch.Tensor:
    edges = torch.as_tensor(value, dtype=torch.long, device="cpu")
    if edges.ndim != 2 or edges.size(1) != 2:
        raise ValueError(f"{name} must have shape [num_edges, 2], got {tuple(edges.shape)}.")
    if edges.numel() and (edges < 0).any():
        raise ValueError(f"{name} contains a negative node ID.")
    return edges.contiguous()


def _pair_keys(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    # Canonicalize endpoint order so (u, v) and (v, u) share one integer key.
    lower = torch.minimum(edges[:, 0], edges[:, 1])
    upper = torch.maximum(edges[:, 0], edges[:, 1])
    return lower * num_nodes + upper


def _require_disjoint(
    left: torch.Tensor,
    right: torch.Tensor,
    left_name: str,
    right_name: str,
) -> None:
    if torch.isin(left, right).any().item():
        raise ValueError(f"{left_name} and {right_name} contain the same undirected edge.")


def sample_undirected_negatives(
    known_positive_edge_index: torch.Tensor,
    num_nodes: int,
    count: int,
) -> torch.Tensor:
    """Sample exactly ``count`` non-edges, excluding all known positives."""
    if count < 0:
        raise ValueError(f"Negative sample count cannot be negative: {count}.")
    known_positive_edge_index = known_positive_edge_index.cpu()
    if (
        known_positive_edge_index.ndim != 2
        or known_positive_edge_index.size(0) != 2
    ):
        raise ValueError("known_positive_edge_index must have shape [2, num_edges].")

    requested_count = count + count % 2
    sampled = negative_sampling(
        edge_index=known_positive_edge_index,
        num_nodes=num_nodes,
        num_neg_samples=requested_count,
        force_undirected=True,
    )
    negatives = sampled[:, :count].t().contiguous()
    if negatives.size(0) != count:
        raise RuntimeError(
            f"Requested {count} negatives but sampled {negatives.size(0)}."
        )
    if count and (negatives[:, 0] == negatives[:, 1]).any().item():
        raise RuntimeError("Negative sampler returned a self-pair.")
    return negatives


def make_sparse_adjacency(
    edge_index: torch.Tensor,
    num_nodes: int,
    device: torch.device,
) -> torch.Tensor:
    """Build CSR adjacency for sparse message passing to avoid E-by-feature buffers."""
    edge_index = edge_index.cpu()
    values = torch.ones(edge_index.size(1), dtype=torch.float32)
    adjacency = torch.sparse_coo_tensor(
        edge_index,
        values,
        size=(num_nodes, num_nodes),
    ).coalesce()
    return adjacency.to_sparse_csr().to(device)


def make_random_split(benchmark: DDISplit, seed: int = 42) -> DDISplit:
    """Reproduce the notebook's seeded random split of OGB training positives."""
    if benchmark.split_name != "benchmark":
        raise ValueError("The random split must be built from the official OGB split.")

    # The notebook starts from data.edge_index, which contains both directions
    # of the official training positives, then canonicalizes and deduplicates.
    positive_edges = torch.unique(
        torch.sort(benchmark.train_edge_index.cpu(), dim=0).values.t(),
        dim=0,
    )
    total_official_edges = (
        benchmark.train_edges.size(0)
        + benchmark.valid_edges.size(0)
        + benchmark.test_edges.size(0)
    )
    train_ratio = benchmark.train_edges.size(0) / total_official_edges
    valid_ratio = benchmark.valid_edges.size(0) / total_official_edges
    train_count = int(train_ratio * positive_edges.size(0))
    valid_count = int(valid_ratio * positive_edges.size(0))
    test_count = positive_edges.size(0) - train_count - valid_count

    python_rng_state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            random.seed(seed)
            permutation = torch.randperm(positive_edges.size(0))
            train_edges = positive_edges[permutation[:train_count]].contiguous()
            valid_edges = positive_edges[
                permutation[train_count : train_count + valid_count]
            ].contiguous()
            test_edges = positive_edges[
                permutation[train_count + valid_count :]
            ].contiguous()
            valid_negatives = sample_undirected_negatives(
                benchmark.train_edge_index,
                benchmark.num_nodes,
                valid_count,
            )
            test_negatives = sample_undirected_negatives(
                benchmark.train_edge_index,
                benchmark.num_nodes,
                test_count,
            )
    finally:
        random.setstate(python_rng_state)

    train_keys = _pair_keys(train_edges, benchmark.num_nodes)
    valid_keys = _pair_keys(valid_edges, benchmark.num_nodes)
    test_keys = _pair_keys(test_edges, benchmark.num_nodes)
    all_known_keys = _pair_keys(
        benchmark.train_edge_index.t().contiguous(), benchmark.num_nodes
    )
    _require_disjoint(train_keys, valid_keys, "random training", "validation")
    _require_disjoint(train_keys, test_keys, "random training", "test")
    _require_disjoint(valid_keys, test_keys, "random validation", "test")
    _require_disjoint(
        _pair_keys(valid_negatives, benchmark.num_nodes),
        all_known_keys,
        "random validation negatives",
        "known positives",
    )
    _require_disjoint(
        _pair_keys(test_negatives, benchmark.num_nodes),
        all_known_keys,
        "random test negatives",
        "known positives",
    )

    return DDISplit(
        num_nodes=benchmark.num_nodes,
        train_edges=train_edges,
        train_edge_index=to_undirected(
            train_edges.t().contiguous(), num_nodes=benchmark.num_nodes
        ),
        valid_edges=valid_edges,
        valid_negatives=valid_negatives,
        test_edges=test_edges,
        test_negatives=test_negatives,
        known_positive_edge_index=benchmark.train_edge_index,
        split_name="random",
        split_seed=seed,
    )


def load_ogb_ddi(dataset_root: str | Path | None = None) -> DDISplit:
    """Load OGB's official DDI split and validate its graph/split boundaries."""
    if dataset_root is None:
        dataset_root = PROJECT_ROOT / "dataset"
    dataset_root = Path(dataset_root)

    # OGB's trusted cached pickle files predate PyTorch's weights-only default.
    # Temporarily opt out only during dataset loading, then restore torch.load.
    original_torch_load = torch.load

    def load_trusted_ogb_pickle(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    setattr(torch, "load", load_trusted_ogb_pickle)
    try:
        dataset = LinkPropPredDataset(name="ogbl-ddi", root=str(dataset_root))
        graph = dataset[0]
        split = dataset.get_edge_split()
    finally:
        setattr(torch, "load", original_torch_load)

    num_nodes = int(graph["num_nodes"])
    if num_nodes < 1:
        raise ValueError(f"Expected a positive node count, got {num_nodes}.")

    train_edges = _edge_pairs(split["train"]["edge"], "train edges")
    valid_edges = _edge_pairs(split["valid"]["edge"], "validation edges")
    valid_negatives = _edge_pairs(
        split["valid"]["edge_neg"], "validation negative edges"
    )
    test_edges = _edge_pairs(split["test"]["edge"], "test edges")
    test_negatives = _edge_pairs(split["test"]["edge_neg"], "test negative edges")

    all_edge_sets = (
        ("train", train_edges),
        ("validation", valid_edges),
        ("validation negatives", valid_negatives),
        ("test", test_edges),
        ("test negatives", test_negatives),
    )
    for name, edges in all_edge_sets:
        if edges.numel() and edges.max().item() >= num_nodes:
            raise ValueError(f"{name} contains a node ID outside [0, {num_nodes}).")
        if edges.numel() and (edges[:, 0] == edges[:, 1]).any().item():
            raise ValueError(f"{name} contains a self-pair.")

    train_keys = _pair_keys(train_edges, num_nodes)
    valid_keys = _pair_keys(valid_edges, num_nodes)
    test_keys = _pair_keys(test_edges, num_nodes)
    valid_negative_keys = _pair_keys(valid_negatives, num_nodes)
    test_negative_keys = _pair_keys(test_negatives, num_nodes)

    # These checks catch split leakage and ensure benchmark negatives are true non-edges.
    if torch.unique(train_keys).numel() != train_keys.numel():
        raise ValueError("The OGB training split contains duplicate undirected edges.")
    _require_disjoint(train_keys, valid_keys, "training", "validation")
    _require_disjoint(train_keys, test_keys, "training", "test")
    _require_disjoint(valid_keys, test_keys, "validation", "test")
    all_positive_keys = torch.cat((train_keys, valid_keys, test_keys))
    _require_disjoint(
        valid_negative_keys, all_positive_keys, "validation negatives", "known positives"
    )
    _require_disjoint(
        test_negative_keys, all_positive_keys, "test negatives", "known positives"
    )

    graph_edge_index = torch.as_tensor(graph["edge_index"], dtype=torch.long)
    if graph_edge_index.ndim != 2 or graph_edge_index.size(0) != 2:
        raise ValueError("OGB graph edge_index must have shape [2, num_edges].")
    graph_edges = graph_edge_index.t().contiguous()
    graph_keys = torch.unique(_pair_keys(graph_edges, num_nodes), sorted=True)
    expected_train_keys = torch.unique(train_keys, sorted=True)
    # Message passing must contain training positives only, never held-out edges.
    if not torch.equal(graph_keys, expected_train_keys):
        raise ValueError("OGB message-passing graph does not match the official train split.")

    all_positive_edges = torch.cat((train_edges, valid_edges, test_edges), dim=0)
    return DDISplit(
        num_nodes=num_nodes,
        train_edges=train_edges,
        # GNN message passing is directed internally, while DDI pairs are undirected.
        train_edge_index=to_undirected(train_edges.t().contiguous(), num_nodes=num_nodes),
        valid_edges=valid_edges,
        valid_negatives=valid_negatives,
        test_edges=test_edges,
        test_negatives=test_negatives,
        known_positive_edge_index=to_undirected(
            all_positive_edges.t().contiguous(), num_nodes=num_nodes
        ),
        split_name="benchmark",
        split_seed=None,
    )
