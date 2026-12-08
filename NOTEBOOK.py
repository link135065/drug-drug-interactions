from pathlib import Path
import copy
import numpy as np
import torch
from ogb.linkproppred import LinkPropPredDataset
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, negative_sampling

dataset_root = Path("dataset")
dataset_directory = dataset_root / "ogbl_ddi"
if not dataset_directory.is_dir():
    raise FileNotFoundError(f"Dataset directory not found: {dataset_directory}")

# OGB's preprocessed files are trusted legacy pickles. PyTorch 2.6 otherwise
# attempts a weights-only load and rejects its pickle protocol.
def load_graph_data(dataset_root: str | Path | None = None) -> Data:
    """Load ogbl-ddi through OGB and return its graph as a PyG Data object."""
    original_torch_load = torch.load

    def load_ogb_pickle(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = load_ogb_pickle
    try:
        dataset = LinkPropPredDataset(name="ogbl-ddi", root=str(dataset_root))
        split_edge = dataset.get_edge_split()
        graph_dict = dataset[0]
    finally:
        torch.load = original_torch_load

    data = Data(
        edge_index=torch.as_tensor(graph_dict["edge_index"], dtype=torch.long),
        num_nodes=graph_dict["num_nodes"],
    )
    return data, split_edge, graph_dict

data, split_edge, graph_dict = load_graph_data(dataset_root)

print(f"Loaded {dataset_directory}")
print(f"Number of nodes: {data.num_nodes}")
print(f"Number of edges: {data.num_edges}")
print(f"Train edges: {split_edge['train']['edge'].shape[0]}")
print(f"Validation edges: {split_edge['valid']['edge'].shape[0]}")
print(f"Test edges: {split_edge['test']['edge'].shape[0]}")
print(data)


from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Data
import gzip
import csv

def _add_enriched_edges(data: Data, enriched_edges_path: str | Path) -> Data:
    metadata_fields = (
        "source_drugbank_id",
        "target_drugbank_id",
        "source_name",
        "target_name",
        "descriptions",
    )
    metadata = {field: [] for field in metadata_fields}
    enrichment_mask = torch.zeros(data.edge_index.size(1), dtype=torch.bool)

    with Path(enriched_edges_path).open("r", encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file)
        row = next(rows, None)
        for edge_position, edge in enumerate(data.edge_index.T.numpy()):
            source, target = int(edge[0]), int(edge[1])
            if row is not None and (
                int(row["source_node_id"]), int(row["target_node_id"])
            ) == (source, target):
                for field in metadata_fields:
                    metadata[field].append(row[field] or None)
                enrichment_mask[edge_position] = True
                row = next(rows, None)
            else:
                for field in metadata_fields:
                    metadata[field].append(None)

    if row is not None:
        raise ValueError(
            "Enriched edge rows are not aligned with the raw edge order or contain "
            "edges that are not in the base graph."
        )

    data.edge_enrichment_mask = enrichment_mask
    for field, values in metadata.items():
        setattr(data, f"edge_{field}", values)
    return data

def _add_enriched_nodes(data: Data, enriched_nodes_path: str | Path) -> Data:
    metadata_fields = (
        "drugbank_id",
        "name",
        "pubchem_cid",
        "isomeric_smiles",
        "canonical_smiles",
        "inchi",
        "inchikey",
        "target",
        "transporter"
    )
    metadata: dict[str, list[str | int | None]] = {
        field: [None] * data.num_nodes for field in metadata_fields
    }

    with Path(enriched_nodes_path).open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            node_id = int(row["node_id"])
            if not 0 <= node_id < data.num_nodes:
                raise ValueError(f"Enriched node ID {node_id} is outside the base graph.")
            if metadata["drugbank_id"][node_id] is not None:
                raise ValueError(f"Duplicate enriched row for node ID {node_id}.")
            for field in metadata_fields:
                value = row[field] or None
                if field == "pubchem_cid" and value is not None:
                    metadata[field][node_id] = int(value)
                else:
                    metadata[field][node_id] = value

    if any(value is None for value in metadata["drugbank_id"]):
        raise ValueError("Enriched node data must contain exactly one row for every base node.")

    for field, values in metadata.items():
        setattr(data, f"node_{field}", values)
    return data

def apply_enrichment(
    data: Data,
    enrichment: str,
) -> Data:

    if enrichment == "base":
        return data
    if enrichment == "nodes":
        return _add_enriched_nodes(data, Path("enriched_nodes.csv"))
    if enrichment == "edges":
        return _add_enriched_edges(data, Path("enriched_edges.csv"))
    if enrichment == "all":
        data = _add_enriched_nodes(data, Path("enriched_nodes.csv"))
        return _add_enriched_edges(data, Path("enriched_edges.csv"))
    raise ValueError(f"Unknown enrichment type: {enrichment}")

for enrichment in ("base", "nodes"):
    data, split_edge,_ = load_graph_data(dataset_root)
    enriched_data = apply_enrichment(data, enrichment)
    print(f"Enrichment type: {enrichment}")
    print(f"Number of nodes: {enriched_data.num_nodes}")
    print(f"Number of edges: {enriched_data.num_edges}")
    print(f"Train edges: {split_edge['train']['edge'].shape[0]}")
    print(f"Validation edges: {split_edge['valid']['edge'].shape[0]}")
    print(f"Test edges: {split_edge['test']['edge'].shape[0]}")

