from __future__ import annotations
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



import csv
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from torch_geometric.data import Data

RDLogger.DisableLog("rdApp.*")

FINGERPRINT_BITS = 2048
MORGAN_RADIUS = 2
REQUIRED_COLUMNS = {"node_id", "isomeric_smiles", "canonical_smiles", "target", "transporter"}


def _is_missing(value: str | None) -> bool:
    value = (value or "").strip()
    return not value or value.casefold() == "missing"


def enrich_nodes(data: Data, csv_path: str | Path = "enriched_nodes.csv") -> Data:
    """Attach Morgan fingerprints, target-protein indices and coverage stats."""
    csv_path = Path(csv_path)
    num_nodes = data.num_nodes

    features = np.zeros((num_nodes, FINGERPRINT_BITS + 1), dtype=np.float32)
    targets_by_node: list[set[str]] = [set() for _ in range(num_nodes)]
    seen = np.zeros(num_nodes, dtype=np.bool_)
    n_smiles_ok = n_smiles_missing = n_smiles_invalid = 0

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=FINGERPRINT_BITS, includeChirality=True
    )

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        absent = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if absent:
            raise ValueError(f"{csv_path} is missing columns: {sorted(absent)}")

        for row in reader:
            node_id = int(row["node_id"])
            if not 0 <= node_id < num_nodes or seen[node_id]:
                raise ValueError(f"Invalid or duplicate node_id: {node_id}")
            seen[node_id] = True

            # Prefer isomeric SMILES, fall back to canonical
            smiles = next(
                (s.strip() for s in (row["isomeric_smiles"], row["canonical_smiles"])
                 if not _is_missing(s)),
                "",
            )
            if not smiles:
                features[node_id, -1] = 1.0
                n_smiles_missing += 1
            else:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    features[node_id, -1] = 1.0
                    n_smiles_invalid += 1
                else:
                    fp = generator.GetFingerprint(mol)
                    features[node_id, :FINGERPRINT_BITS] = np.fromiter(
                        (bit == "1" for bit in fp.ToBitString()),
                        dtype=np.float32,
                        count=FINGERPRINT_BITS,
                    )
                    n_smiles_ok += 1

            targets_by_node[node_id].update(
                t.strip() for t in (row["target"] or "").split(" ")
                if not _is_missing(t)
            )
            targets_by_node[node_id].update(
                t.strip() for t in (row["transporter"] or "").split(" ")
                if not _is_missing(t)
            )

    if not seen.all():
        raise ValueError(f"CSV is missing {int((~seen).sum())} node IDs.")

    unique_targets = sorted({t for ts in targets_by_node for t in ts})
    vocab = {t: i + 1 for i, t in enumerate(unique_targets)}  # 0 = padding
    max_targets = max((len(ts) for ts in targets_by_node), default=0)

    target_indices = torch.zeros((num_nodes, max(1, max_targets)), dtype=torch.long)
    for node_id, ts in enumerate(targets_by_node):
        for col, t in enumerate(sorted(ts)):
            target_indices[node_id, col] = vocab[t]

    data.x = torch.from_numpy(features)
    data.target_protein_indices = target_indices
    data.num_target_proteins = len(vocab)
    data.target_vocab = vocab
    data.enrichment_stats = {
        "smiles_ok": n_smiles_ok,
        "smiles_missing": n_smiles_missing,
        "smiles_invalid": n_smiles_invalid,
        "nodes_with_targets": sum(bool(ts) for ts in targets_by_node),
        "unique_targets": len(vocab),
        "max_targets_per_node": max_targets,
    }
    print("Enrichment coverage:", data.enrichment_stats)
    return data


def apply_enrichment(data: Data, enrichment: str) -> Data:
    if enrichment == "base":
        return data
    if enrichment == "nodes":
        return enrich_nodes(data, "enriched_nodes.csv")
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