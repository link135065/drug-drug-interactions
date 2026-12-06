"""Build numeric molecular features from the node-aligned SMILES CSV."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINGERPRINT_BITS = 2048
MORGAN_RADIUS = 2


@dataclass(frozen=True)
class FeatureStats:
    num_nodes: int
    smiles_available: int
    smiles_missing: int
    smiles_invalid: int


def load_morgan_features(
    csv_path: str | Path | None,
    num_nodes: int,
) -> tuple[torch.Tensor, FeatureStats]:
    """Build node-aligned fingerprints and report missing or invalid structures.

    RDKit parses each SMILES into a molecular graph. Morgan fingerprints encode
    local atom/bond neighborhoods as a fixed-size bit vector the GNN can consume.
    """
    if csv_path is None:
        csv_path = PROJECT_ROOT / "enriched_nodes.csv"
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"SMILES feature CSV does not exist: {csv_path}")

    # Reserve the final column as a missingness flag; a zero fingerprint alone
    # would not distinguish absent chemistry data from a valid all-zero vector.
    features = np.zeros((num_nodes, FINGERPRINT_BITS + 1), dtype=np.float32)
    # Index by node_id rather than CSV row order so features align with OGB IDs.
    seen = np.zeros(num_nodes, dtype=np.bool_)
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS,
        fpSize=FINGERPRINT_BITS,
        includeChirality=True,  # Preserve stereochemical distinctions when available.
    )
    smiles_available = 0
    smiles_missing = 0
    smiles_invalid = 0

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required_fields = {"node_id", "isomeric_smiles", "canonical_smiles"}
        if reader.fieldnames is None or not required_fields.issubset(reader.fieldnames):
            raise ValueError(
                f"{csv_path} must contain columns {sorted(required_fields)}."
            )

        for row_number, row in enumerate(reader, start=2):
            node_id = int(row["node_id"])
            if not 0 <= node_id < num_nodes:
                raise ValueError(
                    f"SMILES row {row_number} has node_id {node_id} outside "
                    f"[0, {num_nodes})."
                )
            if seen[node_id]:
                raise ValueError(f"SMILES CSV contains duplicate node_id {node_id}.")
            seen[node_id] = True

            # Prefer the stereochemical representation, falling back when it is absent.
            smiles = row["isomeric_smiles"].strip() or row["canonical_smiles"].strip()
            if not smiles:
                features[node_id, -1] = 1.0
                smiles_missing += 1
                continue

            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                features[node_id, -1] = 1.0
                smiles_invalid += 1
                continue

            # Radius 2 (set above) describes neighborhoods up to two bonds away.
            fingerprint = generator.GetFingerprint(molecule)
            features[node_id, :FINGERPRINT_BITS] = np.fromiter(
                (bit == "1" for bit in fingerprint.ToBitString()),
                dtype=np.float32,
                count=FINGERPRINT_BITS,
            )
            smiles_available += 1

    missing_rows = np.flatnonzero(~seen)
    if missing_rows.size:
        preview = missing_rows[:10].tolist()
        raise ValueError(
            f"SMILES CSV is missing {missing_rows.size} node IDs; first missing: {preview}."
        )
    if not np.isfinite(features).all():
        raise ValueError("Generated molecular features contain non-finite values.")

    stats = FeatureStats(
        num_nodes=num_nodes,
        smiles_available=smiles_available,
        smiles_missing=smiles_missing,
        smiles_invalid=smiles_invalid,
    )
    return torch.from_numpy(features), stats
