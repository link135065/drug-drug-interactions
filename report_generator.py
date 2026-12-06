"""
Analyze enriched OGBL-DDI outputs and produce dataset quality statistics.

Usage:
    python analyze_enriched_ddi.py --input-dir output

Outputs:
    dataset_report.json
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def column_summary(df: pd.DataFrame):
    summary = {}

    for col in df.columns:
        dtype = str(df[col].dtype)

        missing = int(df[col].isna().sum())
        missing_pct = round(100 * missing / len(df), 2)

        unique = int(df[col].nunique(dropna=True))

        item = {
            "dtype": dtype,
            "missing": missing,
            "missing_percent": missing_pct,
            "unique_values": unique,
        }

        if pd.api.types.is_numeric_dtype(df[col]):
            item["mean"] = float(df[col].mean()) if not df[col].isna().all() else None
            item["std"] = float(df[col].std()) if not df[col].isna().all() else None
            item["min"] = float(df[col].min()) if not df[col].isna().all() else None
            item["max"] = float(df[col].max()) if not df[col].isna().all() else None

        else:
            lengths = df[col].fillna("").astype(str).str.len()

            item["avg_string_length"] = round(float(lengths.mean()), 2)
            item["max_string_length"] = int(lengths.max())

        summary[col] = item

    return summary


def analyze_nodes(nodes_df):
    report = {}

    report["rows"] = len(nodes_df)
    report["columns"] = len(nodes_df.columns)

    report["duplicate_node_ids"] = int(
        nodes_df["node_id"].duplicated().sum()
    )

    report["memory_mb"] = round(
        nodes_df.memory_usage(deep=True).sum() / (1024 * 1024),
        2
    )

    report["columns_summary"] = column_summary(nodes_df)

    return report


def analyze_edges(edges_df):
    report = {}

    report["rows"] = len(edges_df)
    report["columns"] = len(edges_df.columns)

    report["duplicate_edges"] = int(
        edges_df.duplicated(
            subset=["source_node_id", "target_node_id"]
        ).sum()
    )

    report["memory_mb"] = round(
        edges_df.memory_usage(deep=True).sum() / (1024 * 1024),
        2
    )

    report["columns_summary"] = column_summary(edges_df)

    return report


def analyze_graph(nodes_df, edges_df):
    graph_stats = {}

    graph_stats["num_nodes"] = len(nodes_df)
    graph_stats["num_edges"] = len(edges_df)

    graph_stats["density"] = (
        len(edges_df)
        / (len(nodes_df) * (len(nodes_df) - 1) / 2)
        if len(nodes_df) > 1
        else 0
    )

    degree_counts = {}

    for _, row in edges_df.iterrows():
        degree_counts[row["source_node_id"]] = (
            degree_counts.get(row["source_node_id"], 0) + 1
        )

        degree_counts[row["target_node_id"]] = (
            degree_counts.get(row["target_node_id"], 0) + 1
        )

    if degree_counts:
        degrees = pd.Series(list(degree_counts.values()))

        graph_stats["degree"] = {
            "mean": float(degrees.mean()),
            "median": float(degrees.median()),
            "max": int(degrees.max()),
            "min": int(degrees.min()),
        }

    return graph_stats


def print_report(report):
    print("\n" + "=" * 80)
    print("DATASET REPORT")
    print("=" * 80)

    print("\nNode Statistics")
    print("-" * 40)
    print(f"Rows: {report['nodes']['rows']:,}")
    print(f"Columns: {report['nodes']['columns']}")
    print(f"Memory: {report['nodes']['memory_mb']} MB")

    print("\nChemical Coverage")
    print("-" * 40)
    for field, value in report["chemical_coverage"].items():
        print(f"{field:30s} {value * 100:6.2f}%")

    print("\nEdge Statistics")
    print("-" * 40)
    print(f"Rows: {report['edges']['rows']:,}")
    print(f"Columns: {report['edges']['columns']}")
    print(f"Memory: {report['edges']['memory_mb']} MB")

    print("\nGraph Statistics")
    print("-" * 40)
    for k, v in report["graph"].items():
        print(f"{k}: {v}")

    print("\nMissing Value Summary")
    print("-" * 40)

    for col, info in report["nodes"]["columns_summary"].items():
        print(
            f"NODE {col:20s} "
            f"{info['missing_percent']:6.2f}% missing"
        )

    for col, info in report["edges"]["columns_summary"].items():
        print(
            f"EDGE {col:20s} "
            f"{info['missing_percent']:6.2f}% missing"
        )

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        default="."
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)

    nodes_file = input_dir / "enriched_nodes.csv"
    edges_file = input_dir / "enriched_edges.csv"

    nodes_df = pd.read_csv(nodes_file)
    edges_df = pd.read_csv(edges_file)

    report = {
        "nodes": analyze_nodes(nodes_df),
        "edges": analyze_edges(edges_df),
        "graph": analyze_graph(nodes_df, edges_df),
    }

    report["chemical_coverage"] = {
    "name_present":
        float(nodes_df["name"].notna().mean()),

    "smiles_present":
        float(nodes_df["isomeric_smiles"].notna().mean()),

    "canonical_smiles_present":
        float(nodes_df["canonical_smiles"].notna().mean()),

    "inchi_present":
        float(nodes_df["inchi"].notna().mean()),

    "inchikey_present":
        float(nodes_df["inchikey"].notna().mean()),

    "pubchem_present":
        float(nodes_df["pubchem_cid"].notna().mean())
}

    print_report(report)

    output_file = input_dir / "dataset_report.json"

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nReport written to {output_file}")


if __name__ == "__main__":
    main()
