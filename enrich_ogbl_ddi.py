"""Enrich the ogbl-ddi graph with DrugBank IDs, human-readable names,
chemical structures, and natural-language edge descriptions.

Outputs:
  enriched_nodes.csv
  enriched_edges.csv
  enriched_ogbl_ddi.json
"""

import argparse
import csv
import gzip
import json
import os
import tempfile
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from requests import HTTPError


DDI_ZIP_URL = "http://snap.stanford.edu/ogb/data/linkproppred/ddi.zip"
PUBCHEM_PROPERTY_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name}/"
    "property/Title,IsomericSMILES,CanonicalSMILES,InChI,InChIKey/JSON"
)
WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"


def download_and_extract_ddi(dataset_dir: Path):
    """Download the official DDI archive if a required mapping is missing/broken."""
    ddi_dir = dataset_dir / "ogbl_ddi"
    mapping_dir = ddi_dir / "mapping"
    node_mapping = mapping_dir / "nodeidx2drugid.csv.gz"

    if node_mapping.exists():
        try:
            with gzip.open(node_mapping, "rt", encoding="utf-8") as f:
                f.readline()
                f.readline()
            description = mapping_dir / "ddi_description.csv.gz"
            with gzip.open(description, "rt", encoding="utf-8") as f:
                f.readline()
            return ddi_dir
        except (OSError, UnicodeDecodeError):
            pass

    dataset_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "ddi.zip"
        print(f"Downloading {DDI_ZIP_URL} ...")
        urllib.request.urlretrieve(DDI_ZIP_URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp)
        extracted = Path(tmp) / "ddi"
        target = ddi_dir
        target.mkdir(parents=True, exist_ok=True)

        for relative in (
            "mapping/nodeidx2drugid.csv.gz",
            "mapping/ddi_description.csv.gz",
            "mapping/README.md",
            "raw/edge.csv.gz",
        ):
            source = extracted / relative
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.exists():
                source.replace(destination)
    return ddi_dir


def read_node_mapping(path: Path):
    nodes = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            node_id = int(row["node idx"])
            nodes[node_id] = {
                "node_id": node_id,
                "drugbank_id": row["drug id"],
                "name": None,
                "pubchem_cid": None,
                "isomeric_smiles": None,
                "canonical_smiles": None,
                "inchi": None,
                "inchikey": None,
            }
    return nodes


def read_descriptions(path: Path, nodes: dict):
    """Load edge descriptions and use their names to label nodes."""
    descriptions = {}
    drugbank_to_node = {
        node["drugbank_id"]: node
        for node in nodes.values()
    }
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            drug_a = row["first drug id"].strip()
            drug_b = row["second drug id"].strip()
            name_a = row["first drug name"].strip()
            name_b = row["second drug name"].strip()

            for drug_id, name in ((drug_a, name_a), (drug_b, name_b)):
                node = drugbank_to_node.get(drug_id)
                if node and not node["name"]:
                    node["name"] = name

            key = tuple(sorted((drug_a, drug_b)))
            description = row["description"].strip()
            pair_descriptions = descriptions.setdefault(key, [])
            if description not in pair_descriptions:
                pair_descriptions.append(description)
    return descriptions


def wikidata_lookup(drugbank_ids, chunk_size=100):
    found = {}
    ids = list(drugbank_ids)
    for start in range(0, len(ids), chunk_size):
        chunk = ids[start:start + chunk_size]
        values = " ".join(f'"{drug_id}"' for drug_id in chunk)
        query = f"""
        SELECT ?drugbankId ?name ?smiles ?canonical ?inchi ?inchikey WHERE {{
          VALUES ?drugbankId {{{values}}}
          ?drug wdt:P715 ?drugbankId.
          OPTIONAL {{ ?drug rdfs:label ?name FILTER(LANG(?name) = "en") }}
          OPTIONAL {{ ?drug wdt:P233 ?smiles }}
          OPTIONAL {{ ?drug wdt:P2017 ?canonical }}
          OPTIONAL {{ ?drug wdt:P234 ?inchi }}
          OPTIONAL {{ ?drug wdt:P235 ?inchikey }}
        }}
        """
        params = urllib.parse.urlencode({"query": query, "format": "json"}).encode()
        request = urllib.request.Request(
            WIKIDATA_SPARQL_URL,
            data=params,
            headers={"Accept": "application/sparql-results+json", "User-Agent": "ogbl-ddi-enrichment/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.load(response)
            for binding in data["results"]["bindings"]:
                drug_id = binding["drugbankId"]["value"]
                row = found.setdefault(drug_id, {})
                row.setdefault("name", binding.get("name", {}).get("value"))
                row.setdefault("isomeric_smiles", binding.get("smiles", {}).get("value"))
                row.setdefault("canonical_smiles", binding.get("canonical", {}).get("value"))
                row.setdefault("inchi", binding.get("inchi", {}).get("value"))
                row.setdefault("inchikey", binding.get("inchikey", {}).get("value"))
        except Exception as exc:
            print(f"Wikidata lookup failed for chunk {start // chunk_size + 1}: {exc}")
    return found

SUCCESSFUL_CALLS = 0
FAILED_CALLS = 0

def pubchem_lookup(name):
    if not name:
        return None
    url = PUBCHEM_PROPERTY_URL.format(name=urllib.parse.quote(name, safe=""))
    request = urllib.request.Request(url, headers={"User-Agent": "ogbl-ddi-enrichment/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.load(response)
        rows = data.get("PropertyTable", {}).get("Properties", [])
        if not rows:
            return None
        row = rows[0]
        global SUCCESSFUL_CALLS
        SUCCESSFUL_CALLS += 1
        print(SUCCESSFUL_CALLS, "PubChem lookup successful for", name)
        return {
            "pubchem_cid": row.get("CID"),
            "isomeric_smiles": row.get("IsomericSMILES") or row.get("SMILES"),
            "canonical_smiles": row.get("CanonicalSMILES"),
            "inchi": row.get("InChI"),
            "inchikey": row.get("InChIKey"),
        }
    # except HTTPError as e:
    #     print(type(e), repr(e), str(e))
    #     print(f"Code = {e.code}")
    #     if isinstance(e, HTTPError) and e.code == 404:
    #         print("successfuly failed! :)")
    #         return {"__NOT_FOUND__": True}
    except Exception as e:
        global FAILED_CALLS
        FAILED_CALLS += 1
        print(FAILED_CALLS, "PubChem lookup failed for", name, ":", e)
        if str(e).startswith("HTTP Error 404"):
            return {"__NOT_FOUND__": True}
        return None


def enrich_structures(nodes, max_workers=1, cache_path=None):
    cache = {}
    if cache_path and cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            cache = json.load(f)

    lookup_nodes = [(node["drugbank_id"], node["name"]) for node in nodes.values()]
    wikidata = wikidata_lookup([drug_id for drug_id, _ in lookup_nodes])

    for node in nodes.values():
        drug_id = node["drugbank_id"]
        wikidata_row = wikidata.get(drug_id, {})
        if not node["name"]:
            node["name"] = wikidata_row.get("name")

        for field in ("isomeric_smiles", "canonical_smiles", "inchi", "inchikey"):
            if wikidata_row.get(field):
                node[field] = wikidata_row[field]

        cached_row = cache.get(node["name"])
        if cached_row:
            node["pubchem_cid"] = node["pubchem_cid"] or cached_row.get("pubchem_cid")
            for field in ("isomeric_smiles", "canonical_smiles", "inchi", "inchikey"):
                node[field] = node[field] or cached_row.get(field)

    pending = [node for node in nodes.values() if node["name"]]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(pubchem_lookup, node["name"]): node
            for node in pending
            if node["name"] not in cache
        }

        for future in as_completed(futures):
            node = futures[future]
            name = node["name"]
            result = future.result()
            if result is None:
                continue
            if result.get("__NOT_FOUND__"):
                cache[name] = result
            if result:
                cache[name] = result
                node["pubchem_cid"] = node["pubchem_cid"] or result.get("pubchem_cid")
                for field in ("isomeric_smiles", "canonical_smiles", "inchi", "inchikey"):
                    node[field] = node[field] or result.get(field)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)


def read_edges(raw_edge_path: Path, nodes: dict, descriptions: dict, edge_limit=0):
    edge_count = 0
    with gzip.open(raw_edge_path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if edge_limit and edge_count >= edge_limit:
                break
            u, v = int(row[0]), int(row[1])
            if u not in nodes or v not in nodes:
                continue
            drug_a = nodes[u]["drugbank_id"]
            drug_b = nodes[v]["drugbank_id"]
            key = tuple(sorted((drug_a, drug_b)))
            yield {
                "source_node_id": u,
                "target_node_id": v,
                "source_drugbank_id": drug_a,
                "target_drugbank_id": drug_b,
                "source_name": nodes[u]["name"],
                "target_name": nodes[v]["name"],
                "descriptions": " | ".join(descriptions.get(key, [])),
            }
            edge_count += 1

def _normalized_column_name(name: str) -> str:
    return "".join(character.casefold() for character in name if character.isalnum())


def _resolve_column(fieldnames, aliases, csv_path: Path) -> str:
    columns = {
        _normalized_column_name(name): name
        for name in fieldnames or ()
    }
    for alias in aliases:
        column = columns.get(_normalized_column_name(alias))
        if column is not None:
            return column
    expected = ", ".join(aliases)
    raise ValueError(f"{csv_path} must contain one of these columns: {expected}.")


def _clean_annotation(value) -> str:
    value = (value or "").strip()
    return "" if value.casefold() == "missing" else value


def enrich_targets_transporters(nodes: dict, filtered_csv: Path):
    if not filtered_csv.exists():
        raise FileNotFoundError(f"Filtered file not found: {filtered_csv}")

    lookup = {}

    with filtered_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        drugbank_column = _resolve_column(
            reader.fieldnames, ("drugbank_id", "drugbank id"), filtered_csv
        )
        name_column = _resolve_column(reader.fieldnames, ("name",), filtered_csv)
        target_column = _resolve_column(
            reader.fieldnames,
            (
                "target_proteins",
                "target proteins",
                "target_protein",
                "target protein",
                "targets",
                "target",
            ),
            filtered_csv,
        )
        transporter_column = _resolve_column(
            reader.fieldnames, ("transporters", "transporter"), filtered_csv
        )

        for row in reader:
            drugbank_id = (row.get(drugbank_column) or "").strip()
            if not drugbank_id:
                continue

            enrichment = lookup.setdefault(
                drugbank_id,
                {"name": "", "target_proteins": set(), "transporters": set()},
            )
            name = (row.get(name_column) or "").strip()
            if name and not enrichment["name"]:
                enrichment["name"] = name
            target_proteins = _clean_annotation(row.get(target_column))
            if target_proteins:
                enrichment["target_proteins"].add(target_proteins)
            transporters = _clean_annotation(row.get(transporter_column))
            if transporters:
                enrichment["transporters"].add(transporters)

    matches = 0
    nodes_with_target_proteins = 0
    nodes_with_transporters = 0

    for node in nodes.values():
        enrichment = lookup.get(node["drugbank_id"])
        if enrichment is None:
            node["target_proteins"] = ""
            node["transporter"] = ""
            continue

        node["target_proteins"] = " | ".join(
            sorted(enrichment["target_proteins"])
        )
        node["transporter"] = " | ".join(sorted(enrichment["transporters"]))
        matches += 1
        nodes_with_target_proteins += bool(node["target_proteins"])
        nodes_with_transporters += bool(node["transporter"])

        if enrichment["name"] and node["name"] and enrichment["name"] != node["name"]:
            print(
                f"Name mismatch for {node['drugbank_id']}: "
                f"{node['name']} != {enrichment['name']}"
            )

    print(
        f"Matched annotations for {matches} nodes: "
        f"{nodes_with_target_proteins} with target proteins, "
        f"{nodes_with_transporters} with transporters."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="dataset", help="Dataset directory (default: dataset)")
    parser.add_argument("--node-limit", type=int, default=0, help="Limit nodes for testing; 0 means all")
    parser.add_argument("--edge-limit", type=int, default=0, help="Limit edges for testing; 0 means all")
    parser.add_argument("--output-dir", default=".", help="Directory for output files")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ddi_dir = download_and_extract_ddi(dataset_dir)
    mapping_dir = ddi_dir / "mapping"
    raw_edge_path = ddi_dir / "raw" / "edge.csv.gz"

    nodes = read_node_mapping(mapping_dir / "nodeidx2drugid.csv.gz")
    descriptions = read_descriptions(mapping_dir / "ddi_description.csv.gz", nodes)

    if args.node_limit:
        nodes = {node_id: node for node_id, node in nodes.items() if node_id < args.node_limit}

    print(f"Loaded {len(nodes)} nodes and {len(descriptions)} unique ID pairs from descriptions")
    cache_path = output_dir / "pubchem_lookup_cache.json"
    enrich_structures(nodes, cache_path=cache_path)

    enrich_targets_transporters(
        nodes, Path(__file__).resolve().with_name("drugbank_filtered.csv")
    )

    node_output = output_dir / "enriched_nodes.csv"
    node_fields = [
        "node_id", "drugbank_id", "name", "pubchem_cid", "isomeric_smiles",
        "canonical_smiles", "inchi", "inchikey", "target_proteins", "transporter",
    ]
    with node_output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=node_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(nodes.values())

    edge_output = output_dir / "enriched_edges.csv"
    edge_fields = [
        "source_node_id", "target_node_id", "source_drugbank_id", "target_drugbank_id",
        "source_name", "target_name", "descriptions",
    ]
    edge_count = 0
    with edge_output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=edge_fields)
        writer.writeheader()
        for edge in read_edges(raw_edge_path, nodes, descriptions, args.edge_limit):
            writer.writerow(edge)
            edge_count += 1

    graph_output = output_dir / "enriched_ogbl_ddi.json"
    with graph_output.open("w", encoding="utf-8") as f:
        f.write('{"directed":false,"nodes":')
        json.dump(list(nodes.values()), f, ensure_ascii=False)
        f.write(',"edges":[')
        first_edge = True
        for edge in read_edges(raw_edge_path, nodes, descriptions, args.edge_limit):
            if not first_edge:
                f.write(',')
            json.dump(edge, f, ensure_ascii=False)
            first_edge = False
        f.write(']}')

    print(f"Wrote {len(nodes)} nodes to {node_output}")
    print(f"Wrote {edge_count} edges to {edge_output}")
    print(f"Wrote enriched graph to {graph_output}")


if __name__ == "__main__":
    main()
