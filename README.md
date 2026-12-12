# OGBL-DDI Drug Interaction Prediction

This project enriches the OGB link-prediction `ogbl-ddi` dataset with drug and
chemical information, then trains and evaluates graph models for drug-drug
interaction prediction.

## Project files

- `HyperTuning.ipynb` is the main end-to-end modeling workflow. It loads
  the graph and official splits, prepares node features, searches model
  settings, and evaluates the resulting models.

- `Sage_Pool_Kaggle.py` is a implementation for GraphSAGE with pooling that was ran with Kaggle using their GPU.

- `enrich_ogbl_ddi.py` reads the OGB-DDI mappings and interaction edges along
  with `drugbank_filtered.csv`. It creates `enriched_nodes.csv` and
  `enriched_edges.csv` in the project root (and also writes
  `enriched_ogbl_ddi.json`). Missing OGB mapping files are downloaded by the
  script. Chemical lookups use Wikidata and PubChem; results are cached in
  `pubchem_lookup_cache.json`.
- `report_generator.py` summarizes the node and edge feature columns,
  including the number and percentage of null values in each column. It also
  prints dataset and graph statistics and writes `dataset_report.json`.

- `visualize_logs.py` and `visualize_csvs.py` are utility scripts for plotting training logs and CSV files, respectively.

-`Runs/` and `runs/` are directories where the model-training results are stored. Inside are the different runs and a folder: `plots/` where are visualizations of the training and validation loss and metrics are stored.

## Requirements

Use a Python 3.12 or 3.13 environment with Jupyter, NumPy, pandas, OGB, RDKit, PyTorch,
PyTorch Geometric, and `requests` installed. Install PyTorch for your platform
and accelerator first, then follow the
[PyTorch Geometric installation instructions](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).
The remaining packages can be installed with:

```bash
python -m pip install torch torch_geometric jupyter numpy pandas ogb rdkit requests
```

## Download the dataset

The dataset is available from the
[Open Graph Benchmark link prediction datasets page](https://ogb.stanford.edu/docs/linkprop/)
under **ogbl-ddi**. Download the dataset from that page and place/extract it
under the project root in this layout:

```text
project-root/
└── dataset/
    └── ogbl_ddi/
```

The main notebook uses the OGB loader with `dataset/` as its root; the loader
can download the official dataset there when it is not already present. The
enrichment script separately downloads the OGB mapping files it needs if they
are missing. In either case, run commands from the project root (the directory
containing this README and the notebooks).

## Run the workflow

1. Make sure `drugbank_filtered.csv` is in the project root.
2. From the project root, generate the enriched CSV files:

   ```bash
   python enrich_ogbl_ddi.py
   ```

   This step may take time because it performs external chemical-data lookups.
   The command-line options include `--dataset-dir` (default `dataset`) and
   `--output-dir` (default `.`).
3. Optionally inspect feature coverage and missing values:

   ```bash
   python report_generator.py
   ```

   The report reads `enriched_nodes.csv` and `enriched_edges.csv` from the
   current directory. Use `--input-dir PATH` to read them from another
   directory.
4. Open `HyperTuning.ipynb` in Jupyter or VS Code, select the environment
   with the required packages, and run the notebook from top to bottom. Its
   configuration and final run cells control the search and evaluation; results
   are saved under `Runs/`.

The main workflow can create the enriched files itself if
`enriched_nodes.csv` is missing, but running the enrichment command first makes
the data-preparation step explicit and allows `report_generator.py` to run
before model training.
