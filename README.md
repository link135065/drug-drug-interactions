Probably need to write a list of imports for pip to install before running the notebook.



## bradenTemp 12/2
```
    EMB_DIM = 128  
    DROPOUT = 0.3  
    LR = 0.005
    BATCH_SIZE = 65536
    EPOCHS = 20
```
Best Valid Hits@20: 0.4950
Final Test Hits@20 (at best validation): 0.1116
Test ROC-AUC (at best validation): 0.9962
Test average precision (at best validation): 0.9965

## bradenTemp 12/3
```
    EMB_DIM = 128 
    DROPOUT = 0.6  
    LR = 0.005
    BATCH_SIZE = 65536
    EPOCHS = 100
```
Best Valid Hits@20: 0.6044
Final Test Hits@20 (at best validation): 0.4635
Test ROC-AUC (at best validation): 0.9983
Test average precision (at best validation): 0.9986


## Notes from AI:
### Enrichment of node features:
- SMILES fields look swapped. As I know Wikidata's properties, P233 is canonical SMILES and P2017 is isomeric. PubChem has also renamed its SMILES fields, so check that canonical_smiles isn't mostly empty.
- Skip enriched_edges.csv for features. Its descriptions column has the leakage problem above.


## data report 12/7

================================================================================
DATASET REPORT
================================================================================

Node Statistics
----------------------------------------
Rows: 4,267
Columns: 10
Memory: 2.71 MB

Chemical Coverage
----------------------------------------
name_present                   100.00%
smiles_present                  85.28%
canonical_smiles_present        39.75%
inchi_present                   85.28%
inchikey_present                85.28%
pubchem_present                 84.67%

Edge Statistics
----------------------------------------
Rows: 1,067,910
Columns: 7
Memory: 405.8 MB

Graph Statistics
----------------------------------------
num_nodes: 4267
num_edges: 1067910
density: 0.11733326477328875
degree: {'mean': 500.5437075228498, 'median': 446.0, 'max': 2234, 'min': 1}

Missing Value Summary
----------------------------------------
NODE node_id                0.00% missing
NODE drugbank_id            0.00% missing
NODE name                   0.00% missing
NODE pubchem_cid           15.33% missing
NODE isomeric_smiles       14.72% missing
NODE canonical_smiles      60.25% missing
NODE inchi                 14.72% missing
NODE inchikey              14.72% missing
NODE target_proteins       47.81% missing
NODE transporter           83.71% missing
EDGE source_node_id         0.00% missing
EDGE target_node_id         0.00% missing
EDGE source_drugbank_id     0.00% missing
EDGE target_drugbank_id     0.00% missing
EDGE source_name            0.00% missing
EDGE target_name            0.00% missing
EDGE descriptions           0.00% missing

Report written to dataset_report.json