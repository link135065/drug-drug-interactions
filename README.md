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