# OGBL-DDI Link-Prediction Project Plan

## Goal

Build a reproducible link-prediction study on OGBL-DDI. The main question:
**do drug-level features (targets, enzymes, transporters, chemistry) improve on
an embedding-only GNN baseline?** The task is to rank drug pairs by whether
they have a known interaction. It is research only, not a clinical tool.

## Minimum deliverable and deadlines

| Milestone | Required | Due |
| --- | --- | --- |
| Corrected, reproducible baseline | Yes | TBD |
| Audited feature set | Yes, at least one | TBD |
| Ablation table over multiple seeds | Yes | TBD |
| Final report | Yes | TBD |
| Stretch comparisons | No | TBD |

## Dataset facts

- 4,267 drug nodes.
- 1,067,911 unique training interactions, stored as 2,135,822 directed edges in
  `edge_index`.
- 133,489 validation positives and 133,489 test positives.
- Use the official OGB split, which is based on drug protein targets. We will
  not construct our own protein split. A random split, if added, is reported
  separately and is not comparable with official results.

## Repository starting point

- `final_project.ipynb`: dataset inspection and an in-notebook GraphSAGE run.
- `bradenTemp.py`: a more developed GraphSAGE attempt. Check its data variables
  and graph construction before relying on it.
- `temp.py`: GCN example with a random split. Keep it separate from the
  official benchmark.
- `enrich_ogbl_ddi.py`: adds DrugBank IDs, names and structures. Audit before
  using its output as model input.
- `dataset/ogbl_ddi/`: dataset and mapping files.

## Phase 1: Data pipeline

1. Load the graph, official splits and node-to-DrugBank mapping with OGB's
   loader. Resolve paths relative to the project.
2. Build message-passing adjacency from training positives only, in both
   directions.
3. Check node ID ranges, tensor shapes, and that no validation or test positive
   appears in the training adjacency in either direction.
4. Sample training negatives by rejecting self-pairs and **training positives
   only**. Do not use validation or test labels during training.
5. Use OGB's supplied negatives for validation and test.

**Done when:** a fresh run loads local data, prints validated counts and passes
the leakage check.

## Phase 2: Baselines

**Non-neural:** score pairs with common neighbors and Adamic-Adar on the
training graph.

**Embedding-only GNN:** one learned embedding per drug, two-layer GraphSAGE,
element-wise product with an MLP decoder, binary cross-entropy with logits.

| Setting | Initial value |
| --- | --- |
| Embedding dimension | 128 |
| Dropout | 0.3 and 0.6, chosen on validation |
| Learning rate | 0.005 |
| Batch size | 65,536 |
| Maximum epochs | 100 (extend if validation is still rising) |
| Evaluation interval | Epoch 1, then every 5 |

- Make all settings and the seed explicit in a configuration.
- During training, evaluate **validation only**. Save the checkpoint with the
  best validation Hits@20.
- Run test once per seed, using that checkpoint, after all choices are frozen.
- Historical reference: validation Hits@20 0.6044, test 0.4635. Record which
  dropout and code version produced it. Treat it as unverified until
  reproduced.

## Phase 3: Features

1. Collect targets, enzymes and transporters if a source is available and its
   license allows this use. Add molecular fingerprints from SMILES.
2. Align feature rows with node IDs and add missing-data indicators.
3. Report coverage, missing values, duplicates and lookup source per field.
4. Record source versions and access dates. External sources may be newer than
   the benchmark; state this as a limitation.
5. Verify SMILES semantics, including the Wikidata P233/P2017 mapping and
   PubChem's field names.
6. Never use `ddi_description.csv.gz` text or the `descriptions` column of
   `enriched_edges.csv` as features.

**Done when:** coverage is summarized and the baseline still runs without
enrichment files.

## Phase 4: Core experiments

Change one thing at a time. Keep split, candidates and evaluator fixed.

1. Embeddings only (baseline).
2. Baseline with each batch's positives removed from message passing, in both
   directions.
3. Features only.
4. Embeddings plus features, adding feature groups one at a time (proteins,
   then fingerprints).

Use 3 to 5 seeds during development and ideally 10 for final results.

**Run table:** run ID, seed, feature set, settings, best epoch, validation
metrics, test metrics (final runs only), checkpoint path.

## Phase 5: Reporting

- Primary metric: OGB Hits@20. Also report Hits@50 and Hits@100 by setting
  `evaluator.K`, then reset it to 20.
- Report mean and standard deviation across seeds.
- State the split, external data used, and its limitations.
- ROC-AUC and average precision are optional secondary diagnostics. But are not helpful for this study

## Stretch goals

Only after the core table is complete:

- Dot-product decoder.
- GCN encoder.
- Wider search over dimensions, learning rates and batch sizes, selected on
  validation only.

## Coding order

1. Loader, mapping and leakage checks.
2. Non-neural baselines.
3. GraphSAGE baseline.
4. Feature collection and audit.
5. Core experiments.
6. Freeze choices, run test, write up.

## Out of scope

- Clinical recommendations or safety claims.
- Interaction-description text as a feature.
- Custom protein-based splits.