# Hyperparameter Search Plan

## Goal

Compare the existing GCN and GraphSAGE models with three node-input settings:

1. Learned embeddings only.
2. Node features only.
3. Learned embeddings plus node features.

The feature comparison starts with molecular fingerprints derived from the
available SMILES CSV. Protein-target IDs are included as an add-on to the
features and combined settings, as described below. Do not use drug names, DDI
descriptions, or other edge metadata as model features.

### Protein target-ID feature add-on

- Read the `target_proteins` column from `enriched_nodes.csv` and align IDs to
  OGB node IDs. Empty and literal `missing` values mean that the node has no
  annotated target; they do not create an ID in the vocabulary.
- Build a deterministic, sorted protein-ID vocabulary with index 0 reserved
  for padding. Nodes with multiple IDs keep a padded list of IDs rather than
  expanding the node-feature matrix or creating a one-hot vector.
- In the model's `features` and `both` paths, look up each ID in a trainable
  32-dimensional embedding table and mean-pool each node's target embeddings.
  Concatenate a target-present flag so an unannotated node remains distinct
  from a node whose pooled embedding happens to be zero. The result is a
  fixed-width 33-value add-on for every node, including nodes with no targets.
- `embeddings` remains unchanged and does not use target annotations. The
  existing three input settings remain the only settings; targets are not a
  separate mode. The search still has 60 trials across both split protocols.
- The target embedding table is trained jointly with the GNN, so target IDs
  acquire task-specific representations without assuming that their strings
  have sequence or chemical meaning. Checkpoints retain the vocabulary and
  embedding dimension needed to interpret their learned rows.
- This changes the internal projection width for `features` and `both`, not
  the number of nodes or edge examples. Validate deterministic vocabulary
  assignment, multiple-ID mean pooling, missing-target handling, fixed output
  shapes, and gradient flow through the target embedding table.

## Agreed search design

- Use random search.
- Search all six combinations of model and input setting on both split
  protocols, with 5 trials per model/input/split (60 trials total).
- Keep the learned embedding width at 128 and the maximum training duration at
  100 epochs.
- Use the data-informed, per-model/input hyperparameter ranges below; sample
  learning rates log-uniformly and truncate them to five decimal places.
- Keep each model's native decoder: dot product for GCN and MLP for GraphSAGE.
  Results compare complete model configurations, not encoder architecture
  alone.
- Run the official OGB split unchanged, using training-only message-passing
  adjacency and OGB validation/test negatives. Use Hits@20 for model selection
  and also report Hits@50.
- Also run the notebook's seeded `get_random_split` protocol. It deduplicates
  undirected edges from `data.edge_index` (the OGB graph's training positives)
  and divides them using the train/validation/test proportions from the OGB
  split counts, which yields approximately 80/10/10. Generate random-split
  validation/test negatives from all positives in that source graph and use
  Hits@20 for model selection; also report Hits@50.
- Evaluate after epoch 1 and every 5 epochs. Keep the checkpoint with the best
  validation Hits@20 and stop after three consecutive validation checks without
  improvement, subject to the 100-epoch maximum.
- Do not use test metrics during hyperparameter selection. After configurations
  are frozen, evaluate selected configurations on test for 3-5 seeds and report
  mean and standard deviation separately for each split protocol.

## Data-informed follow-up search ranges

The first search's `trials.csv` suggests trying narrower, separate ranges for
each model/input pair in a follow-up search. These are starting ranges based on
five trials per pair and one seed, not confirmed optima. Sample learning rates
log-uniformly within the indicated bounds and dropout in 0.01 increments.

| Model/input | Dropout | Learning rate | Batch sizes |
|---|---:|---:|---:|
| GCN / embeddings | 0.10-0.50 | 0.0002-0.0015 | 16,384; 32,768 |
| GCN / features | 0.50-0.75 | 0.0002-0.0006 | 16,384 |
| GCN / both | 0.10-0.70 | 0.0001-0.0020 | 32,768; 65,536 |
| GraphSAGE / embeddings | 0.15-0.55 | 0.0002-0.0010 | 16,384; 32,768 |
| GraphSAGE / features | 0.50-0.75 | 0.0003-0.0015 | 16,384 |
| GraphSAGE / both | 0.10-0.40 | 0.0003-0.0060 | 16,384; 32,768; 65,536 |

## Split protocols and implementation plan

The random protocol will follow `get_random_split` in `final_project.ipynb`,
not the separate 80/20 split in `temp.py`. That notebook loads OGB's graph
`data.edge_index`, which contains the official training positives, removes
duplicate undirected pairs, and randomizes those pairs with seed 42. It derives
the random train/validation/test proportions from the official split counts;
for this dataset the result is approximately 80/10/10 of the OGB training
graph. It generates validation and test negatives from all positives in that
source graph. The implementation will seed both Torch and Python's RNG locally
so the permutation and PyG-sampled negatives are reproducible; it will also
ensure each negative set has the same number of pairs as its positives. It does
not repartition OGB's official validation or test positives.

Each split protocol gets a separate model run, not a graph formed by merging
the two protocols. Both use the same six model/input combinations and features.
The benchmark protocol keeps OGB's candidate negatives; the random protocol
keeps the notebook's generated negatives. Report Hits@20 and Hits@50, while
selecting search checkpoints independently by validation Hits@20.

### Implementation steps

1. Add a shared split-data type for train/validation/test positives and
   negatives, the training adjacency, split name, and split seed.
2. Keep the official OGB loader unchanged behind an adapter. Add a deterministic
   random adapter that mirrors the notebook: deduplicate the OGB graph's
   undirected training edges, partition by the official split proportions, and
   generate validation/test negatives from all source positives.
3. Keep message passing limited to each split's training positives. Ensure
   training negative sampling excludes only that split's training positives;
   validation/test positives must not be used by the training sampler. Some
   held-out positives may therefore be sampled as training negatives.
4. Run 5 trials for each model/input/split combination. Add the split name and
   split seed to trial rows, logs, and checkpoint paths so results cannot
   overwrite one another.
5. Extend final evaluation to select and test the best configuration
   independently per split. Report Hits@20 and Hits@50 for both protocols,
   select by Hits@20, and do not use test scores during tuning.
6. Reuse the existing feature matrix and model input modes. Add target-protein
   ID parsing and pooling as an augmentation of the `features` and `both`
   paths; do not introduce a new input mode.

### Additional validation checks

- Confirm the random split reproduces the notebook's partition for the same
  split seed and has no undirected positive-edge overlap across train,
  validation, and test.
- Confirm each protocol's message-passing graph contains training positives
  only and its negatives contain no known source positive pair or self-pair.
- Check that both split protocols run all six model/input combinations and
  five trials per combination, writing distinguishable rows, logs, and
  checkpoints.
- Verify validation Hits@20 alone selects checkpoints and triggers early
  stopping for both protocols, while Hits@50 is also recorded at each
  validation/test evaluation; neither protocol uses test scores during tuning.


## File Structure
1. **Make new folder called `part2` which all files will go into**
2. **Create Importable models**
    - copy models from `temp.py` and `bradenTemp.py` into new files within the folder
    - have them use the same neg edge sampling and data split

## Implementation sequence

1. **Make model definitions import-safe.** The GraphSAGE script currently loads
   data and starts training at import time. Put the GCN and GraphSAGE model
   definitions behind a side-effect-free import path, while retaining the
   existing scripts as runnable entry points.
2. **Prepare node-feature matrices.**
   - Align each SMILES record to the OGB node ID; validate coverage and
     duplicate IDs.
   - Parse SMILES and generate a fixed Morgan fingerprint representation.
     Add RDKit as a project dependency if it is not already available.
   - Represent missing structures explicitly and record feature coverage.
   - Align target-protein IDs to the same node order and create padded ID lists
     for the learned embedding and mean-pooling path above.
3. **Support all input settings in both models.**
   - Embeddings only: trainable 128-dimensional drug-node embeddings.
   - Features only: project Morgan and pooled target-protein features to the
     model's latent width; do not create a learned drug-node embedding table.
   - Embeddings plus features: combine the learned drug-node embedding and
     projected Morgan/target-protein feature vector.
   - Tune GraphSAGE dropout in its existing encoder and decoder layers. Add
     dropout after GCN's first convolution so dropout is tunable there too.
4. **Create `hyperparameter_search.py`.** It should support `benchmark`,
   `random`, and `both` split selection. For both protocols, run 5 trials for
   each of the 6 model/input combinations (60 trials total), evaluate on
   validation only, and save split name/seed, trial settings, best epoch, best
   validation score, and checkpoint location. Log elapsed time for every epoch
   and the total run duration.
5. **Run final evaluations.** Select configurations independently using each
   split's validation results, freeze them, then evaluate each split's test
   set once per selected configuration and seed. Report mean and standard
   deviation separately by split.

## Validation checks

### Data and split

- Confirm node IDs are in `[0, num_nodes)` and every feature matrix has exactly
  one row per OGB node in the correct node-ID order.
- Check feature dimensions, finite numeric values, duplicate IDs, missing
  values, and feature coverage before training.
- Verify train, validation, and test positive edge shapes and counts.
- Confirm neither orientation of a validation or test positive occurs in the
  training message-passing adjacency.
- For the random protocol, verify the deduplicated source-edge count and
  80/10/10 proportions match the notebook function for a fixed seed.
- Verify training negatives contain no self-pairs or known source positives;
  verify benchmark validation/test candidates use OGB negatives and random
  validation/test candidates use generated negatives.

### Model inputs and outputs

- For each model, smoke-test embeddings-only, features-only, and combined
  inputs.
- Check that target-ID indices align with the OGB node order, padding and
  missing annotations pool to zero with a presence flag of zero, and multiple
  target embeddings are mean-pooled with gradients reaching the embedding
  table.
- Check that feature-only mode has no learned node-embedding table and that
  combined mode uses both sources.
- Confirm node-embedding and edge-score shapes are correct and scores/losses
  remain finite for a small training step.
- Confirm importing model definitions does not download data, start training,
  or alter global runtime state.

### Search and evaluation

- Check sampled hyperparameters stay within the agreed ranges and that the
  runner schedules 5 trials for each model/input combination on each split.
- Confirm each protocol uses one fixed split and candidate-negative set across
  its trials, with distinct split names/seeds in outputs and checkpoints.
- Confirm validation Hits@20 alone selects checkpoints and triggers early
  stopping for both protocols, and Hits@50 is recorded alongside it; test
  evaluation must not run during search.
- Verify each selected configuration is evaluated on its corresponding test
  split only after tuning is frozen, for each final seed.
- Save enough metadata to reproduce each trial and calculate final
  mean/standard deviation.
- The optional `part2/evaluate_checkpoints.py` utility can annotate every
  available search checkpoint with test Hits@20, Hits@50, and the
  validation-minus-test Hits@20 gap. These per-trial test scores are for
  overfitting diagnostics only and must not be used to select configurations
  or tune ranges; missing checkpoints are reported without changing that run's
  CSV.

## Out of scope for the initial search

- Protein sequence or biochemical representations of target proteins; the
  current feature uses categorical target IDs only.
- Changing the official split or evaluator between trials.
- Tuning embedding width, fingerprint type, or epoch maximum.
- Using DDI-description text or edge-level metadata as predictive features.
- Adding split protocols beyond the official OGB split and the notebook's
  seeded random split.
