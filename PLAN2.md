# Hyperparameter Search Plan

## Goal

Compare the existing GCN and GraphSAGE models with three node-input settings:

1. Learned embeddings only.
2. Node features only.
3. Learned embeddings plus node features.

The feature comparison starts with molecular fingerprints derived from the
available SMILES CSV. Protein-target features can be added later and evaluated
with the same protocol. Do not use drug identifiers, names, DDI descriptions,
or other edge metadata as model features.

## Agreed search design

- Use random search.
- Search all six combinations of model and input setting.
- Run 5 trials per combination (30 trials total).
- Keep the learned embedding width at 128 and the maximum training duration at
  100 epochs.
- Sample dropout uniformly from 0.1 through 0.8.
- Sample learning rate log-uniformly from `1e-4` through `1e-2`.
- Choose batch size from 16,384, 32,768, or 65,536.
- Keep each model's native decoder: dot product for GCN and MLP for GraphSAGE.
  Results compare complete model configurations, not encoder architecture
  alone.
- Use the official OGB split, training-only message-passing adjacency, OGB
  validation/test negatives, and Hits@20 as the primary selection metric.
- Evaluate after epoch 1 and every 5 epochs. Keep the checkpoint with the best
  validation Hits@20 and stop after three consecutive validation checks without
  improvement, subject to the 100-epoch maximum.
- Do not use test metrics during hyperparameter selection. After configurations
  are frozen, evaluate selected configurations on test for 3-5 seeds and report
  mean and standard deviation.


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
   - When protein-target data is available, align it to the same node order and
     encode targets as a node-by-target multi-hot matrix with missingness
     tracked separately.
3. **Support all input settings in both models.**
   - Embeddings only: trainable 128-dimensional node embeddings.
   - Features only: project the feature vector to the model's latent width;
     do not create a learned node-embedding table.
   - Embeddings plus features: combine the learned embedding and projected
     feature vector.
   - Tune GraphSAGE dropout in its existing encoder and decoder layers. Add
     dropout after GCN's first convolution so dropout is tunable there too.
4. **Create `hyperparameter_search.py`.** It should load one fixed official
   split, run the 30 trial configurations, evaluate validation only, and save
   the trial settings, seed, best epoch, best validation score, and checkpoint
   location in a results table.
5. **Run final evaluations.** Select configurations using validation results,
   freeze them, then evaluate test once per selected configuration and seed.
   Report the mean and standard deviation across seeds.

## Validation checks

### Data and split

- Confirm node IDs are in `[0, num_nodes)` and every feature matrix has exactly
  one row per OGB node in the correct node-ID order.
- Check feature dimensions, finite numeric values, duplicate IDs, missing
  values, and feature coverage before training.
- Verify train, validation, and test positive edge shapes and counts.
- Confirm neither orientation of a validation or test positive occurs in the
  training message-passing adjacency.
- Verify training negatives contain no self-pairs or training positives;
  verify validation/test candidates use OGB-provided negatives.

### Model inputs and outputs

- For each model, smoke-test embeddings-only, features-only, and combined
  inputs.
- Check that feature-only mode has no learned node-embedding table and that
  combined mode uses both sources.
- Confirm node-embedding and edge-score shapes are correct and scores/losses
  remain finite for a small training step.
- Confirm importing model definitions does not download data, start training,
  or alter global runtime state.

### Search and evaluation

- Check sampled hyperparameters stay within the agreed ranges and that the
  runner schedules 5 trials for each of the 6 model/input combinations.
- Confirm all trials use the same official split, evaluator, and candidate
  negatives.
- Confirm validation Hits@20 alone selects checkpoints and triggers early
  stopping; test evaluation must not run during search.
- Verify the selected configuration is evaluated on test only after tuning is
  frozen, for each final seed.
- Save enough metadata to reproduce each trial and calculate final
  mean/standard deviation.

## Out of scope for the initial search

- Protein-target feature collection; add it after a source is available and
  audited.
- Changing the official split or evaluator between trials.
- Tuning embedding width, fingerprint type, or epoch maximum.
- Using DDI-description text or edge-level metadata as predictive features.
- using different split methods
