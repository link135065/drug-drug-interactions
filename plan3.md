# Cold-Start Evaluation Plan

## Goal

Add a cold-start experiment in `part2/cold_starts.py` to measure how well the
feature-driven GraphSAGE link predictor handles drugs excluded from model
fitting.
For each held-out drug, compare:

1. Features only (zero known interaction edges).
2. Features plus a small number of known interactions as graph context.
3. Features plus progressively more known interactions, up to 200 where data
   permits.

The study must distinguish held-out drugs whose targets are represented among
training drugs from drugs with target IDs unseen during training. It is an
inductive/few-shot graph experiment, not a clinical prediction system.

Use the fixed GraphSAGE settings selected for this run: dropout `0.15`,
learning rate `0.0051`, and batch size `65,536`.

## Cohorts and target-overlap strata

- Select 20 distinct drug nodes associated with each existing train,
  validation, and test positive-edge split, for 60 held-out nodes total.
- The three cohorts must be node-disjoint. Use a fixed seed and save the
  selected node IDs and selection metadata.
- Within each 20-node cohort, aim for 10 drugs with no protein targets and 5 drugs in each of these strata:
  - **Shared target:** at least one annotated target-protein ID is present on a
    non-held-out training drug.
  - **No shared target:** the drug has target annotations, but none of its
    target-protein IDs occur on a non-held-out training drug.
- These are target-overlap strata, not annotation-presence strata. Keep drugs
  with no target annotation in a separate `unannotated` category; do not call
  them novel-target drugs.
- Determine overlap against the non-held-out training pool, not against other
  held-out nodes. If the dataset cannot supply the requested counts, report
  the available counts and either reduce the cohort or mark the run
  insufficient; do not silently relabel or replace a stratum.
- The train-associated cohort is a diagnostic cold-start curve. Use the
  validation-associated cohort for model selection and reserve the
  test-associated cohort for the final evaluation.

## Constructing the cold-start data

The existing `part2` data protocols are edge splits, so merely removing a few
edges is not enough to make a node cold. For every selected node:

1. Remove **all** of its edges from the fitting positives and training
   message-passing graph, regardless of which original split contains them.
2. Do not use held-out nodes in training negative examples.
3. Restrict primary support and query pairs to one held-out drug and one
   non-held-out drug. Keep held-out-to-held-out pairs out of the primary
   metrics because neither endpoint is a known training drug.
4. Build a support pool from that node's original training-positive edges to
   non-held-out drugs. These edges are not used in model fitting.
5. Use the original validation positives as queries for the validation cohort
   and original test positives as queries for the test cohort. For the
   train-associated diagnostic cohort, split its original training positives
   into support and query edges. Never overlap a query edge with support.
6. At inference, use only the retained training graph plus the selected
   support edges. No other held-out-node edge may enter the graph.

For each positive query, construct a fixed set of negative partner drugs for
the same held-out node. Exclude all known positive interactions from negative
sampling, including positives withheld from the graph, to avoid false
negative labels. Reuse the same query and negative sets at every support
level.

## Support-edge curve

Evaluate nested support sets at `K = 0, 1, 2, 5, 10, 20, 50, 100, 200`:

- `K=0` is the features-only, no-context condition.
- For `K>0`, add exactly K real support interactions per eligible held-out
  node to the inference graph. The support edges provide message-passing
  context; they are already known and are never scored as queries.
- Make support sets nested so the K=2 set is contained in K=5, and so on.
  Repeat support selection with multiple seeds to show sensitivity to which
  interactions were revealed.
- A node must have at least K eligible support edges to contribute at K.
  Report the number of nodes and query edges at every K. Prefer one fixed
  eligible node population for the full curve when feasible; if populations
  differ by K, state that clearly.
- Report results separately for shared-target, no-shared-target, and
  unannotated groups, as well as an overall result. Keep the validation and
  test cohorts separate.

## Model and protein-vector changes

### Drug representations

- Train a feature-driven model, not an ID-embedding model. In `part2/models.py`,
  `features` mode already projects molecular/target inputs into the model's
  latent width without creating the per-drug `nn.Embedding` table.
- Do not use `embeddings` or `both` mode for the primary cold-start result:
  their drug-ID embedding rows are learned for the known node IDs and cannot
  provide a trained representation for a genuinely new drug.
- Keep the GraphSAGE layers and MLP edge decoder. At inference, extend the node
  feature rows and message-passing graph with the cold-start drugs and their
  selected support edges. Compute their representations from features and
  graph context using the already-trained model; do not randomly append
  trainable drug-ID rows.
- Use molecular fingerprints and their missing-data indicators as in the
  existing feature loader.

### Target-protein vectors

- Build the target-protein vocabulary using **non-held-out training drugs
  only**. This ensures a protein is classified as unseen if its ID was not
  observed on any drug available to the model during fitting.
- A shared target ID can use its trained target-protein embedding vector.
  Mean-pool multiple target vectors for a drug, and retain a target-present
  indicator for drugs with annotations.
- Do not allocate a fresh random embedding row to a novel target ID and treat
  it as meaningful: it receives no training signal. Map novel IDs to a
  dedicated `UNK` target vector instead. Train this vector by randomly
  replacing some known training target IDs with `UNK` during training, or
  explicitly run a molecular-only ablation if an unknown-target vector is not
  implemented.
- For the no-shared-target stratum, report that the `UNK` vector represents
  “target present but unseen,” not the identity or biology of the novel
  protein. A future extension could replace categorical protein IDs with
  fixed external protein representations, but that is outside this initial
  experiment.

## Training, validation, and test protocol

1. Load the selected split protocol and aligned node features using existing
   `part2` helpers.
2. Select cohorts and target strata before fitting; save their IDs, target
   overlap category, original split, and support eligibility.
3. Construct the fitting graph and labels after removing all edges touching
   any cold-start node. Fit the feature-driven GraphSAGE model using only the
   remaining training nodes and edges.
4. Select model settings/checkpoints using ordinary training and the
   validation cold-start cohort only. Do not use test cold-start metrics to
   tune the model, select K, or choose support samples.
5. For each validation/test support level, run inference with the same model
   weights and a graph containing only the permitted support edges.
6. Evaluate with Hits@20 and Hits@50, consistent with the existing
   `part2` evaluation. Also report per-node metrics or summaries so a few
   high-degree drugs do not hide poor performance on other held-out nodes.
7. Freeze all choices, then evaluate the test cohort once per final seed and
   support-sampling seed. Report mean and standard deviation.

## Implementation steps

1. Add `part2/cold_starts.py` with CLI/configuration for split protocol, seed,
   cohort size, target-stratum counts, support levels, and output directory.
2. Add deterministic cohort selection and target-overlap classification;
   fail clearly or report insufficiency if the requested 20-node strata
   cannot be formed.
3. Add a cold-start data structure holding fitting edges, context/support
   pools, positive queries, negative queries, cold node IDs, and stratum
   metadata.
4. Add leakage checks for node-disjoint cohorts, removed incident training
   edges, disjoint context/query pairs, and negative pairs that are not known
   positives.
5. Add training-only target vocabulary construction and `UNK` handling (or
   disable target vectors for an explicitly named molecular-only run).
6. Reuse the existing feature-mode GraphSAGE model, optimizer/loss patterns,
   and evaluator where possible. Do not duplicate model definitions or train
   GCN/ID-embedding variants in this experiment.
7. Build the inference graph separately for each nested support level, score
   the fixed query/negative sets, and write detailed per-node and aggregate
   results.
8. Add focused tests for cohort determinism/disjointness, target-overlap
   categorization, `UNK` mapping, leakage checks, nested support sets, and
   cold-node inference without drug-ID embeddings.
9. Document how to run the experiment and the meaning of each output column.

## Outputs and reporting

Save:

- A run configuration with split protocol and all random seeds.
- The selected node IDs and target-overlap categories.
- The support edges used for each node, K, and support-sampling seed.
- Per-node query counts and Hits@20/Hits@50 predictions or summaries.
- Aggregate metrics by split cohort, target-overlap stratum, and K.
- A summary of nodes excluded at each K for insufficient support edges.

Interpret the K curve alongside the two target strata. Shared-target results
measure cold-drug generalization when target vectors were learnable from
other training drugs. No-shared-target results measure the harder case where
the model has molecular features and an unknown-target signal, but no learned
vector for that protein's identity.

## Out of scope

- Fine-tuning the model on the support edges in the initial experiment.
- Adding per-drug learned embeddings to the cold-start model.
- Claiming biological meaning for learned categorical target-ID vectors.
- Using held-out test results for model or hyperparameter selection.
- Using DDI descriptions or other edge-label metadata as model features.
