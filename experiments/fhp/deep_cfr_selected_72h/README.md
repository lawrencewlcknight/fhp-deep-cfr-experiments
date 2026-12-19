# Experiment 13: selected Leduc Deep CFR configuration on FHP for 72 hours

This experiment transfers the **actual configuration of completed Leduc
Experiment 33** (`exp33-compact36h-160c51c-r1-train`) directly to the canonical
FHP game. The initial experiment runs **seed 1234 only**, for **72 cumulative
solver hours**. Seeds **2025, 31415, 27182 and 16180** are deferred until the
initial result has been reviewed; they will start independently from scratch
if requested. The launcher defaults to a single seed.

`leduc_exp33_reference.json` records the source run's configuration, metadata
digest, core source hashes and package versions. It was extracted from its
downloaded `seed_1234/experiment_metadata.json`. The resolved Linux dependency
lock is copied unchanged into `requirements-cloud.txt`. Training uses CPU
PyTorch 2.8.0, NumPy 1.26.4 and OpenSpiel 1.6.3, matching that Leduc run.

## Learning configuration

| Setting | Value |
| --- | --- |
| Advantage networks | Eight width-32 residual LayerNorm centred-advantage layers |
| Average-policy network | Two width-32 MLP layers |
| Traversals | 320 per player per iteration |
| Advantage fitting | 200 updates/player/iteration; minibatch 2,048 |
| Average-policy fitting | 200 updates every 10 iterations; minibatch 1,024 |
| Optimiser | Adam, constant learning rate 0.004 |
| Advantage reinitialisation | Disabled; retain weights and optimiser state |
| Target processing | Standardise, epsilon 1e-6; no target clipping |
| Advantage replay sampling / policy weighting | Uniform / uniform |
| Replay capacity | Five million records in each of three compact reservoirs |
| Execution | Sequential traversals; eight Torch threads |

The FHP solver uses the same network implementations as the recorded Leduc
run. Input dimensions follow the game: **190 raw OpenSpiel information-state
values**, stored as float32. There is no added hand-strength encoder or width
adaptation. The FHP repository's existing compact batched learner is reused.
Replay payload at full occupancy is 11.64 GB (about 10.84 GiB), excluding
checkpoint copies, runtime overhead and model/optimiser state.

The transferred dictionary changes only game identity, experiment identity and
game-specific diagnostics. Exact full-tree exploitability is disabled for FHP;
Leduc's equilibrium-value target and exploitability threshold are removed.
The diagnostic interval remains 25 iterations, with normal policy fits every
10 iterations. Training uses **50-iteration blocks**, just as Experiment 33,
so block ends introduce no extra fits or diagnostic random draws. The former
1,050-iteration limit from the archived FHP transfer is not used as a stop rule.

## Time, snapshots and evaluation

The 72-hour clock includes traversal, advantage fitting, scheduled average-policy
fitting and routine solver diagnostics. It excludes snapshot/checkpoint I/O,
sampled opponent evaluations, cloud uploads and setup. Stop at the first complete
50-iteration block crossing 72 hours; record the actual overshoot.

This is Experiment 33's clock convention. **Experiments 10/12 excluded their
policy-fitting time from their 72 active hours.** Use their total training time
(active plus policy fitting), alongside nodes and iterations, for comparisons;
the headline 72-hour labels do not mean equal total learner compute.

Export a freshly fitted average policy at the first block, the first block
crossing each half-hour boundary, iteration 1,050, the first block crossing
15 million nodes, and the endpoint. Evaluate each exported policy against the
same five rule agents and two diagnostic opponents as Experiments 10/12,
using 1,000 duplicate-deal pairs per opponent and base seed 928371.
Evaluation preserves all training RNG states. Winnings are **not exploitability**.
These ordinary MLP snapshots are compatible with the existing FHP loaders and
can subsequently be compared directly against Experiments 10/12.

## Resources and recovery

Use **one standard `n2-highmem-8` VM for seed 1234**: eight
vCPUs, 64 GB RAM and a 200 GB `pd-balanced` boot disk. These match the
resources of the completed FHP Experiments 10/12, including the 8,000 CPU milli
and 60,000 MiB Batch requests. The 168-hour task cap allows setup, persistence,
evaluation and stopping-block overhead; it is not the training budget.
Automatic retries are disabled.

Future Batch jobs and VMs default to **`us-central1`**. Outputs remain in
`gs://praxis-citron-391817-fhp-deep-cfr-results`, a regional **`europe-west1`**
bucket in project `praxis-citron-391817`, using the existing
`fhp-deep-cfr-runner` service account. Compute and storage locations are separate.
Jobs already launched in `europe-west1` retain their original location.

Full recovery checkpoints contain networks, Adam states, replay records,
reservoir counters, RNG states, clock state and output indexes. Save initially,
every two solver hours at the next block boundary, and at the endpoint.
Recovery files use pickle protocol 5 to avoid legacy NumPy binary-to-text
encoding overhead; tensor values and replay precision are unchanged.
Memory observations are logged every 30 seconds, including during checkpointing.
Lightweight progress uploads occur after every block; full checkpoints upload
when replaced. Initial checkpoints are untrained recovery states.

Resume uses the same output prefix and immutable source digest, reinstalls the
recorded dependency lock, and validates source, runtime, seed, game, learning
and recording settings. Its 72-hour target remains cumulative. Artifact indexes
are rebuilt from the restored checkpoint; unreferenced files from an interrupted
later block are not experimental results. Do not run two recoveries for one seed
concurrently. Fresh runs atomically claim their output prefixes.

## Prepare, validate and launch

From the repository root, with Python 3, Git and an authenticated `gcloud`
installation, the following starts a **new** seed-1234 run. The existing run
`fhp-exp13-seed1234-72h-20261219-030824` was already launched; submitting this
block creates a separate run with a separate 72-hour budget.

```bash
(
set -euo pipefail
FHP_RUN_ID="fhp-exp13-seed1234-72h-$(date -u +%Y%m%d-%H%M%S)"
FHP_LOCAL="outputs/$FHP_RUN_ID"
FHP_REMOTE="gs://praxis-citron-391817-fhp-deep-cfr-results/$FHP_RUN_ID"

python3 gcp/deep_cfr_selected_fhp_72h_batch.py \
  --seeds 1234 \
  --region us-central1 \
  --source-archive "$FHP_LOCAL/source.tar.gz" \
  --source-uri "$FHP_REMOTE/source/source.tar.gz" \
  --output-uri "$FHP_REMOTE" \
  --output "$FHP_LOCAL/train.json"

gcloud storage cp --if-generation-match=0 \
  "$FHP_LOCAL/source.tar.gz" "$FHP_LOCAL/train.json" "$FHP_REMOTE/source/"

gcloud batch jobs submit "$FHP_RUN_ID" \
  --project praxis-citron-391817 --location us-central1 \
  --config "$FHP_LOCAL/train.json"
)
```

The builder prepares files only. Its archive contains committed repository
source plus this experiment's files and the tested replay-loader fix, excluding
unrelated working-tree changes.
The embedded source manifest and archive digest record exactly what is deployed.
The worker installs the frozen dependencies and runs the regression tests before
training. With the project dependencies installed, those tests can also be run
locally with `python3 -m pytest tests/test_selected_fhp_72h.py tests/test_replay.py -q`.

Use `--source-sha256 DIGEST` instead of `--source-archive` to reuse a prepared
archive. Use `--kind smoke` and a distinct output prefix for a reduced one-seed
test, or `--kind pilot` for one complete block at production settings. For
recovery add `--resume`, optionally `--seeds 2025,31415`, and submit under a new
job name while retaining the original output URI and source digest.

The initial production invocation selects seed 1234 by default. A later
four-seed extension must explicitly pass `--seeds 2025,31415,27182,16180` and
use a new output prefix. It can reuse the initial run's frozen source archive;
the external job generator controls task selection. No four-seed extension is
submitted automatically.

The first five-worker job, `fhp-exp13-selected72h-20261219-021918`, was cancelled
at the user's request to stage the study. Its single-worker resume attempt,
`fhp-exp13-seed1234-72h-20261219-025825`, failed while loading the empty initial
replay buffers. The loader now uses the same empty-buffer fix as the Leduc
repository, with an initial-checkpoint regression test. No saved trained
checkpoint was available. The fresh single-worker run is
`fhp-exp13-seed1234-72h-20261219-030824`, using a new immutable source archive
and its own output prefix, with a full 72-hour budget for seed 1234.
Partial outputs from the cancelled and failed jobs are retained as historical
artifacts, not completed experimental results.

The regression tests compare uninterrupted versus blocked/reloaded FHP learning
across all five seeds, including replay replacement, optimiser state and RNGs.
They also cover the fixed budget, fresh-policy exports, evaluation isolation,
snapshot interoperability and VM allocation. Reduced tests do not establish
72-hour policy quality. Every cloud worker runs the experiment tests before
training; the Git-only archive-generation test is skipped in extracted source.

## Outputs

- `experiment_metadata.json`: full configuration, reference provenance, game,
  software hashes, clock definition and status.
- `training_diagnostics.csv`: 25-iteration coordinates, policy fit counts/losses
  and replay occupancy; no fabricated exact exploitability values.
- `checkpoint_curves.csv`, `analysis/checkpoint_metrics.json` and
  `policy_inventory.json`: evaluated snapshots with actual time/node coordinates.
- `snapshots/` and `analysis/evaluations/`: playable policies and full match results.
- `training_summary.json`: current status and latest evaluated policy.
- `checkpoints/latest.pt` and `latest.json`: last recoverable learner state.
- `environment_requirements.txt`, `cloud_source.json`,
  `experiment13_source_manifest.json`, `memory_usage.jsonl` and
  `resource_usage.txt`: execution and resource evidence.
