# Experiment 14: Deep CFR with SD-CFR Experiment 6 components

Run **seed 1234 for 72 cumulative solver hours** using the shared learning and
execution settings from FHP SD-CFR Experiment 6. Use the original **183-feature
suit-canonical player representation**. Rich AE/hand-strength features are
reserved for a future experiment. This is a selected configuration transfer,
not a paper replication or an already-established best Deep CFR result.

`sd6_reference.json` freezes the SD-CFR configuration, feature contract, actor
settings and hardware, with hashes of the source configuration files. It also
records the active average-policy settings from selected Leduc Deep CFR
Experiment 33. The same policy settings were present but unused in SD-CFR.

| Setting | Value |
| --- | --- |
| Inputs to all three networks | Original 183-feature suit-canonical player information |
| Advantage networks | One per player; eight width-32 residual LayerNorm centred-advantage layers |
| Average-policy network | Two width-32 MLP layers |
| Traversals | 320 total per player per iteration, split 40 per actor across eight actors |
| Advantage fitting | 200 updates/player/iteration; minibatch 2,048 |
| Policy fitting | 200 updates every 10 iterations; minibatch 1,024 |
| Optimiser | Adam; fixed learning rate 0.004; retain weights and Adam state |
| Advantage targets | Batch standardisation, epsilon 1e-6; iteration-weighted regression; no clipping |
| Replay sampling / average-policy weighting | Uniform / uniform |
| Replay capacity | Five million records each in two advantage reservoirs and one strategy reservoir |
| Execution | Eight Ray traversal actors; central training; one Torch thread per process |

The 263-value full-state/critic layout listed in the encoder's metadata is
provenance only; neither a critic nor opponent private information is used.

The new solver is conventional **Deep CFR**: workers collect non-traverser
strategy observations as well as traverser advantage observations, and the
central learner trains an average-policy network. It does not use SD-CFR's
historical-network mixture or archive. Actors do no reservoir sampling or
training. Every sample reaches the central learner, which merges in worker
index order, advantage rows then strategy rows for each worker. Player 1's
traversals see player 0's just-completed advantage update. Actor RNG streams
use Experiment 6's `(run seed, iteration, player, worker)` seed scheme.

All three reservoirs use the original lossless two-bit feature codec:
46 feature bytes + 4 iteration bytes + 12 target bytes per row. Their combined
full data payload is **930 MB (0.87 GiB)**. Targets and network calculations
remain float32. This is not a total VM memory estimate: actor processes,
minibatches, runtime services and checkpoint copies add overhead.

Compared with Deep CFR Experiment 13, this changes raw 190-value inputs to the
183-value structured representation, adds parallel traversal, packs replay,
and uses Experiment 6's hardware/threading. It is therefore not a one-factor
representation ablation. The average-policy architecture and fitting schedule
remain those of selected Leduc Deep CFR Experiment 33.

## Budget, evaluation and recovery

The 72-hour clock includes traversal, advantage fitting, scheduled policy
fitting and routine diagnostics. It excludes setup, policy evaluation,
checkpoint I/O and cloud uploads. Stop at the first complete 50-iteration
block crossing the budget and record the overshoot. Each block ends with a
freshly fitted average policy. This follows Deep CFR Experiment 13's clock;
Experiments 10/12 excluded their policy-fitting time from their active clocks.

Save lightweight policies after the first block, at half-hour crossings,
iteration 1,050, the first block crossing 15 million nodes, and the endpoint.
Evaluate against the same five rule agents and two diagnostic opponents as
Experiments 10/12 and 13: 1,000 duplicate-deal pairs/opponent, base seed 928371.
Evaluation preserves training RNG state. Winnings are not exploitability.
Snapshots carry their encoder metadata and are supported by both existing
average-policy loaders and the pairwise evaluation tool.

Save full recovery checkpoints initially, every two solver hours at the next
block boundary, and at the endpoint. They include all networks, Adam states,
packed replay, reservoir counters, RNGs, actor seed/merge contract, clock state
and artifact indexes. Recovery requires identical source, dependencies,
configuration, seed and feature contract. Actors are reconstructed from the
central state; their next phase is deterministically seeded. Resume keeps the
cumulative 72-hour target. Automatic Batch retries are disabled.

## Resources

One **`n2-standard-16` VM: 16 vCPUs, 64 GB RAM, 200 GB `pd-balanced` disk**,
matching SD-CFR Experiment 6. Batch requests 16,000 CPU milli and 60,000 MiB.
The task cap is seven days to allow evaluation and persistence overhead.

Compute: **`us-central1`**, project **`praxis-citron-391817`**.
Outputs: **`gs://praxis-citron-391817-fhp-deep-cfr-results`**, a regional
**`europe-west1`** bucket. These are independent settings.
The dependency lock is retained from completed Leduc Deep CFR Experiment 33
and FHP Deep CFR Experiment 13 (CPU Torch 2.8.0, Ray 2.61.0), rather than
claiming to reproduce SD-CFR Experiment 6's historical software environment.

## Prepare and launch

From the repository root, this prepares and submits one fresh seed-1234 run.
The stable job name and atomic output claim prevent accidentally starting a
second copy by repeating these commands. To intentionally run another study,
choose a new run ID explicitly. No job is submitted by the Python builder.

```bash
(
set -euo pipefail
FHP_RUN_ID="fhp-exp14-sd6-seed1234-72h-20261220"
FHP_LOCAL="outputs/$FHP_RUN_ID"
FHP_REMOTE="gs://praxis-citron-391817-fhp-deep-cfr-results/$FHP_RUN_ID"

python3 gcp/deep_cfr_sd6_fhp_72h_batch.py \
  --seeds 1234 --region us-central1 \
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

The archive contains committed source plus only this experiment's adaptation
files. It excludes unrelated uncommitted thesis work. Source SHA256 and an
embedded manifest pin the deployed code. Before training, the VM installs the
locked packages, runs regressions, and verifies **eight real Ray actors against
the serial worker reference**, including policy parameters, all replay, Adam
and RNG state. Failure stops the job before the production run.

Use `--kind smoke` with a distinct prefix for a reduced eight-actor test, or
`--kind pilot` for one production block. For recovery, use `--resume` with the
original output prefix, original `--source-uri`, and `--source-sha256 DIGEST`
instead of preparing new source. Do not run two recoveries concurrently.
Later seeds 2025, 31415, 27182 and 16180 require an explicit `--seeds` selection;
the default creates only one task. No further seeds are launched automatically.

For a local reduced check without Ray:

```bash
python3 -m experiments.fhp.deep_cfr_sd6_72h.run \
  --output-dir /tmp/fhp-exp14-smoke --seed 1234 \
  --smoke --backend serial --max-blocks 1
```

Production rejects the serial backend or a Torch thread count other than one.
The serial reference runs the same eight worker streams sequentially; it is
not the historical single-stream traversal schedule.

## Artifacts

Outputs follow Experiment 13: `experiment_metadata.json`,
`training_summary.json`, `training_diagnostics.csv`, `checkpoint_curves.csv`,
`policy_inventory.json`, `snapshots/`, `analysis/evaluations/`,
`checkpoints/latest.pt`, environment/source manifests and memory/resource logs.
Memory logs include VM available memory as well as learner RSS; learner RSS
alone excludes Ray worker memory. The reduced tests establish implementation
and recovery correctness, not 72-hour playing strength.
