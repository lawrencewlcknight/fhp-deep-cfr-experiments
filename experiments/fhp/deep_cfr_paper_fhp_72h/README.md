# Experiment 10: conventional Deep CFR with the published FHP recipe

This experiment establishes a paper-configured Deep CFR reference for the FHP
results before discussing smaller networks or other adaptations. It matches
the configuration of Leduc Experiment 31, with FHP's game and observable inputs,
and extends the initial budget to **72 cumulative active training hours**.
It is conventional Deep CFR, with a fitted average-policy network; it does not
use the historical SD-CFR ensemble. This is a retrospective validation study,
not an experiment that preceded the earlier FHP investigations.

The source specification is Brown, Lerer, Gross and Sandholm's 2019
[Deep Counterfactual Regret Minimization paper](https://proceedings.mlr.press/v97/brown19b/brown19b.pdf)
and its [supplementary material](https://proceedings.mlr.press/v97/brown19b/brown19b-supp.pdf),
including the network printed in Appendix C. The complete original trainer
was not available for this study. Consequently, this is a documented
implementation of the published recipe, not a claim of bit-for-bit replication.

## Frozen training specification

| Component | Configuration |
| --- | --- |
| Game | The repository's canonical two-player FHP game |
| Initial seed | 1234; each additional seed runs independently |
| Initial training budget | 72 cumulative active hours |
| Sampling | External sampling; 10,000 traversals per player per outer iteration |
| Player updates | Player 0's traversal and fit, then player 1's traversal and fit |
| Network | Appendix C card/betting branches and residual topology; width 256 |
| Advantage fitting | 4,000 gradient steps per player update; minibatches of 10,000 |
| Optimizer | Adam, learning rate 0.001, gradient norm clipped to 1 |
| Advantage initialization | Fresh network and Adam state for each player update |
| Replay capacity | 40 million records for each player's advantage reservoir and 40 million for strategy |
| Weighting | Linear iteration weights for advantage and average-policy fitting |
| Regret matching | Positive legal regrets normalized; highest raw legal regret when none is positive |
| Average policy | Separate, freshly fitted strategy network at recorded checkpoints |
| Execution | CPU, eight PyTorch threads |

The same unresolved publication details and explicit choices apply as in
Leduc Experiment 31:

- The appendix's width-256 topology produces 634,115 parameters for two card
  groups, twelve betting slots and three actions. This does not reproduce the
  main paper's stated 98,948-parameter count.
- The final feature normalization is stateless, per row, using population
  variance and epsilon `1e-5`. The appendix does not define that function.
- The final average-policy fitting budget is not fully specified in the
  publication. This implementation uses 4,000 updates, minibatches of 10,000,
  and the same Adam learning rate and clipping as advantage fitting.
- The loss averages legal-action squared-error sums weighted by `2*t/T`.
  Strategy predictions use a legal-action softmax. Minibatches sample uniformly
  with replacement, including when a reservoir is underfilled. Tied maximum
  raw regrets select the first legal action.

The FHP input adapter uses only the acting player's observable information.
The two card groups are the private cards and the flop; undealt cards are
masked. Game-specific encoding and source hashes are recorded with the run.
Replay stores exact card IDs, native-chip betting amounts and legal-action masks
without enumerating the game. Its three full reservoirs occupy 5.52 GB before
transient and network overhead. If a player has never received a traversal
example, its fit is skipped and recorded until data becomes available.

These adaptations must be reported alongside the settings when describing
fidelity to the original paper.

## Training clocks and retained evidence

**Active training time includes traversal and advantage fitting.** Fitting
average-policy networks, evaluating policies, checkpoint persistence and
uploads have separate clocks. `total_training_seconds` includes average-policy
fitting as well as active training, so comparisons can account for extraction
cost. The billed VM runtime also includes installation and other overhead.

The runner stops at a completed outer iteration after crossing the requested
budget. The achieved endpoint can therefore exceed 72 hours. Policy snapshots
record actual active time, nodes and iteration coordinates. Boundaries crossed
within a single iteration do not represent distinct policies. Comparison
figures must use the recorded coordinates, not rounded nominal times.

Full checkpoints preserve both advantage networks and optimizers, all replay
reservoirs and their stream counters, random states, completed iteration and
node counts, clocks and the recording schedule. `checkpoints/latest.pt` is
the recovery entry point. Average-policy snapshots are much smaller and support
later comparisons, but cannot restart training on their own. The final full
checkpoint is retained for continuation beyond 72 hours.

A policy is extracted at the first completed iteration, at half-hour active
boundaries, at the same node thresholds as Leduc, and at the endpoint. Full
recovery states are replaced every two active hours and at the endpoint;
intermediate full generations are not accumulated on disk.

Each recorded policy is evaluated against the existing five published rule
agents, plus uniform and always-call diagnostic opponents, using 1,000 duplicate
deal pairs per opponent. Evaluation seeds remain fixed across checkpoints.
The JSON/CSV results include pair-based 95% confidence intervals in
milli-big-blinds per hand; these measure match sampling uncertainty, not
variation across training seeds. Small smoke runs use two pairs and only the
diagnostic opponents. Saved snapshots enable larger separately budgeted
head-to-head and best-response evaluations later.

Training records, checkpoint curves and provenance are kept under `analysis/`
and at the run root. FHP does not use Leduc's exhaustive information-state
policy-table export. Its state space requires evaluation through the saved
policy interface. Head-to-head estimates and restricted best responses must
not be labelled exact global exploitability, or compared numerically to the
paper without checking the metric and payoff units.

## Local smoke, production and continuation

Run from the repository root in an environment with the project installed:

```bash
python -m experiments.fhp.deep_cfr_paper_fhp_72h.run train \
  --output-dir outputs/exp10_smoke_seed_1234 --seed 1234 --smoke

python -m experiments.fhp.deep_cfr_paper_fhp_72h.run train \
  --output-dir outputs/exp10_seed_1234 --seed 1234 \
  --training-hours 72 --device cpu --torch-num-threads 8

# Continue this exact learner to a cumulative 96 active hours, if later approved.
python -m experiments.fhp.deep_cfr_paper_fhp_72h.run train \
  --output-dir outputs/exp10_seed_1234 --seed 1234 \
  --training-hours 96 --device cpu --torch-num-threads 8 --resume
```

`--training-hours` is cumulative on resume. Resume checks preserve the saved
configuration, seed and source/software requirements. Use `--resume
--training-hours 72` to finish an interrupted initial run. A production
configuration timing pilot can use `--max-iterations 1` in a separate output
directory; its status is not completion of the 72-hour study.

## Cloud execution

The [Experiment 12 extension](../deep_cfr_paper_fhp_72h_additional_seeds/README.md)
adds the four remaining comparison seeds using this original trainer and source
archive. Its launcher excludes seed 1234 and preserves this protocol, so the
original run can be combined with the four additional independent runs.


The generator writes JSON only. The default is **one standard-provisioned
`n2-highmem-8` VM** for seed 1234: eight vCPUs, 64 GB memory, and a 200 GB balanced
persistent boot disk. The 168-hour task timeout allows overhead around the
72-hour active target. It is a ceiling, not an expected runtime. Standard Batch
jobs allow up to 14 days; see Google's [job limits](https://docs.cloud.google.com/batch/quotas).
The smoke job instead defaults to a two-hour wall-time ceiling and a tiny
training configuration. Neither job retries automatically.

Production source must be pinned by either a full pushed Git commit or a GCS
archive plus its complete SHA256. An archive contains the repository files
directly at its root, including `requirements.txt` and `pyproject.toml`, and
should exclude outputs, models, credentials and unrelated untracked work.
Keep the original archive and a file manifest for reproducibility. The wrapper
checks the archive digest before extracting it, rejects links and escaping
paths, and saves the source identity as `cloud_source.json` in the output.

```bash
PROJECT_ID="clever-overview-399515"
REGION="europe-west1"
RUN_ID="fhp-deep-cfr-exp10-$(date -u '+%Y%m%d-%H%M%S')"

python gcp/deep_cfr_paper_fhp_72h_batch.py \
  --output /tmp/fhp_exp10_train.json \
  --source-archive-uri gs://YOUR_BUCKET/source/source.tar.gz \
  --source-archive-sha256 FULL_64_CHARACTER_ARCHIVE_SHA256 \
  --run-id "$RUN_ID"

gcloud batch jobs submit "$RUN_ID" \
  --project "$PROJECT_ID" --location "$REGION" \
  --config /tmp/fhp_exp10_train.json
```

Alternatively, replace the two archive options with
`--repo-ref FULL_PUSHED_40_CHARACTER_COMMIT_SHA`. The generator defaults to the
existing FHP results bucket and runner service account; `--bucket-root` and
`--service-account` can override them. Use `--kind smoke` and a different run ID
for a smoke job. A smoke job cannot resume a production prefix.

Outputs are uploaded to
`gs://clever-overview-399515-fhp-deep-cfr-results/<run-id>/seed_1234/`.
Each fresh run atomically claims its output prefix, so accidentally repeating
the same run ID cannot overwrite a prior run. Uploads are synchronous at stable
checkpoint boundaries; an exit trap performs one final upload. Training or
upload failures produce a nonzero job exit. Temporary checkpoint files are
excluded from sync.

Before training, `environment_requirements.txt` records resolved package
versions. To resume remotely, generate a new Batch specification with the same
run ID, seed, bucket and source identity, adding `--resume`. Submit it under a
new **Batch job name**. The wrapper first downloads `checkpoints/latest.pt`,
the dependency lock and source metadata, rejects a changed source identity,
and installs the recorded versions. The chosen cumulative training target
must leave enough room within the new task's wall-time limit.

```bash
gcloud batch jobs describe "$RUN_ID" \
  --project "$PROJECT_ID" --location "$REGION"
```

A single seed provides a reference trajectory, not an estimate of variation
across training seeds. It should be reported together with the implementation
adaptations, actual training and evaluation costs, and the selection protocol
used for any historical comparator.
