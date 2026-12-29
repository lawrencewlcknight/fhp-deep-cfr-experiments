# Experiment 16 — FHP SD-CFR head-to-head play

**Which implementation wins in direct play after 72 active training hours?** Play the three rich-input policies from Experiment 15 against all five Steinberger-aligned policies from Experiment 11. Use all 15 matchups to estimate the average win rate. Run a separate series on each training trajectory to measure what the extra 24 hours and final 12 hours bought.

The evaluator uses the original [checkpoint index and comparison plan](proposal.json) unchanged. Its SHA-256 is pinned in [inputs.py](inputs.py). The two runs already contain the policies needed for all four horizons. There is no training step.

## Running the study

Run commands from the repository root. The first command checks the planned hand counts offline. The second downloads only the 32 manifests into a temporary directory and checks the bucket location, hashes, history prefixes and remote object sizes. A successful preflight should find 1,231 distinct policy chunks (15,952,646,288 bytes). Full file checksums are checked on the evaluation machine.

```bash
module=experiments.fhp.exp16_sd_cfr_head_to_head
python3 -m "$module.run" --plan
python3 -m "$module.inputs"
```

### Pilot on Google Cloud Batch

[The job builder](../../../gcp/exp16_sd_cfr_head_to_head_batch.py) packages the current evaluation code and inputs index locally. It excludes results and model weights. Only the generated `submit.sh` performs a fresh inventory check, uploads the source and submits a paid job. Use a new run name for each submission.

```bash
builder=gcp/exp16_sd_cfr_head_to_head_batch.py
bucket=gs://praxis-citron-391817-fhp-deep-cfr-results
pilot=fhp-exp16-pilot-$(date -u +%Y%m%d-%H%M%S)
python3 "$builder" --name "$pilot" --through pilot --workers 10
bash "outputs/batch/$pilot/submit.sh"
```

The job uses one standard-provisioning `n2-highcpu-16` in `us-central1`, with 14,000 MiB reserved for the task. Both the submission script and the VM verify the regional `europe-west1` bucket. Allow for cross-region transfer of the policy files for each job. Pilot and production limits are four and 96 hours respectively. These are safety limits for the job, independent of the nominal training horizons.

After the pilot finishes, inspect staging time, peak resident memory per worker, pairs per worker-second and the conservative duration estimate. The RSS figure includes memory-mapped data shared between processes. Ten workers allow both the ten-shard and twenty-shard matchups to run in complete waves.

```bash
gcloud storage cat "$bucket/$pilot/transfer.json"
gcloud storage cat "$bucket/$pilot/results/pilot_estimate.json"
```

### Scored play

Choose the scope before examining any scores. `full` is the default. `temporal` includes the primary comparison and all within-run tests, including 72 vs 60 hours. `primary` covers the 72-hour comparison alone. The production job repeats its own unscored smoke and timing checks before evaluating the chosen scope.

```bash
run=fhp-exp16-full-$(date -u +%Y%m%d-%H%M%S)
python3 "$builder" --name "$run" --through production --scope full --workers 10
bash "outputs/batch/$run/submit.sh"
```

The VM saves results every two minutes and on exit. To resume an interrupted production job, wait for it to stop, use a new name and pass `--resume-from "$run"` to the builder with the original scope and unchanged code. The new job copies the old protocol, streams and available production shards. It checks every cached shard and evaluates only missing production work. A different worker count preserves the random streams.

### Analysis files

A completed production run has `results/SUCCESS.json`. Download the small analysis bundle without the policy archives or per-shard records.

```bash
dest="cloud_outputs/$run"
mkdir -p "$dest/analysis"
gcloud storage cp "$bucket/$run/results/SUCCESS.json" "$bucket/$run/results/protocol.json" "$dest/" &&
  gcloud storage rsync --recursive "$bucket/$run/results/analysis" "$dest/analysis"
```

Start with `analysis_summary.md`. The tables include all checkpoint budgets, seat-specific results for every matchup, comparisons and leave-one-seed-out estimates. The 72-hour heat map is available for every scope. The chart by training hour requires the full scope.

### Local evaluation

With the repository requirements installed, use the same runner on locally staged data. Staging downloads about 16 GB. Rerunning with the same output directory resumes validated work. To run the scored phase change `--through pilot` to `--through production`.

```bash
python3 -m "$module.inputs" --stage outputs/exp16-inputs
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m "$module.run" --source-root outputs/exp16-inputs \
  --output outputs/exp16-local --scope full --through pilot --workers 2
```

Offline tests use small, locally generated policy histories and simulated score tables. They never call Google Cloud.

```bash
python3 -m pytest -q tests/test_exp16_sd_cfr_head_to_head.py
```

## Contenders and scope

| Implementation | Training seeds | Native policy at each checkpoint | Actual time at the 72-hour threshold |
| --- | --- | --- | --- |
| [15 · Rich inputs](../exp15_sd_cfr_rich_ae_72h/README.md) | 0, 1, 2 | 231 inputs, uniform weight over historical iterations | Within 6 seconds of 72 h |
| [11 · Steinberger-aligned](../single_deep_cfr_steinberger_reference_72h/README.md) | 1234, 2025, 31415, 27182, 16180 | 151 inputs, linear weight proportional to iteration | 72.08–73.24 h |

Experiment 15 continues Experiment 8 on the same seeds. Its 48-hour policies represent Experiment 8. Counting them again as a third contender would double-count the same training runs. Experiment 14 uses conventional Deep CFR and belongs in a separate comparison across algorithms.

Select the first completed iteration that reaches each target. The index records the manifest path relative to the source bucket, expected manifest SHA-256, iteration, node count and observed active hours for all 32 policies. Report these alongside the scores. The rich implementation trained on 16 vCPUs and the reference on 8. A win applies to the complete implementations under the thesis's nominal time budget. Hardware, representation, learning procedure and averaging all differ, so a win cannot isolate a feature effect or establish equal-cost superiority.

## Match schedule

A matchup fixes a policy and training seed on each side. A duplicate pair plays one deal twice, with seats exchanged. The primary comparison uses all three rich seeds against every reference seed. Within each implementation, compare checkpoints from the **same training run**.

| Question | Left vs right | Matchups | Duplicate pairs per matchup | Hands |
| --- | --- | ---: | ---: | ---: |
| **Primary** | 15 vs 11 at 72 h | 15 | 100,000 | 3,000,000 |
| How did the margin evolve? | 15 vs 11 at 24, 48 and 60 h, matching hours | 45 | 50,000 | 4,500,000 |
| Did the rich policy improve? | 48 vs 24, 72 vs 48 and 72 vs 60 h | 9 | 100,000 | 1,800,000 |
| Did the reference improve? | 48 vs 24, 72 vs 48 and 72 vs 60 h | 15 | 100,000 | 3,000,000 |
| **Full study** | **10 comparisons** | **84** | **6,150,000 pairs in total** | **12,300,000** |

The **72 vs 48** match directly tests the benefit of extending Experiment 8. The **72 vs 60** match asks whether the final twelve hours produced a policy that beats its predecessor. An unchanged margin against the other implementation could conceal improvement by both. A noisy result near zero leaves the question of further improvement open.

Choose the budget before seeing any outcomes. The primary comparison alone costs 3 million hands. Including both sets of temporal matches costs 7.8 million hands in total. The full study adds the three earlier comparisons between implementations. Keep the 72-hour endpoint fixed in all versions.

## Play and scoring

1. Use the thesis's two-player fixed-limit OpenSpiel FHP game with two private cards, a three-card flop and no later streets. Check both policy loaders against the same game and legal actions.
2. Load each complete archive through its checkpoint. Use [DiskSampledPolicy](../../../deep_cfr_poker/sd_cfr_disk.py) for Experiment 15 and [SteinbergerFHPSampledPolicy](../../../deep_cfr_poker/steinberger_fhp_storage.py) for Experiment 11. Call `begin_episode` once per hand. Each player draws one historical strategy under its native weights and keeps it throughout the hand. Exclude later iterations, refitting, archive thinning and last-network substitutions.
3. Use the [duplicate evaluator](../../../fhp_evaluation/duplicate.py) with the split seed layout. Replay the same chance sequence with seats exchanged and preserve its common random numbers within a pair. Separate chance, action and historical-strategy draws. Derive reproducible streams from the phase, comparison, seeds and shard. Use fresh streams across matchups, shards and phases. Record the random seed schedule and code revisions before play.
4. Average the left policy's two seat returns for each deal, then convert to milli-big-blinds per hand (mbb/hand). Average the duplicate pairs within a matchup. Give each matchup equal weight in its comparison. A positive score favours Experiment 15 in the cross-implementation matches and the later checkpoint in the temporal matches.

## Evidence for the thesis

**Primary decision.** Report the mean of the 3 × 5 matrix and the individual cells. Recommend the implementation with the favourable sign only if both intervals below exclude zero in the same direction and the mean keeps its sign after dropping any one row or column. Otherwise report an inconclusive comparison. This is a proposed conservative selection rule for the tested policies. It gives no guarantee about all future training seeds.

- **Uncertainty from play.** Compute a conditional 95% Monte Carlo interval with the duplicate pair as the sampling unit. For independent matchup streams and K equally weighted cells, use `SE = sqrt(sum(s_i² / n_i)) / K`, where each variance is across pair scores and each count is in pairs. Use the mean plus or minus 1.96 SE. Include action and strategy sampling in this uncertainty.
- **Sensitivity to training seeds.** Independently resample three row seeds and five column seeds with replacement 10,000 times. Average the selected submatrix including repeated rows and columns. Report the 2.5th and 97.5th percentiles. Reuse each draw across horizons. Show the eight leave-one-seed-out estimates. Only eight training runs contribute to the 15 cells. The bootstrap is exploratory with three rich seeds and conditions on observed cell means. Keep the two intervals separate.
- **Secondary comparisons.** For each temporal match, show each seed's later-policy return against its earlier self, their mean, a paired 95% Student t interval over the three or five seed contrasts and the separate conditional Monte Carlo interval. Use the same row/column procedure as at 72 h for earlier cross-implementation matches. Label all secondary intervals pointwise and exploratory. Do not select a checkpoint by inspecting these scores.

[Experiment 9](../exp9_sd_cfr_representation_48h/README.md) recorded a conditional standard error of 0.744 mbb/hand over 900,000 duplicate pairs in `sd9-repr48-20261107-023826/analysis/direct_comparison_summary.csv`. Similar variance would give a 95% half-width of approximately **1.13 mbb/hand** for the primary mean over 1.5 million pairs. The actual opponents differ. More deals can improve play precision, while greater certainty about training variability requires additional independent training seeds.

Publish the 72-hour heat map, a chart of head-to-head margins at the four horizons and a table of the six temporal contrasts. Include seat-specific results, seed counts, uncertainty and actual training budgets. A win supports a direct-play preference among the tested implementations. It cannot establish lower exploitability, convergence or universal strength. Evaluate the selected implementation separately against VR-Deep and UCV-ESCHER if the thesis needs an across-algorithm comparison.

## Feasibility and run controls

The cloud inventory contains the 32 selected manifests and contiguous archive chunk ranges through all eight endpoints. This checks availability by object name. Before scored play, verify the manifest hashes against the index, archive payload checksums and coverage, checkpoint boundaries, encoder identities and the Experiment 8 continuation. Reject gaps, later-strategy leakage or configuration mismatches.

Use one Google Cloud Batch `n2-highcpu-16` VM in `us-central1` for the pilot. Verify that `gs://praxis-citron-391817-fhp-deep-cfr-results` is still regional in `europe-west1` before writing under a fresh run prefix. Stage only the needed manifests and policy data. Process one seed pairing at a time and share read-only archive files across single-threaded workers. Measure memory, throughput and transfer overhead before setting production concurrency on the 16 GiB VM.

Follow Experiment 9 with two smoke pairs and 128 timing pairs per matchup, excluded from scoring. Check zero-sum returns, seat swaps, legal actions, native mixture sampling and deterministic replay. Run production in resumable shards of 5,000 duplicate pairs, giving 1,230 shards for the full study. Pin code, inputs, random streams and dependencies. Aggregate only complete, unique shards with matching provenance. Never stop or extend the budget based on interim scores.

## Extending the claim to the structured-input baseline

Experiment 9 found that rich inputs beat the 183-feature structured baseline from Experiment 6 by **3.42 mbb/hand** at 48 hours, with all nine seed matchups positive. That result does not rank the baseline at 72 hours. The bucket's `housekeeping/2026-12-11-sdcfr-experiments-2-to-7-archives.json` records removal of those playable archives. The surviving Experiment 6 metrics and training-state manifest cannot restore the policies.

If the thesis needs a three-way 72-hour claim, recover a verified backup or train three structured-input seeds for 72 hours each (216 seed-hours from scratch). Add all 9 structured–rich and 15 structured–reference matchups at 100,000 duplicate pairs each, an extra 4.8 million hands. Prespecify simultaneous intervals across the three pairwise comparisons before scoring. Require a candidate to beat both opponents directly. Report a cycle or unresolved ranking if the evidence warrants it.
