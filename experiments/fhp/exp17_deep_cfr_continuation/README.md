# Experiment 17 · Extending the five Deep CFR runs in flop Hold’em

Does another day of active training improve the paper-derived policy against
the same five rule-based opponents? Each task resumes one original learner,
including its advantage networks, optimisers, replay memories, random number
generators and evaluation history. All five tasks belong to one Google Batch job.

| Seed | Source experiment | Saved active hours | Target active hours |
| ---: | ---: | ---: | ---: |
| 1234 | 10 | 72.307 | 96.307 |
| 2025 | 12 | 72.005 | 96.005 |
| 31415 | 12 | 72.252 | 96.252 |
| 27182 | 12 | 72.328 | 96.328 |
| 16180 | 12 | 72.288 | 96.288 |

The trainer adds 86,400 seconds to the saved active clock using its full precision.
It stops at the end of the first iteration that reaches that target. Active time
covers traversal and advantage training. Total training time also includes
fitting the average policy. The original endpoints averaged about 96 hours on
that second clock. The thesis comparison at 72 total hours therefore uses
earlier checkpoints. Elapsed time also includes evaluation and storage.

## Prepare the job

Run these commands from the repository root. Keep the run ID for analysis or recovery.

```bash
PROJECT=praxis-citron-391817
BUCKET="gs://${PROJECT}-fhp-deep-cfr-results"
RUN_ID="fhp-exp17-paper-96h-$(date -u +%Y%m%d-%H%M%S)"
echo "$RUN_ID"

(
  set -e
  location=$(gcloud storage buckets describe "$BUCKET" --project="$PROJECT" \
    --format='value(location,location_type)')
  [[ "$location" == $'EUROPE-WEST1\tregion' ]] || { echo "Check output bucket location: $location"; exit 1; }
  python3 -B -S gcp/exp17_deep_cfr_continuation_batch.py \
    --run-id "$RUN_ID" --output "outputs/$RUN_ID/job.json"
)
```

Preparation writes a local job specification. The launcher embeds the continuation
instructions and retrieves the original Experiment 10 source and package versions
from Cloud Storage at runtime. The [manifest](parent_manifest.json) pins the
original cloud objects and the endpoint of every seed. Before training, each
worker checks its full checkpoint, seed, iteration, node count, clocks, policy
snapshots and evaluations. The original trainer checks the source and configuration.

## Submit when ready

This command starts chargeable compute. The job requests five standard
`n2-highmem-8` VMs in `us-central1`, each with 8 vCPUs, 64 GiB of RAM and a
200 GB balanced disk. Allow roughly 34–36 elapsed hours per task based on the
original runs, plus provisioning and setup. Each task has a 72-hour safety limit.
Outputs go to `$BUCKET/$RUN_ID/seed_<seed>/` in `europe-west1`.
The original runs remain intact.

```bash
gcloud batch jobs submit "$RUN_ID" --project="$PROJECT" --location=us-central1 \
  --config="outputs/$RUN_ID/job.json"
```

The trainer records policies at half-hour active-time boundaries and saves
full recovery states about every two active hours and at completion.
Each evaluation uses 1,000 seat-swapped deal pairs per opponent. The archived
trainer retains its original experiment identifier. Use `experiment17.json`
and `analysis/continuation_summary.json` to identify the extension.

## Recover interrupted tasks

After the original tasks have stopped, reuse their output run ID with a new
Batch job name. Specify only the interrupted seeds with saved recovery states.
For example, to resume seeds 2025 and 31415, run the following in the same shell.
Recovery keeps each original target and rejects completed seeds.

```bash
(
  set -e
  RETRY_ID="${RUN_ID}-r1"
  python3 -B -S gcp/exp17_deep_cfr_continuation_batch.py \
    --run-id "$RUN_ID" --resume --seeds 2025,31415 \
    --output "outputs/$RUN_ID/recovery.json"
  gcloud batch jobs submit "$RETRY_ID" --project="$PROJECT" --location=us-central1 \
    --config="outputs/$RUN_ID/recovery.json"
)
```

## Compare the five pairs

After all five tasks complete, download only analytical files and build the summary.
Omit `--download` to repeat the analysis locally.

```bash
python3 -B -m experiments.fhp.exp17_deep_cfr_continuation.analyse \
  --run-id "$RUN_ID" --download
```

`cloud_outputs/$RUN_ID/aggregate_summary.json` reports mean winnings in
milli-big-blinds per hand, giving equal weight to each of the five rule-based
opponents. The uniform and always-call opponents remain diagnostics. The
analysis subtracts each seed's original score from its final score and
reports the mean and standard error of the five paired changes. Positive
change indicates improvement. It also reports the first checkpoint at or
after 72, 96 and 120 total training hours wherever all five seeds reached
the corresponding budget.
