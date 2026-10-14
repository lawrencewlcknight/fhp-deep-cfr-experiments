# Experiment 6 strategic-position audit

## Continue the stopped October 13 development run

The numerical repair and hand-major query reuse are now available. Use the
new wrapper below, not the original frozen `recover` request. Update the
sibling `fhp-evaluation-suite` checkout as well. This creates a distinct run,
imports the 115 checksummed completed exports, and retains their original
provenance. It does not start another profiling benchmark.

```bash
export PROJECT_ID="clever-overview-399515"
export REGION="europe-west1"
export BUCKET="gs://clever-overview-399515-fhp-deep-cfr-results"
export SA_EMAIL="fhp-deep-cfr-runner@clever-overview-399515.iam.gserviceaccount.com"
export RUN_ID="fhp-sd6-audit-fix-$(date -u +%Y%m%d-%H%M%S)"

bash gcp/continue_sd_exp6_strategic_audit.sh prepare &&
bash gcp/continue_sd_exp6_strategic_audit.sh submit
```

The original namespace is read-only. The new job keeps `n2-standard-16`, four
workers and four threads each, and the existing 72-hour cap. Keep the original
failed Batch job and GCS outputs until import succeeds. The migration ledger is
`$BUCKET/$RUN_ID/cache_import.json`; progress is in `export_progress.json`.

## Original staged protocol

This evaluation-only experiment audits the selected 48-hour SD-CFR
configuration against five fixed rule opponents and compares it with the
24-hour prefixes of the same three training seeds. It does not compare learning
algorithms, retrain policies or change the thesis write-up.

The complete historical uniform mixtures are retained, with exact own-reach
weighting. The stages are a full-size one-board seed-0 profile, a separately
reviewed eight-board seed-0 pilot, then a separately reviewed 64-board
development audit across seeds 0/1/2. The 32 assessment boards stay locked.
An explicit `--skip-pilot` option can instead advance directly from a successful
reviewed profile to the complete development audit, reusing the exact profiled
source bundle and accepting unmeasured parallel-throughput risk.

The implementation and full instructions are maintained in the sibling
evaluation suite:
[protocol, resource caps, launch, recovery and downloads](../../../fhp-evaluation-suite/docs/sd_exp6_strategic_audit.md).
The experiment identifier is `sd_exp6_strategic_audit_v1`, distinct from the
evaluation suite's UCV strategic-audit Experiment 6.

Run the following **from this SD-CFR repository's root**:

```bash
export PROJECT_ID="clever-overview-399515"
export REGION="europe-west1"
export BUCKET="gs://clever-overview-399515-fhp-deep-cfr-results"
export SA_EMAIL="fhp-deep-cfr-runner@clever-overview-399515.iam.gserviceaccount.com"
export PROFILE_RUN_ID="fhp-sd6-audit-prof-$(date -u '+%Y%m%d-%H%M%S')"

# Offline source bundle and job specification; this does not start a VM.
bash gcp/run_sd_exp6_strategic_audit.sh prepare \
  --stage profile --run-id "$PROFILE_RUN_ID"

# Submit only when ready for the paid full-archive profile.
bash gcp/run_sd_exp6_strategic_audit.sh submit \
  --stage profile --run-id "$PROFILE_RUN_ID"
```

The profile is capped at six hours on one `n2-standard-16` with a 200 GB disk;
this is a safety cap, not a runtime forecast. Pilot/development have separate
24h/72h caps and require explicit review of the preceding stage. No subsequent
stage, retry or training run launches automatically. Prepare all stages with
the same source files; commit/push both repositories when ready for permanent
version control. The launcher bundles local source and records hashes, so it
does not need `REPO_REF` or fetch a remote branch.

Read `analysis/runtime_summary.json` after the profile, then follow the shared
guide for approval and progression. Pilot/development additionally produce
`analysis/sd_exp6_report.html` and `analysis/temporal_summary.json` alongside
the detailed strategic report. The primary metric is the paired 48h-minus-24h
remaining-round root response gap, not whole-game exploitability. Training
seeds, not audited positions, are the replication units.

## Directly run the 64-board audit after the completed profile

With the environment above, run from this repository's root:

```bash
export PROFILE_RUN_ID="fhp-sd6-audit-prof-20261012-164550"
export DEV_RUN_ID="fhp-sd6-audit-dev-$(date -u '+%Y%m%d-%H%M%S')"

bash gcp/run_sd_exp6_strategic_audit.sh prepare --stage development \
  --run-id "$DEV_RUN_ID" --previous-run-id "$PROFILE_RUN_ID" \
  --previous-reviewed --skip-pilot &&
bash gcp/run_sd_exp6_strategic_audit.sh submit --stage development \
  --run-id "$DEV_RUN_ID" --previous-run-id "$PROFILE_RUN_ID" \
  --previous-reviewed --skip-pilot
```

This submits development only, with all three seeds at both 24h and 48h, full
archives and five rule opponents. Preparation reuses the evaluation suite's
original `outputs/batch/$PROFILE_RUN_ID/request.json` and `source.tar.gz`,
excluding any newer working-tree edits. The source hashes, successful profile,
archive contracts and runtime report remain mandatory checks. Keep the profile
Batch job until submission passes. Repeat `--skip-pilot` on any recovery.

Budget provisionally **40–60 hours**, not a guaranteed interval. The profile's
26.28-minute full-archive board worker implies about 32 hours of export work
under ideal four-worker scaling; that scaling is unmeasured without the pilot.
The 72h job cap and 70h evaluation-session budget are unchanged. If the run
cannot finish within its limits, completed verified tables support manual
recovery rather than an automatic continuation.
