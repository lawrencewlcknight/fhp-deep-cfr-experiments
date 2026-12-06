# Experiment 12: four additional seeds for the FHP Deep CFR reference

This extension adds **2025, 31415, 27182 and 16180** to the original Experiment 10
run, which trained seed **1234**. Every new seed starts independently from scratch
and receives **72 cumulative active training hours**. Together they form the
five-seed cohort `(1234, 2025, 31415, 27182, 16180)`.

The extension changes the number of training replications. Its workers execute
**the original Experiment 10 trainer and source archive**. There is no second
Deep CFR implementation, and the new learners do not inherit seed 1234's weights,
optimizer state or replay data. Experiment 12 identifies the additional batch;
its learner outputs retain Experiment 10's identity and compatible file formats.
The `cohort` field in each worker's `cloud_source.json` links both identities.

## Identical learning and recording specification

The [Experiment 10 guide](../deep_cfr_paper_fhp_72h/README.md) defines the full
scientific protocol and the documented assumptions in adapting the published
Deep CFR configuration. This extension retains:

- The same thesis FHP game and input representation.
- The Appendix-C network with width 256; 10,000 traversals per player per outer
  iteration; 4,000 advantage updates and 4,000 average-policy fitting updates;
  minibatches of 10,000; and 40-million-record replay capacities.
- Adam learning rate 0.001, gradient clipping at 1, fresh advantage fits,
  linear weighting and the original legal-action probability handling.
- CPU execution with eight Torch threads on one standard `n2-highmem-8` VM
  per seed: eight vCPUs, 64 GB memory, a 200 GB balanced boot disk and no automatic
  retries. The default batch runs all four VMs concurrently.
- Policy exports at the first completed iteration, half-hour active boundaries,
  the original node thresholds and the final endpoint. Each policy is evaluated
  against the same five rule agents and two diagnostic opponents using 1,000
  duplicate deal pairs per opponent and the same evaluation seeds.
- Full recovery checkpoints every two active hours and at the endpoint, with
  networks, optimizers, replay, counters and RNG states preserved.

Active time covers traversal and advantage fitting. Average-policy extraction,
evaluation, persistence and uploads retain separate clocks. Training ends at a
complete iteration, so achieved time can exceed 72 hours. The 168-hour wall limit
allows overhead; it is not an expected running time. Retain actual time and node
coordinates when combining the five training curves.

## Frozen source and dependency environment

The original job is `fhp-exp10-paper-72h-20261206-171505` in `europe-west1`, project
`clever-overview-399515`. Its exact source is pinned in this extension's config:

```text
gs://clever-overview-399515-fhp-deep-cfr-results/fhp-exp10-paper-72h-20261206-171505/source/source.tar.gz
SHA256: 8638340ae4037344c4862ddc1b0669b1f7738047975a7e5903d98ead8ebdc21c
```

The launcher downloads and verifies that archive, rather than deploying the
current checkout. It includes the source used for the original run and its
file-level manifest. No new archive upload or GitHub VM credentials are needed.

Fresh workers also download the original run's `seed_1234/environment_requirements.txt`
and install those resolved package versions. The copied lock and its SHA256 are
retained as `reference_environment_requirements.txt` and `reference_environment.json`.
If the original source or dependency lock cannot be retrieved, the task fails
rather than silently substituting a different environment. The full lock has
not been copied into this repository; it is fetched when the worker starts.

Each new worker also records its own resolved environment, Python version,
source hashes and machine information. These records support checks against the
original run when analysing the cohort. The source archive and Python package
versions are fixed; the Batch operating-system image is inherited from the
original launcher rather than newly pinned by this extension.

## Generate and launch

The generator writes JSON only and does not launch cloud resources. From the
repository root:

```bash
EXP12_RUN_ID="fhp-exp12-paper-72h-$(date -u '+%Y%m%d-%H%M%S')"

python3 gcp/deep_cfr_paper_fhp_additional_seeds_72h_batch.py \
  --run-id "$EXP12_RUN_ID" \
  --output "/tmp/$EXP12_RUN_ID.json"

gcloud batch jobs submit "$EXP12_RUN_ID" \
  --project clever-overview-399515 \
  --location europe-west1 \
  --config "/tmp/$EXP12_RUN_ID.json"
```

The defaults are all four missing seeds, parallelism four and 72 active hours.
Use `--parallelism 2` if only two VMs should run concurrently. The existing
seed-1234 job and its output prefix are not changed. Fresh outputs are written to:

```text
gs://clever-overview-399515-fhp-deep-cfr-results/<new-run-id>/seed_2025/
gs://clever-overview-399515-fhp-deep-cfr-results/<new-run-id>/seed_31415/
gs://clever-overview-399515-fhp-deep-cfr-results/<new-run-id>/seed_27182/
gs://clever-overview-399515-fhp-deep-cfr-results/<new-run-id>/seed_16180/
```

Every fresh seed prefix is claimed atomically to prevent accidental overwrite.
The new launcher rejects seed 1234, seeds outside the extension cohort, and the
original run ID. No duration or learner-configuration override is exposed.

For a cloud smoke test, use `--kind smoke` with a separate run ID; this runs one
reduced test using seed 2025. Smoke outputs are not experimental results.

For recovery, keep the same extension run ID and add `--resume --seeds 31415,16180`
(or whichever additional seeds need continuation). Submit that JSON under a
**new Batch job name**, leaving its output run ID unchanged. Each task restores
only its own saved checkpoint and recorded environment. The original training
budget remains cumulative at 72 hours. This is recovery of those seeds, not a
warm start from seed 1234.

## Validation and analysis

```bash
python3 -m pytest tests/test_paper_fhp_additional_seeds.py \
  tests/test_paper_fhp_batch.py tests/test_paper_fhp_experiment.py
```

Checks cover the four-seed task mapping, original resources and source pin,
exclusion of seed 1234, dependency-lock handling, subset recovery, and the
unchanged trainer's ability to produce distinct resumable runs for all four
additional seeds. Reduced tests do not measure 72-hour performance.

For the eventual five-seed analysis, combine the original seed-1234 directory
with these four directories, verifying source and learning/recording settings.
Use training seeds as the units when summarising variation between runs. The
existing duplicate-pair confidence intervals instead describe uncertainty in
each checkpoint's finite evaluation sample.
