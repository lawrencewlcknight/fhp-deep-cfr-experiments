# Experiment 15: extend rich-input SD-CFR Experiment 8 to 72 hours

Continue **all three original Experiment 8 seeds (0, 1, 2)** from
`sd8-rich48-20261101-234234` to **72 cumulative active training hours per seed**.
This adds approximately 24 active hours per seed (72 seed-hours in total).
The same eight traversal workers, rich AE representation, optimizer, fitting
budget, replay sampling and uniform SD-CFR policy mixture are retained. The
continuation uses `n2-highcpu-16` (16 vCPUs, 16 GiB RAM), reducing memory from the
original `n2-standard-16` VMs while retaining 16 vCPUs. No new hyperparameter
search is involved. Source and continuation hardware are recorded separately.

The original 6–48-hour policies remain in the continued archive. New exports
are at **54, 60, 66 and 72 hours**, followed by a complete final training state.
Each threshold uses the first completed outer iteration crossing it. Active
time carries forward from the saved state and excludes checkpoint serialization,
validation and upload. Downloading and restoring the source state also precedes
the resumed clock. The final endpoint can exceed 72 hours by one outer iteration;
72 hours is not the VM runtime or total billed cost.

## Continuation and reproducibility

The source states include both players' current networks and Adam state,
five-million-entry replay reservoirs, Python/NumPy/Torch RNG states, iteration
and node counters, monitoring history, and the full sequence of historical
advantage networks. Traversal actor streams are reconstructed using the original
phase-seed scheme and next global iteration. The source states and policy
archives are copied into a separate output tree; they are never updated in place.

The historical learner is pinned to commit
`ac56342ae92824e06b206dd909a99c897529e373`, with implementation hash
`fbca43b148af322ac50b4c8e7b51668adb0e40196cd06e66831ac2d74b11c0f0`.
The source archive uses that commit plus only the new Experiment 15 harness,
documentation and tests. Later learner refactors are excluded. Its manifest
records hashes for every overlay file, and Batch verifies the entire archive's
SHA256 before extracting it.

The original runtime is Python **3.11.18**, CPU PyTorch **2.7.0+cpu**, NumPy
**1.26.4**, OpenSpiel **1.6.3**, and Ray **2.51.2**, with one Torch thread and one
interop thread. These versions and the implementation hash must match before
production training. `source_contract.json` pins the historical manifests for
each seed. Full-state restore additionally verifies checksums of the learner,
replay arrays and archive chunks. Production has no fresh-start fallback.

`config.HOURS` is the original 6–48-hour prefix required by the shared resume
harness. `config.TARGET_HOURS` and the output manifests contain the full
6–72-hour schedule. `ADDITIONAL_HOURS` is fixed at 24.

## Prepare and launch

Compute defaults to **us-central1**. Output defaults to the regional bucket
`gs://praxis-citron-391817-fhp-deep-cfr-results` in **europe-west1**. The read-only
preflight checks the bucket's location, all three source metadata identities,
and the presence and sizes of the training-state files and final archive chunks.
Every Batch task repeats this check and runs numerical restoration and real-Ray
continuation smoke tests before training. Full checksums are verified on restore.

The Batch service account also needs **`storage.buckets.get`** on the output
bucket to perform the location check. Object access alone is insufficient.
For the default runner, a bucket-scoped read-only metadata role supplies this
permission alongside its existing object access:

```bash
gcloud storage buckets add-iam-policy-binding \
  gs://praxis-citron-391817-fhp-deep-cfr-results \
  --member=serviceAccount:fhp-deep-cfr-runner@praxis-citron-391817.iam.gserviceaccount.com \
  --role=roles/storage.legacyBucketReader
```

This binding was applied on 20 December 2026 after job
`fhp-exp15-hcpu-20261220-042936` failed its bucket-location preflight on all
three seeds. The source download and checksum passed, but training had not
started; this failure provides no evidence about whole-VM memory use. The
location check remains mandatory, and the VM allocation remains `n2-highcpu-16`.

From the repository root, choose a fresh output prefix:

```bash
python3 gcp/exp15_sd_cfr_rich_ae_72h_batch.py preflight \
  --output-uri gs://praxis-citron-391817-fhp-deep-cfr-results/sd15-rich72-YYYYMMDD-HHMMSS

python3 gcp/exp15_sd_cfr_rich_ae_72h_batch.py prepare \
  --output-dir outputs/exp15-prepared \
  --source-uri gs://praxis-citron-391817-fhp-deep-cfr-results/source/exp15-YYYYMMDD-HHMMSS.tar.gz \
  --output-uri gs://praxis-citron-391817-fhp-deep-cfr-results/sd15-rich72-YYYYMMDD-HHMMSS
```

Preparation writes `source.tar.gz`, `smoke.json`, `train.json` and
`preparation.json`, and **does not upload or submit anything**. Upload and job
submission are explicit separate commands, using the same source URI as above:

```bash
gcloud storage cp --if-generation-match=0 outputs/exp15-prepared/source.tar.gz \
  gs://praxis-citron-391817-fhp-deep-cfr-results/source/exp15-YYYYMMDD-HHMMSS.tar.gz

gcloud batch jobs submit fhp-exp15-smoke-YYYYMMDD-HHMMSS \
  --project praxis-citron-391817 --location us-central1 \
  --config outputs/exp15-prepared/smoke.json

# After the smoke job succeeds:
gcloud batch jobs submit fhp-exp15-train-YYYYMMDD-HHMMSS \
  --project praxis-citron-391817 --location us-central1 \
  --config outputs/exp15-prepared/train.json
```

Training allocates three concurrent, non-Spot `n2-highcpu-16` VMs, one per seed,
with 200-GB disks. Each VM has 16 GiB RAM; the Batch task requests **14,000 MiB**
(about 13.7 GiB), leaving room for the operating system and Batch agent. This
resource choice was approved on 20 December 2026. The original learner peaks
were approximately 2.87 GiB per seed; those measurements exclude Ray workers
and do not constitute a whole-VM memory validation of the smaller machine.
The standalone smoke job and each training task use the new VM size.

The 48-hour task limit allows time for setup, restoring state,
24 further active hours and exports. Tasks have no automatic retry. Conditional
per-worker output claims prevent a second job from overwriting the same outputs.
The optional standalone smoke job uses one VM; each training VM also runs its
own smoke tests. If a task fails, use a fresh output prefix and restart that
continuation from the unchanged original 48-hour source. Intermediate exports
are playable policies; the full resumable state is saved at the final endpoint.

Regenerate the source archive and job JSON files with `prepare` after pulling
this change. Existing prepared files still describe their original resources;
choose fresh source and output prefixes for the updated plan. Previously
submitted jobs retain their original machine types.

## Outputs and interpretation

Each worker writes the complete checkpoint manifest, throughput and fitting
diagnostics, playable policy archives, a final full training state and source
provenance. The copied 6–48-hour checkpoints retain their original hashes and
timings. The old and continued results are paired within each original seed;
Experiment 15 is not three additional independent 48-hour replicates.

Training does not measure exact exploitability or automatically launch a paid
evaluation league. After downloading all three workers, the standard tools can
produce a throughput report and a separate rule-agent/temporal evaluation:

```bash
python -m experiments.fhp.exp15_sd_cfr_rich_ae_72h.report \
  --source /path/to/downloaded/run --output /path/to/analysis
python -m experiments.fhp.exp15_sd_cfr_rich_ae_72h.evaluate run \
  --source /path/to/downloaded/run --output /path/to/evaluation \
  --workers 8 --skip-lbr
```

These diagnostics are playing-strength measures, not exact exploitability or a
convergence certificate. No thesis results should be updated until the
continuations and their requested evaluations have completed.
