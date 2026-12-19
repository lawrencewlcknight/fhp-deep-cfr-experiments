# Experiment infrastructure preferences

For future experiments, run VMs and Google Cloud Batch jobs in `us-central1`
and save outputs in regional Google Cloud Storage buckets in `europe-west1`.
This is the user's preference recorded on 19 December 2026.

The FHP Deep CFR output bucket
`gs://praxis-citron-391817-fhp-deep-cfr-results` is in `europe-west1`.
Keep the compute region separate from the output bucket location in launchers
and launch instructions. Preserve historical job locations in run records.
