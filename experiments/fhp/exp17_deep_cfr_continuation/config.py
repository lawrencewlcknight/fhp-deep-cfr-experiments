"""Frozen inputs for the continuation. The trainer itself comes from the original archive."""
import json
import re
from pathlib import Path

from experiments.fhp.deep_cfr_paper_fhp_72h_additional_seeds import config as original

PROJECT = "praxis-citron-391817"
REGION = "us-central1"
BUCKET = f"gs://{PROJECT}-fhp-deep-cfr-results"
SERVICE_ACCOUNT = f"fhp-deep-cfr-runner@{PROJECT}.iam.gserviceaccount.com"
SEEDS = original.COMPLETE_COHORT_SEEDS
MANIFEST = json.loads(Path(__file__).with_name("parent_manifest.json").read_text())
REFERENCE = f"{BUCKET}/{original.ORIGINAL_RUN_ID}"
ARCHIVE = f"{REFERENCE}/source/source.tar.gz#{MANIFEST['source_generation']}"
ENVIRONMENT = (f"{REFERENCE}/seed_1234/environment_requirements.txt"
               f"#{MANIFEST['environment_generation']}")


def validate_run_id(run_id):
    if not re.fullmatch(r"fhp-exp17-[a-z0-9][a-z0-9-]{0,45}[a-z0-9]", run_id):
        raise ValueError("Choose a fresh fhp-exp17-... run ID")


def plan(seed, run_id):
    """Pin the target to the original endpoint, even when an extension is retried."""
    validate_run_id(run_id)
    parent = MANIFEST["parents"][str(seed)]
    prior = f"{BUCKET}/{parent['run_id']}/seed_{seed}"
    target_seconds = parent["active_training_seconds"] + 3600 * MANIFEST["additional_active_hours"]
    return dict(experiment_id=MANIFEST["experiment_id"], run_id=run_id, seed=seed,
                parent=parent, parent_uri=prior,
                checkpoint_uri=f"{prior}/checkpoints/latest.pt#{parent['generation']}",
                source_uri=ARCHIVE, source_sha256=original.SOURCE_ARCHIVE_SHA256,
                environment_uri=ENVIRONMENT, environment_sha256=MANIFEST["environment_sha256"],
                additional_active_hours=MANIFEST["additional_active_hours"],
                target_active_hours=target_seconds / 3600)
