#!/usr/bin/env python3
"""Generate Experiment 12: four additional seeds of the exact FHP Deep CFR run.

This writes JSON only. The workers execute the original archived Experiment 10
trainer, with its dependency lock, so no new learner implementation is involved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Support both `python gcp/this_file.py` and import/module execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gcp import deep_cfr_paper_fhp_72h_batch as baseline
from experiments.fhp.deep_cfr_paper_fhp_72h_additional_seeds import config


def build_job(args):
    seeds = args.seeds
    if seeds is None:
        seeds = config.ADDITIONAL_SEEDS[:1] if args.kind == "smoke" else config.ADDITIONAL_SEEDS
    if not seeds or any(seed not in config.ADDITIONAL_SEEDS for seed in seeds):
        raise ValueError("Select only additional seeds 2025,31415,27182,16180; seed 1234 already has its own run")
    if args.run_id == config.ORIGINAL_RUN_ID:
        raise ValueError("Use a new run-id for the four-seed extension")
    if args.parallelism is not None and args.parallelism > len(seeds):
        raise ValueError("Parallelism cannot exceed the selected additional seed count")
    specification = argparse.Namespace(
        kind=args.kind, output=args.output, run_id=args.run_id,
        seeds=tuple(seeds), parallelism=args.parallelism,
        repo_ref=None, repo_url=baseline.REPO_URL,
        source_archive_uri=config.SOURCE_ARCHIVE_URI,
        source_archive_sha256=config.SOURCE_ARCHIVE_SHA256,
        reference_environment_uri=config.REFERENCE_ENVIRONMENT_URI,
        cohort_metadata=config.cohort_metadata(),
        bucket_root=args.bucket_root, service_account=args.service_account,
        training_hours=config.TRAINING_HOURS, max_wall_hours=args.max_wall_hours,
        max_iterations=None, resume=args.resume,
    )
    job = baseline.build_job(specification)
    job["labels"].update(experiment="fhp-deep-cfr-exp12-seeds", parent="fhp-exp10")
    return job


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--kind", choices=("train", "smoke"), default="train")
    parser.add_argument("--seeds", type=baseline.parse_seeds, default=None,
                        help="Default: all four additional seeds; seed 2025 for smoke. Subsets support recovery.")
    parser.add_argument("--parallelism", type=int, default=None,
                        help="Default: one VM per selected seed, all running concurrently")
    parser.add_argument("--max-wall-hours", type=float, default=None,
                        help="Defaults to 168 hours for training, 2 for smoke; active training remains 72h")
    parser.add_argument("--bucket-root", default=baseline.BUCKET_ROOT)
    parser.add_argument("--service-account", default=baseline.SERVICE_ACCOUNT)
    parser.add_argument("--resume", action="store_true",
                        help="Resume selected extension seeds using their existing run-id and saved state")
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        job = build_job(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}; no job has been submitted.")
    return job


if __name__ == "__main__":
    main()
