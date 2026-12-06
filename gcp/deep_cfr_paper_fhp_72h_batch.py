#!/usr/bin/env python3
"""Generate, but never submit, the conventional FHP Deep CFR Experiment 10 job."""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
from pathlib import Path

REPO_URL = "https://github.com/lawrencewlcknight/fhp-deep-cfr-experiments.git"
MODULE = "experiments.fhp.deep_cfr_paper_fhp_72h.run"
BUCKET_ROOT = "gs://clever-overview-399515-fhp-deep-cfr-results"
SERVICE_ACCOUNT = "fhp-deep-cfr-runner@clever-overview-399515.iam.gserviceaccount.com"


def _q(value) -> str:
    return shlex.quote(str(value))


def parse_seeds(value: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from exc
    if not seeds or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("provide at least one seed, without duplicates")
    if any(seed < 0 or seed >= 2**32 for seed in seeds):
        raise argparse.ArgumentTypeError("seeds must lie between 0 and 2**32 - 1")
    return seeds


def _gcs_uri(value: str) -> bool:
    return bool(re.fullmatch(r"gs://[^/\s]+(?:/[^\s]*)?", value))


def wall_hours(args) -> float:
    return args.max_wall_hours if args.max_wall_hours is not None else (
        2.0 if args.kind == "smoke" else 168.0)


def validate_args(args) -> None:
    if bool(args.repo_ref) == bool(args.source_archive_uri):
        raise ValueError("select exactly one source: --repo-ref or --source-archive-uri")
    if args.repo_ref and not re.fullmatch(r"[0-9a-fA-F]{40}", args.repo_ref):
        raise ValueError("--repo-ref must be a full 40-character commit SHA, not a branch")
    if args.source_archive_uri:
        if not _gcs_uri(args.source_archive_uri) or not args.source_archive_uri[5:].partition("/")[2]:
            raise ValueError("--source-archive-uri must identify an object in gs://")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", args.source_archive_sha256 or ""):
            raise ValueError("an archive requires --source-archive-sha256 with all 64 hexadecimal digits")
    elif args.source_archive_sha256:
        raise ValueError("--source-archive-sha256 requires --source-archive-uri")
    reference_environment_uri = getattr(args, "reference_environment_uri", None)
    if reference_environment_uri is not None and (
        not _gcs_uri(reference_environment_uri)
        or not reference_environment_uri[5:].partition("/")[2]
    ):
        raise ValueError("--reference-environment-uri must identify an object in gs://")
    cohort = getattr(args, "cohort_metadata", None)
    if cohort is not None and not isinstance(cohort, dict):
        raise ValueError("cohort_metadata must be a dictionary")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        raise ValueError("--run-id must contain only letters, digits, underscores and hyphens")
    if not _gcs_uri(args.bucket_root):
        raise ValueError("--bucket-root must be a gs:// bucket or prefix")
    if not args.service_account or not args.repo_url:
        raise ValueError("service account and repository URL must not be empty")
    if not math.isfinite(args.training_hours) or args.training_hours <= 0:
        raise ValueError("--training-hours must be positive and finite")
    wall = wall_hours(args)
    if not math.isfinite(wall) or wall <= 0 or wall > 14 * 24:
        raise ValueError("--max-wall-hours must be positive, finite and no greater than 336")
    if args.kind == "train" and wall <= args.training_hours:
        raise ValueError("wall-time limit must exceed active training hours")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("provide at least one distinct seed")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        raise ValueError("seeds must lie between 0 and 2**32 - 1")
    if args.parallelism is not None and args.parallelism < 1:
        raise ValueError("--parallelism must be positive")
    if args.max_iterations is not None and args.max_iterations < 1:
        raise ValueError("--max-iterations must be positive")
    if args.kind == "smoke" and args.resume:
        raise ValueError("smoke runs cannot resume production runs")


def _source_script(args) -> str:
    if args.repo_ref:
        return f"""git clone --filter=blob:none --no-checkout {_q(args.repo_url)} "$REPOSITORY"
git -C "$REPOSITORY" checkout --detach {_q(args.repo_ref.lower())}
test "$(git -C "$REPOSITORY" rev-parse HEAD)" = {_q(args.repo_ref.lower())}
"""
    # Validate the digest before opening the archive; forbid links, devices and
    # paths escaping the extraction root, including archives made on older Python.
    return f"""gcloud storage cp {_q(args.source_archive_uri)} "$WORK_ROOT/source.tar.gz"
python3 - "$WORK_ROOT/source.tar.gz" "$REPOSITORY" {_q(args.source_archive_sha256.lower())} <<'SOURCE_PY'
import hashlib
import pathlib
import sys
import tarfile
archive, destination, expected = sys.argv[1:]
digest = hashlib.sha256()
with open(archive, "rb") as handle:
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(block)
if digest.hexdigest() != expected:
    raise SystemExit("Source archive SHA256 does not match the submitted job")
root = pathlib.Path(destination).resolve()
root.mkdir(parents=True, exist_ok=True)
with tarfile.open(archive, "r:*") as bundle:
    for member in bundle.getmembers():
        target = (root / member.name).resolve()
        if not target.is_relative_to(root) or not (member.isfile() or member.isdir()):
            raise SystemExit("Unsafe source archive member: " + member.name)
    bundle.extractall(root)
if not (root / "requirements.txt").is_file() or not (root / "pyproject.toml").is_file():
    raise SystemExit("Source archive must contain repository files at its root")
SOURCE_PY
"""


def _fresh_environment_script(args) -> str:
    uri = getattr(args, "reference_environment_uri", None)
    if uri is None:
        return '  python -m pip install --no-cache-dir --no-build-isolation -r "$REPOSITORY/requirements.txt"'
    return f"""  gcloud storage cp {_q(uri)} "$OUTPUT_DIR/reference_environment_requirements.txt"
  test -s "$OUTPUT_DIR/reference_environment_requirements.txt"
  python - "$OUTPUT_DIR/reference_environment_requirements.txt" {_q(uri)} > "$OUTPUT_DIR/reference_environment.json" <<'ENVIRONMENT_PY'
import hashlib
import json
import pathlib
import sys
print(json.dumps({{"uri": sys.argv[2], "sha256": hashlib.sha256(
    pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()}}, indent=2, sort_keys=True))
ENVIRONMENT_PY
  python -m pip install --no-cache-dir --no-build-isolation \\
    --extra-index-url https://download.pytorch.org/whl/cpu \\
    -r "$OUTPUT_DIR/reference_environment_requirements.txt"
"""


def _script(args) -> str:
    seeds = " ".join(str(seed) for seed in args.seeds)
    hours = 0.00001 if args.kind == "smoke" else args.training_hours
    flags = " --smoke" if args.kind == "smoke" else ""
    if args.resume:
        flags += " --resume"
    if args.max_iterations is not None:
        flags += f" --max-iterations {int(args.max_iterations)}"
    source = {"experiment": 10, "source_mode": "archive" if args.source_archive_uri else "git",
              "repo_url": args.repo_url,
              "git_commit": args.repo_ref.lower() if args.repo_ref else None,
              "source_archive_uri": args.source_archive_uri,
              "source_archive_sha256": (args.source_archive_sha256.lower()
                                          if args.source_archive_sha256 else None)}
    reference_environment_uri = getattr(args, "reference_environment_uri", None)
    if reference_environment_uri is not None:
        source["reference_environment_uri"] = reference_environment_uri
    cohort = getattr(args, "cohort_metadata", None)
    if cohort is not None:
        source["cohort"] = cohort
    source_json = json.dumps(source, sort_keys=True)
    # Synchronous uploads cannot race checkpoint replacement by a running writer.
    return f"""#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES=""
export MPLCONFIGDIR=/tmp/exp10-matplotlib
export PIP_CACHE_DIR=/tmp/exp10-pip-cache
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

BUCKET_ROOT={_q(args.bucket_root.rstrip('/'))}
RUN_ID={_q(args.run_id)}
SEEDS=({seeds})
TASK_INDEX="${{BATCH_TASK_INDEX:-0}}"
if [[ ! "$TASK_INDEX" =~ ^[0-9]+$ ]] || (( TASK_INDEX >= ${{#SEEDS[@]}} )); then
  echo "Invalid Batch task index: $TASK_INDEX" >&2
  exit 2
fi
SOURCE_SEED="${{SEEDS[$TASK_INDEX]}}"
WORK_ROOT="/workspace/exp10-$TASK_INDEX-${{BATCH_TASK_RETRY_ATTEMPT:-0}}"
REPOSITORY="$WORK_ROOT/repository"
OUTPUT_DIR="$WORK_ROOT/output"
VENV_ROOT="$WORK_ROOT/venv"
REMOTE_TASK="$BUCKET_ROOT/$RUN_ID/seed_$SOURCE_SEED"

if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y git ca-certificates python3-pip python3-dev python3-venv
command -v gcloud >/dev/null
mkdir -p "$WORK_ROOT" "$MPLCONFIGDIR" "$PIP_CACHE_DIR"
{_source_script(args)}
unset PYTHONHOME PYTHONPATH __PYVENV_LAUNCHER__
/usr/bin/python3 -m venv --copies "$VENV_ROOT"
source "$VENV_ROOT/bin/activate"
cd "$REPOSITORY"

python - "$SOURCE_SEED" {_q(source_json)} > "$WORK_ROOT/cloud_source.json" <<'CLAIM_PY'
import json
import sys
payload = json.loads(sys.argv[2])
payload["seed"] = int(sys.argv[1])
print(json.dumps(payload, indent=2, sort_keys=True))
CLAIM_PY

if [[ {1 if args.resume else 0} = 1 ]]; then
  mkdir -p "$OUTPUT_DIR"
  gcloud storage rsync --recursive "$REMOTE_TASK" "$OUTPUT_DIR"
  test -f "$OUTPUT_DIR/checkpoints/latest.pt"
  test -s "$OUTPUT_DIR/environment_requirements.txt"
  python - "$OUTPUT_DIR/cloud_source.json" "$WORK_ROOT/cloud_source.json" <<'RESUME_PY'
import json
import sys
with open(sys.argv[1]) as handle:
    saved = json.load(handle)
with open(sys.argv[2]) as handle:
    current = json.load(handle)
for key in ("experiment", "seed", "source_mode", "git_commit", "source_archive_sha256",
            "reference_environment_uri", "cohort"):
    if saved.get(key) != current.get(key):
        raise SystemExit("Resume source identity changed: " + key)
RESUME_PY
else
  # Atomic creation refuses a reused run/seed prefix, including concurrent jobs.
  gcloud storage cp --if-generation-match=0 \\
    "$WORK_ROOT/cloud_source.json" "$REMOTE_TASK/cloud_run_claim.json"
  mkdir -p "$OUTPUT_DIR"
  cp "$WORK_ROOT/cloud_source.json" "$OUTPUT_DIR/cloud_source.json"
fi

publish_on_exit() {{
  training_exit=$?
  trap - EXIT
  set +e
  upload_exit=0
  if [[ -d "$OUTPUT_DIR" ]]; then
    gcloud storage rsync --recursive --exclude='(^|/).*\\.(tmp|partial)(\\.[^/]*)?$' \\
      "$OUTPUT_DIR" "$REMOTE_TASK"
    upload_exit=$?
  fi
  if (( training_exit != 0 )); then exit "$training_exit"; fi
  exit "$upload_exit"
}}
trap publish_on_exit EXIT

python -m pip install --upgrade pip setuptools wheel
if [[ {1 if args.resume else 0} = 1 ]]; then
  python -m pip install --no-cache-dir --no-build-isolation \\
    --extra-index-url https://download.pytorch.org/whl/cpu \\
    -r "$OUTPUT_DIR/environment_requirements.txt"
else
{_fresh_environment_script(args)}
fi
python -m pip install --no-cache-dir --no-build-isolation --no-deps -e "$REPOSITORY"
python -m pip check
# Exclude the editable checkout's VM path; source identity is recorded separately.
python -m pip freeze --exclude-editable > "$OUTPUT_DIR/environment_requirements.txt"

python -m {MODULE} train \\
  --output-dir "$OUTPUT_DIR" --seed "$SOURCE_SEED" \\
  --training-hours {_q(hours)} --device cpu --torch-num-threads 8 \\
  --sync-uri "$REMOTE_TASK"{flags}
"""


def build_job(args) -> dict:
    validate_args(args)
    count = len(args.seeds)
    parallelism = min(count, args.parallelism if args.parallelism is not None else count)
    return {
        "taskGroups": [{
            "taskSpec": {
                "runnables": [{"script": {"text": _script(args)}}],
                "computeResource": {"cpuMilli": 8000, "memoryMib": 60000},
                "maxRetryCount": 0,
                "maxRunDuration": f"{math.ceil(wall_hours(args) * 3600)}s",
            },
            "taskCount": count,
            "parallelism": parallelism,
            "taskCountPerNode": 1,
        }],
        "allocationPolicy": {
            "serviceAccount": {"email": args.service_account},
            "instances": [{"policy": {
                "machineType": "n2-highmem-8",
                "provisioningModel": "STANDARD",
                "bootDisk": {"sizeGb": 200, "type": "pd-balanced"},
            }}],
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
        "labels": {"experiment": "fhp-deep-cfr-exp10-paper", "stage": args.kind},
    }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("train", "smoke"), default="train")
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo-ref", help="Full committed and pushed 40-character Git SHA")
    source.add_argument("--source-archive-uri", help="GCS source tar archive, with repository files at its root")
    parser.add_argument("--source-archive-sha256", help="Required SHA256 of the exact source archive bytes")
    parser.add_argument("--reference-environment-uri",
                        help="GCS dependency lock from the original run, used for fresh initialization")
    parser.add_argument("--repo-url", default=REPO_URL)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--bucket-root", default=BUCKET_ROOT)
    parser.add_argument("--service-account", default=SERVICE_ACCOUNT)
    parser.add_argument("--seeds", type=parse_seeds, default=(1234,))
    parser.add_argument("--parallelism", type=int, default=None)
    parser.add_argument("--training-hours", type=float, default=72.0,
                        help="Cumulative active training target, including when resuming")
    parser.add_argument("--max-wall-hours", type=float, default=None,
                        help="Whole task cap; defaults to 168 hours for training, 2 for smoke")
    parser.add_argument("--max-iterations", type=int, default=None,
                        help="Optional production-config timing pilot; not completion of 72 hours")
    parser.add_argument("--resume", action="store_true",
                        help="Continue the same run-id/seed prefix and exact source identity")
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    try:
        job = build_job(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}; no job has been submitted.")


if __name__ == "__main__":
    main()
