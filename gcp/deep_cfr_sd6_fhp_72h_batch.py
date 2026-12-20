#!/usr/bin/env python3
"""Prepare Experiment 14 source and jobs; submission is a separate command."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gcp.deep_cfr_paper_fhp_72h_batch import _source_script, parse_seeds, _gcs_uri
from experiments.fhp.deep_cfr_sd6_72h.config import SEEDS

PROJECT = "praxis-citron-391817"
# Compute runs in the US; the existing output bucket remains in europe-west1.
REGION = "us-central1"
BUCKET = f"gs://{PROJECT}-fhp-deep-cfr-results"
SERVICE_ACCOUNT = f"fhp-deep-cfr-runner@{PROJECT}.iam.gserviceaccount.com"
MODULE = "experiments.fhp.deep_cfr_sd6_72h.run"
NEW_PATHS = ("experiments/fhp/deep_cfr_sd6_72h",
             "gcp/deep_cfr_sd6_fhp_72h_batch.py",
             "deep_cfr_poker/structured_deep_cfr.py",
             "deep_cfr_poker/solver.py", "deep_cfr_poker/sd_cfr_parallel.py",
             "deep_cfr_poker/snapshots.py", "fhp_evaluation/loaders.py",
             "tests/test_sd6_deep_cfr_72h.py")


def prepare_source(root, destination):
    """Base on committed HEAD; overlay only files belonging to this experiment.

    Unrelated working-tree edits are deliberately excluded from cloud source.
    """
    root, destination = Path(root), Path(destination)
    base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    archive = subprocess.check_output(["git", "archive", "HEAD"], cwd=root)
    overlay = {}
    for relative in NEW_PATHS:
        p = root / relative
        files = sorted(p.rglob("*")) if p.is_dir() else [p]
        for file in files:
            if file.is_file() and file.suffix in {".py", ".md", ".json", ".txt"}:
                overlay[str(file.relative_to(root))] = file.read_bytes()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as original, tarfile.open(destination, "w:gz") as out:
        for member in original:
            if member.name not in overlay:
                out.addfile(member, original.extractfile(member) if member.isfile() else None)
        for name, data in overlay.items():
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(data), 0o644
            out.addfile(member, io.BytesIO(data))
        data = json.dumps({"base_commit": base_sha, "overlay_sha256": {
            name: hashlib.sha256(data).hexdigest() for name, data in overlay.items()
        }}, indent=2).encode()
        member = tarfile.TarInfo("experiment14_source_manifest.json")
        member.size = len(data)
        out.addfile(member, io.BytesIO(data))
    return hashlib.sha256(destination.read_bytes()).hexdigest()


def build_job(*, source_uri, source_sha256, output_uri, kind="train", resume=False,
              seeds=None, service_account=SERVICE_ACCOUNT, region=REGION):
    if kind not in {"train", "smoke", "pilot"}:
        raise ValueError("Invalid job kind")
    if not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise ValueError("Full source SHA256 required")
    if any(not _gcs_uri(uri) or not uri[5:].partition("/")[2]
           for uri in (source_uri, output_uri)):
        raise ValueError("GCS object source and run output prefix required")
    if resume and kind != "train":
        raise ValueError("Only production jobs can resume")
    # Stage the study: seed 1234 now; further seeds require an explicit selection.
    seeds = tuple(seeds if seeds is not None else SEEDS[:1])
    if not seeds or len(set(seeds)) != len(seeds) or any(s not in SEEDS for s in seeds):
        raise ValueError("Choose distinct seeds from the original five-seed cohort")
    if kind != "train" and len(seeds) != 1:
        raise ValueError("Smoke and pilot use one seed")
    flags = " --smoke --training-hours 0.000000001" if kind == "smoke" else " --training-hours 72"
    if kind == "pilot":
        flags += " --max-blocks 1"
    if resume:
        flags += " --resume"
    source = _source_script(argparse.Namespace(repo_ref=None, source_archive_uri=source_uri,
                                              source_archive_sha256=source_sha256))
    q = shlex.quote
    identity = json.dumps(dict(experiment=14, source_archive_uri=source_uri,
                               source_archive_sha256=source_sha256), sort_keys=True)
    script = f'''#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/exp14-matplotlib XDG_CACHE_HOME=/tmp/exp14-cache
export PIP_CACHE_DIR=/tmp/exp14-pip-cache
SEEDS=({' '.join(map(str, seeds))})
TASK_INDEX="${{BATCH_TASK_INDEX:-0}}"
[[ "$TASK_INDEX" =~ ^[0-9]+$ ]] && (( TASK_INDEX < ${{#SEEDS[@]}} ))
SOURCE_SEED="${{SEEDS[$TASK_INDEX]}}"
export PYTHONHASHSEED="$SOURCE_SEED"
WORK_ROOT="/workspace/exp14-$TASK_INDEX"
REPOSITORY="$WORK_ROOT/repository"
OUTPUT_DIR="$WORK_ROOT/output"
REMOTE_TASK={q(output_uri.rstrip('/'))}/seed_$SOURCE_SEED
mkdir -p "$REPOSITORY" "$OUTPUT_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y python3-venv python3-pip python3-dev ca-certificates time
{source}
python3 - "$SOURCE_SEED" {q(identity)} > "$WORK_ROOT/cloud_source.json" <<'IDENTITY_PY'
import json, sys
data = json.loads(sys.argv[2])
data["seed"] = int(sys.argv[1])
print(json.dumps(data, indent=2, sort_keys=True))
IDENTITY_PY
if [[ {1 if resume else 0} = 1 ]]; then
  gcloud storage rsync --recursive "$REMOTE_TASK" "$OUTPUT_DIR"
  test -f "$OUTPUT_DIR/checkpoints/latest.pt"
  cmp "$OUTPUT_DIR/cloud_source.json" "$WORK_ROOT/cloud_source.json"
else
  gcloud storage cp --if-generation-match=0 "$WORK_ROOT/cloud_source.json" "$REMOTE_TASK/cloud_run_claim.json"
  cp "$WORK_ROOT/cloud_source.json" "$OUTPUT_DIR/cloud_source.json"
fi
cp "$REPOSITORY/experiment14_source_manifest.json" "$OUTPUT_DIR/"
publish_on_exit() {{
  code=$?
  trap - EXIT
  set +e
  gcloud storage rsync --recursive --exclude='(^|/).*\\.tmp$' "$OUTPUT_DIR" "$REMOTE_TASK"
  upload_code=$?
  if (( code != 0 )); then exit "$code"; fi
  exit "$upload_code"
}}
trap publish_on_exit EXIT
unset PYTHONHOME PYTHONPATH __PYVENV_LAUNCHER__
/usr/bin/python3 -m venv --copies "$WORK_ROOT/venv"
source "$WORK_ROOT/venv/bin/activate"
python -m pip install --upgrade pip setuptools wheel
# Frozen resolved environment from completed Leduc Experiment 33 (CPU PyTorch 2.8).
python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \\
  -r "$REPOSITORY/experiments/fhp/deep_cfr_sd6_72h/requirements-cloud.txt"
python -m pip install --no-deps --no-build-isolation -e "$REPOSITORY"
python -m pip check
python -m pip freeze --exclude-editable > "$WORK_ROOT/environment_requirements.txt"
if [[ {1 if resume else 0} = 1 ]]; then
  cmp "$OUTPUT_DIR/environment_requirements.txt" "$WORK_ROOT/environment_requirements.txt"
else
  cp "$WORK_ROOT/environment_requirements.txt" "$OUTPUT_DIR/environment_requirements.txt"
fi
cd "$REPOSITORY"
RUN_RAY_DEEP_CFR_TESTS=1 python -m pytest tests/test_sd6_deep_cfr_72h.py tests/test_replay.py tests/test_sd_cfr_parallel.py tests/test_sd_cfr_parallel_efficiency.py -q
/usr/bin/time -v -o "$OUTPUT_DIR/resource_usage.txt" \\
  python -m {MODULE} --output-dir "$OUTPUT_DIR" --seed "$SOURCE_SEED" \\
  --torch-threads 1 --sync-uri "$REMOTE_TASK"{flags}
'''
    return {
        "taskGroups": [{"taskCount": len(seeds), "parallelism": len(seeds),
            "taskCountPerNode": 1, "taskSpec": {
                "runnables": [{"script": {"text": script}}],
                "computeResource": {"cpuMilli": 16000, "memoryMib": 60000},
                "maxRetryCount": 0,
                "maxRunDuration": "604800s" if kind == "train" else "14400s"}}],
        "allocationPolicy": {"location": {"allowedLocations": [f"regions/{region}"]},
            "serviceAccount": {"email": service_account},
            "instances": [{"policy": {"machineType": "n2-standard-16",
                "provisioningModel": "STANDARD",
                "bootDisk": {"sizeGb": 200, "type": "pd-balanced"}}}]},
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
        "labels": {"experiment": "fhp-deep-cfr-exp14-sd6", "stage": kind},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--source-sha256", help="Reuse an existing immutable archive, including for recovery")
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--service-account", default=SERVICE_ACCOUNT)
    parser.add_argument("--region", default=REGION)
    parser.add_argument("--kind", choices=("train", "smoke", "pilot"), default="train")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seeds", type=parse_seeds,
                        help="Default: 1234 only. Explicitly select additional seeds for a later batch.")
    args = parser.parse_args()
    if bool(args.source_archive) == bool(args.source_sha256):
        parser.error("Choose --source-archive to prepare source or --source-sha256 to reuse it")
    digest = args.source_sha256 or prepare_source(Path(__file__).resolve().parents[1], args.source_archive)
    job = build_job(source_uri=args.source_uri, source_sha256=digest,
        output_uri=args.output_uri, kind=args.kind, resume=args.resume, seeds=args.seeds,
        service_account=args.service_account, region=args.region)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(job, indent=2) + "\n")
    print(json.dumps({"source_sha256": digest, "job_json": str(args.output),
                      "submitted": False}))


if __name__ == "__main__":
    main()
