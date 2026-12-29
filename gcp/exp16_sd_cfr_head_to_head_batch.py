#!/usr/bin/env python3
"""Prepare a pinned, single-VM FHP Experiment 16 job without submitting it."""

from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import shlex
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from experiments.fhp.exp15_sd_cfr_rich_ae_72h.resources import (
    CPU_MILLI,
    MACHINE_TYPE,
    TASK_MEMORY_MIB,
)
from experiments.fhp.exp16_sd_cfr_head_to_head.inputs import (
    BUCKET,
    CONTINUATION,
    HERE,
    PLAN_FILE,
    checksum,
)

PROJECT = "praxis-citron-391817"
REGION = "us-central1"
SERVICE_ACCOUNT = f"fhp-deep-cfr-runner@{PROJECT}.iam.gserviceaccount.com"
MODULE = "experiments.fhp.exp16_sd_cfr_head_to_head"
LEAGUE = HERE.parent / "retrospective_sd_cfr_internal_evaluation"


def prepare_source(destination):
    files = [
        ROOT / "experiments/__init__.py", HERE.parent / "__init__.py",
        LEAGUE / "__init__.py", LEAGUE / "run.py", CONTINUATION, PLAN_FILE,
        ROOT / "deep_cfr_poker/rich_ae/provenance.json",
    ]
    for folder in (ROOT / "deep_cfr_poker", ROOT / "fhp_evaluation", HERE):
        files.extend(folder.rglob("*.py"))
    # Rebuilding unchanged code must reproduce the same object, including its gzip header.
    with destination.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as archive:
            for path in sorted(files):
                data = path.read_bytes()
                member = tarfile.TarInfo(str(path.relative_to(ROOT)))
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    return checksum(destination)


def validate_name(name):
    if not re.fullmatch(r"fhp-exp16-[a-z0-9][a-z0-9-]{0,50}[a-z0-9]", name):
        raise ValueError("Use a fresh fhp-exp16-... Batch job name")


def build_job(name, sha, *, scope, through, workers, resume_from=None):
    validate_name(name)
    if scope not in ("primary", "temporal", "full") or through not in ("pilot", "production"):
        raise ValueError("Invalid run budget or phase")
    if not re.fullmatch("[0-9a-f]{64}", sha) or not 1 <= workers <= 16:
        raise ValueError("Expected a source SHA256 and 1 to 16 workers")
    remote = f"{BUCKET}/{name}"
    restore = ""
    if resume_from:
        validate_name(resume_from)
        if name == resume_from or through != "production":
            raise ValueError("Resume production into a new run prefix")
        previous = f"{BUCKET}/{resume_from}/results"
        restore = f'''
gcloud storage cp {previous}/protocol.json {previous}/streams.json "$RESULTS/"
gcloud storage rsync --recursive {previous}/production "$RESULTS/production"
'''
    script = f'''#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORK=/workspace/exp16
REMOTE={remote}
RESULTS="$WORK/results"
export MPLCONFIGDIR="$WORK/matplotlib" UV_PYTHON_INSTALL_DIR="$WORK/python"
mkdir -p "$WORK/repo" "$RESULTS" "$MPLCONFIGDIR"
gcloud storage cp "$REMOTE/source.tar.gz" "$WORK/source.tar.gz"
echo "{sha}  $WORK/source.tar.gz" | sha256sum --check -
tar xzf "$WORK/source.tar.gz" -C "$WORK/repo"
cd "$WORK/repo"
if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y curl ca-certificates python3
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORK/bin" UV_NO_MODIFY_PATH=1 sh
"$WORK/bin/uv" venv --python 3.11.18 --seed "$WORK/venv"
source "$WORK/venv/bin/activate"
python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
  numpy==1.26.4 scipy==1.13.1 torch==2.7.0+cpu open_spiel==1.6.3 matplotlib==3.10.3 \
  tqdm==4.66.4 dill==0.4.0 pydot==4.0.1 ml-collections==1.1.0
python -m pip check
python -c 'from {MODULE}.inputs import check_bucket; check_bucket()'
echo '{sha}' > "$WORK/claim.txt"
gcloud storage cp --if-generation-match=0 "$WORK/claim.txt" "$REMOTE/claim.txt"
{restore}
python -m {MODULE}.inputs --stage "$WORK/policies" > "$WORK/transfer.json"
gcloud storage cp "$WORK/transfer.json" "$REMOTE/transfer.json"
sync_results() {{
  gcloud storage rsync --recursive --exclude='.*[.]tmp$|^SUCCESS[.]json$' "$RESULTS" "$REMOTE/results"
}}
while sleep 120; do sync_results || echo "Retrying results sync at next interval" >&2; done &
SYNC_PID=$!
finish() {{
  code=$?
  trap - EXIT
  kill "$SYNC_PID" 2>/dev/null || true
  wait "$SYNC_PID" 2>/dev/null || true
  sync_results || exit 1
  if [[ $code == 0 && -f "$RESULTS/SUCCESS.json" ]]; then
    gcloud storage cp --if-generation-match=0 "$RESULTS/SUCCESS.json" "$REMOTE/results/SUCCESS.json"
  fi
  exit "$code"
}}
trap finish EXIT
python -m {MODULE}.run --source-root "$WORK/policies" --output "$RESULTS" \
  --scope {scope} --through {through} --workers {workers}
'''
    spec = dict(runnables=[dict(script=dict(text=script))],
                computeResource=dict(cpuMilli=CPU_MILLI, memoryMib=TASK_MEMORY_MIB),
                maxRetryCount=0, maxRunDuration="14400s" if through == "pilot" else "345600s")
    policy = dict(machineType=MACHINE_TYPE, provisioningModel="STANDARD",
                  bootDisk=dict(sizeGb=100, type="pd-balanced"))
    return dict(taskGroups=[dict(taskCount=1, parallelism=1, taskCountPerNode=1, taskSpec=spec)],
                allocationPolicy=dict(location=dict(allowedLocations=[f"regions/{REGION}"]),
                                      serviceAccount=dict(email=SERVICE_ACCOUNT), instances=[dict(policy=policy)]),
                logsPolicy=dict(destination="CLOUD_LOGGING"),
                labels=dict(experiment="fhp-exp16", stage=through, scope=scope))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--scope", choices=("primary", "temporal", "full"), default="full")
    parser.add_argument("--through", choices=("pilot", "production"), default="pilot")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--resume-from", help="Stopped production job to copy verified shards from")
    parser.add_argument("--directory", type=Path, default=ROOT / "outputs/batch")
    args = parser.parse_args()
    validate_name(args.name)
    directory = args.directory.resolve() / args.name
    directory.mkdir(parents=True, exist_ok=False)
    sha = prepare_source(directory / "source.tar.gz")
    job = build_job(args.name, sha, scope=args.scope, through=args.through,
                    workers=args.workers, resume_from=args.resume_from)
    (directory / "job.json").write_text(json.dumps(job, indent=2) + "\n")
    script = f'''#!/usr/bin/env bash
set -Eeuo pipefail
cd {shlex.quote(str(ROOT))}
python3 -m {MODULE}.inputs
cd {shlex.quote(str(directory))}
gcloud storage cp --if-generation-match=0 source.tar.gz {BUCKET}/{args.name}/source.tar.gz
gcloud batch jobs submit {args.name} --project={PROJECT} --location={REGION} --config=job.json
'''
    (directory / "submit.sh").write_text(script)
    print(f"Prepared {args.through}, scope {args.scope}, {args.workers} workers. No job submitted.")
    print(f"bash {shlex.quote(str(directory / 'submit.sh'))}")


if __name__ == "__main__":
    main()
