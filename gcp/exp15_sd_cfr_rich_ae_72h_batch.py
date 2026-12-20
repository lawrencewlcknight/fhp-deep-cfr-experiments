#!/usr/bin/env python3
"""Prepare pinned Experiment 15 source and Batch jobs; never submit implicitly."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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

from experiments.fhp.exp15_sd_cfr_rich_ae_72h.source import (
    CONTRACT, SOURCE_COMMIT, SOURCE_URI, digest, validate_metadata,
)
from experiments.fhp.exp15_sd_cfr_rich_ae_72h.resources import (
    MACHINE_TYPE, CPU_MILLI, VM_MEMORY_MIB, TASK_MEMORY_MIB,
)

PROJECT = "praxis-citron-391817"
REGION = "us-central1"
BUCKET = f"gs://{PROJECT}-fhp-deep-cfr-results"
SERVICE_ACCOUNT = f"fhp-deep-cfr-runner@{PROJECT}.iam.gserviceaccount.com"
MODULE = "experiments.fhp.exp15_sd_cfr_rich_ae_72h"
DIRECTORY = MODULE.replace(".", "/")
OVERLAYS = (DIRECTORY, "gcp/exp15_sd_cfr_rich_ae_72h_batch.py",
            "tests/test_exp15_sd_cfr_rich_ae_72h.py")


def prepare_source(root, destination):
    """Original learner commit plus only the new continuation harness/tests."""
    root, destination = Path(root), Path(destination)
    archive = subprocess.check_output(["git", "archive", SOURCE_COMMIT], cwd=root)
    overlay = {}
    for relative in OVERLAYS:
        path = root / relative
        for file in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if file.is_file() and file.suffix in {".py", ".json", ".md"}:
                overlay[str(file.relative_to(root))] = file.read_bytes()
    identity = dict(learner_commit=SOURCE_COMMIT,
                    learner_implementation_sha256=CONTRACT["implementation_sha256"],
                    source_run_uri=SOURCE_URI,
                    machine_type=MACHINE_TYPE, cpu_milli=CPU_MILLI,
                    vm_memory_mib=VM_MEMORY_MIB, task_memory_mib=TASK_MEMORY_MIB,
                    overlay_sha256={name: digest(data) for name, data in overlay.items()})
    overlay["experiment15_source_manifest.json"] = json.dumps(identity, indent=2).encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as original, tarfile.open(destination, "w:gz") as out:
        for member in original:
            if member.name not in overlay:
                out.addfile(member, original.extractfile(member) if member.isfile() else None)
        for name, data in overlay.items():
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(data), 0o644
            out.addfile(member, io.BytesIO(data))
    return digest(destination.read_bytes())


def validate_output(uri):
    if not re.fullmatch(r"gs://[a-z0-9][a-z0-9.-]+/[a-z0-9][a-z0-9/_-]*", uri):
        raise ValueError("Expected a GCS bucket and fresh run prefix")
    if uri == SOURCE_URI or uri.startswith(SOURCE_URI + "/") or SOURCE_URI.startswith(uri + "/"):
        raise ValueError("Output must be separate from the historical Experiment 8 run")


def cloud(*args):
    return subprocess.check_output(["gcloud", "storage", *args])


def inventory(uri):
    result = {}
    for line in cloud("ls", "--long", uri + "/").decode().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0].isdigit() and fields[2].startswith("gs://"):
            result[fields[2].removeprefix(uri + "/")] = int(fields[0])
    return result


def preflight(output_uri):
    """Read-only remote check; full content checksums are verified on restore."""
    validate_output(output_uri)
    bucket = "gs://" + output_uri[5:].split("/")[0]
    location = json.loads(cloud("buckets", "describe", bucket, "--format=json"))
    if location.get("location", "").lower() != "europe-west1":
        raise ValueError("Output bucket must be regional europe-west1")

    def check(seed):
        spec = CONTRACT["workers"][str(seed)]
        uri = SOURCE_URI + "/workers/" + spec["task"]
        files = {name: cloud("cat", uri + "/" + name) for name in spec["files"]}
        meta = validate_metadata(files, seed)
        state_files = inventory(uri + "/training_state")
        archive_files = inventory(uri + "/archive")
        for row in [meta["learner"], *(row for b in meta["buffers"] for row in b["arrays"].values())]:
            if state_files.get(row["path"]) != row["size_bytes"]:
                raise ValueError(f"Missing/truncated state: seed {seed}, {row['path']}")
        archive = json.loads(files["archive/time_48h.json"])
        for row in archive["chunks"]:
            if archive_files.get(row["path"]) != row["size_bytes"]:
                raise ValueError(f"Missing/truncated archive: seed {seed}, {row['path']}")
        return dict(seed=seed, active_hours=meta["active_seconds"] / 3600,
                    next_iteration=meta["next_iteration"], archive_chunks=len(archive["chunks"]))

    with ThreadPoolExecutor(max_workers=3) as pool:
        workers = list(pool.map(check, (0, 1, 2)))
    return dict(status="ready", output_bucket_location=location["location"],
                source_uri=SOURCE_URI, workers=workers,
                content_integrity="metadata pinned; large-file SHA256 checked during full-state restore")


def build_job(*, source_uri, source_sha256, output_uri, kind="train",
              region=REGION, service_account=SERVICE_ACCOUNT):
    validate_output(output_uri)
    if kind not in {"smoke", "train"} or not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise ValueError("Expected smoke/train and a full source archive SHA256")
    if not re.fullmatch(r"gs://[a-z0-9][a-z0-9.-]+/.+", source_uri):
        raise ValueError("Expected a GCS source archive object")
    q = shlex.quote
    production = kind == "train"
    train = f'''
SOURCE_TASK="task_$(printf '%03d' "$SEED")_rich_ae_uniform_sd_cfr_48h_seed_$SEED"
gcloud storage rsync --recursive {q(SOURCE_URI + '/workers')}/"$SOURCE_TASK" "$WORK/input"
python -m {MODULE}.train --seed "$SEED" --output-root "$WORK/output" \\
  --resume-state "$WORK/input/training_state/manifest.json" --remote-uri "$REMOTE"
''' if production else ""
    script = f'''#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/exp15-matplotlib XDG_CACHE_HOME=/tmp/exp15-cache
SEED="${{BATCH_TASK_INDEX:-0}}"
case "$SEED" in 0|1|2) ;; *) exit 2 ;; esac
WORK="/workspace/exp15-$SEED"
TASK="task_$(printf '%03d' "$SEED")_rich_ae_uniform_sd_cfr_72h_seed_$SEED"
REMOTE={q(output_uri)}/{'workers/$TASK' if production else 'smoke'}
mkdir -p "$WORK/repository" "$WORK/output" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y git curl ca-certificates python3 python3-venv build-essential
gcloud storage cp {q(source_uri)} "$WORK/source.tar.gz"
echo {q(source_sha256)}'  '"$WORK/source.tar.gz" | sha256sum --check -
tar -xzf "$WORK/source.tar.gz" -C "$WORK/repository"
cd "$WORK/repository"
python3 gcp/exp15_sd_cfr_rich_ae_72h_batch.py preflight --output-uri {q(output_uri)} > "$WORK/preflight.json"
cp experiment15_source_manifest.json "$WORK/cloud_source.json"
gcloud storage cp --if-generation-match=0 "$WORK/cloud_source.json" "$REMOTE/cloud_run_claim.json"
finish() {{
  code=$?
  trap - EXIT
  set +e
  DEST="$WORK/output/workers/$TASK"
  if [[ {1 if production else 0} == 0 ]]; then DEST="$WORK/output"; fi
  mkdir -p "$DEST"
  cp "$WORK/cloud_source.json" "$DEST/cloud_source.json"
  cp "$WORK/preflight.json" "$DEST/source_preflight.json"
  gcloud storage rsync --recursive --exclude='.*[.]tmp$' "$DEST" "$REMOTE"
  upload_code=$?
  if (( code != 0 )); then exit "$code"; fi
  exit "$upload_code"
}}
trap finish EXIT
unset PYTHONHOME PYTHONPATH __PYVENV_LAUNCHER__
export UV_CACHE_DIR=/tmp/uv-cache UV_PYTHON_INSTALL_DIR=/tmp/uv-python
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/tmp/uv-bin UV_NO_MODIFY_PATH=1 sh
export PATH="/tmp/uv-bin:$PATH"
uv python install {q(CONTRACT['runtime']['python'])}
uv venv --python {q(CONTRACT['runtime']['python'])} --seed "$WORK/venv"
source "$WORK/venv/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-cache-dir --no-build-isolation -r requirements.txt 'pytest>=7,<9'
python -m pip install --no-deps -e .
python -m pip check
python - <<'VERIFY'
import torch
from deep_cfr_poker.sd_cfr_training_state import implementation_hash, runtime_contract
from experiments.fhp.exp15_sd_cfr_rich_ae_72h.source import CONTRACT
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert implementation_hash('fhp_hand_board_strategic_ae_v1') == CONTRACT['implementation_sha256']
assert runtime_contract() == CONTRACT['runtime'], (runtime_contract(), CONTRACT['runtime'])
VERIFY
# Numerical state restoration and a real-Ray rich-input continuation gate every VM.
RUN_RAY_SD_CFR_TESTS=1 python -m pytest -q tests/test_exp15_sd_cfr_rich_ae_72h.py \\
  tests/test_sd_cfr_training_state.py
{train}
'''
    count = 3 if production else 1
    return dict(taskGroups=[dict(taskCount=count, parallelism=count, taskCountPerNode=1,
        taskSpec=dict(runnables=[dict(script=dict(text=script))],
                      computeResource=dict(cpuMilli=CPU_MILLI, memoryMib=TASK_MEMORY_MIB),
                      maxRetryCount=0, maxRunDuration="172800s" if production else "14400s"))],
        allocationPolicy=dict(location=dict(allowedLocations=[f"regions/{region}"]),
            serviceAccount=dict(email=service_account), instances=[dict(policy=dict(
                machineType=MACHINE_TYPE, provisioningModel="STANDARD",
                bootDisk=dict(sizeGb=200, type="pd-balanced")))]),
        logsPolicy=dict(destination="CLOUD_LOGGING"),
        labels=dict(experiment="fhp-sdcfr-exp15-rich72", stage=kind))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight"))
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--source-uri")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--region", default=REGION)
    parser.add_argument("--service-account", default=SERVICE_ACCOUNT)
    args = parser.parse_args()
    if args.action == "preflight":
        print(json.dumps(preflight(args.output_uri), indent=2))
        return
    if not args.source_uri or not args.output_dir:
        parser.error("prepare requires --source-uri and --output-dir")
    validate_output(args.output_uri)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive = args.output_dir / "source.tar.gz"
    sha = prepare_source(Path(__file__).resolve().parents[1], archive)
    for kind in ("smoke", "train"):
        job = build_job(source_uri=args.source_uri, source_sha256=sha, output_uri=args.output_uri,
                        kind=kind, region=args.region, service_account=args.service_account)
        (args.output_dir / f"{kind}.json").write_text(json.dumps(job, indent=2) + "\n")
    record = dict(source_sha256=sha, source_uri=args.source_uri, output_uri=args.output_uri,
                  learner_commit=SOURCE_COMMIT, seeds=[0, 1, 2], additional_hours=24,
                  cumulative_hours=72, region=args.region,
                  machine_type=MACHINE_TYPE, cpu_milli=CPU_MILLI,
                  vm_memory_mib=VM_MEMORY_MIB, task_memory_mib=TASK_MEMORY_MIB,
                  submitted=False)
    (args.output_dir / "preparation.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
