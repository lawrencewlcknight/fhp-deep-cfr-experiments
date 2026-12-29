#!/usr/bin/env python3
"""Generate one five-task Batch job for FHP Experiment 17. Never submit implicitly."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.fhp.exp17_deep_cfr_continuation import config
from gcp import deep_cfr_paper_fhp_72h_batch as original


def script(run_id, seeds, recovery):
    plans = [config.plan(seed, run_id) for seed in seeds]
    def array(key):
        return " ".join(shlex.quote(str(p[key])) for p in plans)

    specs = " ".join(shlex.quote(json.dumps(p, sort_keys=True)) for p in plans)
    source = original._source_script(argparse.Namespace(
        repo_ref=None, source_archive_uri=config.ARCHIVE,
        source_archive_sha256=config.original.SOURCE_ARCHIVE_SHA256))
    worker = Path(config.__file__).with_name("worker.py").read_text()
    return f"""#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export MPLCONFIGDIR=/tmp/exp17-matplotlib
SEEDS=({array('seed')})
PARENTS=({array('parent_uri')})
STATES=({array('checkpoint_uri')})
TARGETS=({array('target_active_hours')})
PLANS=({specs})
TASK="${{BATCH_TASK_INDEX:?missing task index}}"
if [[ ! "$TASK" =~ ^[0-9]+$ ]] || (( TASK >= ${{#SEEDS[@]}} )); then exit 2; fi
SEED="${{SEEDS[$TASK]}}"
PARENT="${{PARENTS[$TASK]}}"
DEST="{config.BUCKET}/{run_id}/seed_$SEED"
ACTION={'recover' if recovery else 'start'}
WORK_ROOT="/workspace/exp17-$SEED"
REPOSITORY="$WORK_ROOT/repository"
OUT="$WORK_ROOT/output"
PLAN="$WORK_ROOT/plan.json"
mkdir -p "$OUT/checkpoints" "$MPLCONFIGDIR"
printf '%s\\n' "${{PLANS[$TASK]}}" > "$PLAN"
cat > "$WORK_ROOT/worker.py" <<'WORKER_PY'
{worker}
WORKER_PY
if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y git ca-certificates python3-pip python3-dev python3-venv
command -v gcloud >/dev/null
{source}
unset PYTHONHOME PYTHONPATH __PYVENV_LAUNCHER__
/usr/bin/python3 -m venv --copies "$WORK_ROOT/venv"
source "$WORK_ROOT/venv/bin/activate"
cd "$REPOSITORY"
gcloud storage cp {shlex.quote(config.ENVIRONMENT)} "$WORK_ROOT/reference.txt"
echo "{config.MANIFEST['environment_sha256']}  $WORK_ROOT/reference.txt" | sha256sum -c -
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-cache-dir --no-build-isolation --extra-index-url https://download.pytorch.org/whl/cpu -r "$WORK_ROOT/reference.txt"
python -m pip install --no-cache-dir --no-build-isolation --no-deps -e "$REPOSITORY"
python -m pip check

if [[ "$ACTION" == start ]]; then
    gcloud storage cp --if-generation-match=0 "$PLAN" "$DEST/cloud_run_claim.json"
    cp "$PLAN" "$OUT/experiment17.json"
    gcloud storage cp "${{STATES[$TASK]}}" "$OUT/checkpoints/latest.pt"
    # Keep the old evidence available at the paths recorded by the trainer.
    for part in snapshots analysis/evaluations; do
        mkdir -p "$OUT/$part"
        gcloud storage rsync --recursive "$PARENT/$part" "$OUT/$part"
    done
else
    gcloud storage rsync --recursive "$DEST" "$OUT"
    cmp "$PLAN" "$OUT/cloud_run_claim.json"
fi
cp "$WORK_ROOT/reference.txt" "$OUT/environment_requirements.txt"
python "$WORK_ROOT/worker.py" "$ACTION" "$OUT" "$PLAN"
python -m {config.original.TRAINING_MODULE} train --resume \\
    --output-dir "$OUT" --seed "$SEED" --training-hours "${{TARGETS[$TASK]}}" \\
    --device cpu --torch-num-threads 8 --sync-uri "$DEST"
python "$WORK_ROOT/worker.py" finish "$OUT" "$PLAN"
gcloud storage cp "$OUT/analysis/continuation_summary.json" "$DEST/analysis/continuation_summary.json"
"""


def build_job(run_id, *, resume=False, seeds=None):
    config.validate_run_id(run_id)
    if seeds is not None and not resume:
        raise ValueError("Only recovery can select a subset of seeds")
    seeds = config.SEEDS if seeds is None else tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(config.SEEDS):
        raise ValueError("Choose distinct seeds from the five original learners")
    count = len(seeds)
    task = dict(runnables=[dict(script=dict(text=script(run_id, seeds, resume)))],
                computeResource=dict(cpuMilli=8000, memoryMib=60000),
                maxRetryCount=0, maxRunDuration="259200s")
    policy = dict(machineType="n2-highmem-8", provisioningModel="STANDARD",
                  bootDisk=dict(sizeGb=200, type="pd-balanced"))
    return dict(taskGroups=[dict(taskCount=count, parallelism=count, taskCountPerNode=1,
                                 taskSpec=task)],
                allocationPolicy=dict(location=dict(allowedLocations=[f"regions/{config.REGION}"]),
                                      serviceAccount=dict(email=config.SERVICE_ACCOUNT),
                                      instances=[dict(policy=policy)]),
                logsPolicy=dict(destination="CLOUD_LOGGING"),
                labels=dict(experiment="fhp-deep-cfr-exp17", stage="recover" if resume else "train"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Recover the same Experiment 17 run")
    parser.add_argument("--seeds", type=original.parse_seeds, help="Interrupted seeds only (with --resume)")
    args = parser.parse_args(argv)
    try:
        job = build_job(args.run_id, resume=args.resume, seeds=args.seeds)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(job, indent=2) + "\n")
    print(f"Wrote {args.output} for {job['taskGroups'][0]['taskCount']} tasks. No job submitted.")


if __name__ == "__main__":
    main()
