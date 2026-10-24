#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
ACTION="${1:-dry-run}"
if [[ "$ACTION" == smoke-local ]]; then
  OUT="$(mktemp -d "${TMPDIR:-/tmp}/sd8-ae-smoke.XXXXXX")"
  "${PYTHON:-python3}" -m pytest -q tests/test_exp8_rich_ae.py
  "${PYTHON:-python3}" -m experiments.fhp.exp8_sd_cfr_rich_ae_48h.train --seed 0 --smoke --output-root "$OUT"
  "${PYTHON:-python3}" -m experiments.fhp.exp8_sd_cfr_rich_ae_48h.evaluate smoke --source "$OUT" --output "$OUT/evaluation" --workers 2 --skip-lbr
  echo "Smoke output: $OUT"
  exit 0
fi
if [[ -n "${RESUME_RUN_ID:-}" ]]; then echo "Experiment 8 requires fresh training" >&2; exit 2; fi
export EVAL_LBR=0
export RUN_ID="${RUN_ID:-sd8-rich48-$(date -u '+%Y%m%d-%H%M%S')}"
export REPO_REF="${REPO_REF:-$(git rev-parse HEAD)}"
if [[ "$ACTION" == run ]]; then
  for file in experiments/fhp/exp8_sd_cfr_rich_ae_48h/{config,train}.py deep_cfr_poker/rich_ae/provenance.json deep_cfr_poker/sd_cfr_rich_ae.py gcp/exp8_sd_cfr_rich_ae_48h_batch.py tests/test_exp8_rich_ae.py; do
    git cat-file -e "$REPO_REF:$file" || { echo "Commit and push Experiment 8 before submission" >&2; exit 2; }
  done
fi
exec "${PYTHON:-python3}" gcp/exp8_sd_cfr_rich_ae_48h_batch.py "$ACTION"
