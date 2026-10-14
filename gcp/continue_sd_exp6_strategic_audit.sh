#!/usr/bin/env bash
set -Eeuo pipefail
SD_AUDIT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SD_AUDIT_EVALUATOR="${FHP_EVALUATION_REPO:-$SD_AUDIT_ROOT/../../fhp-evaluation-suite}"
exec "${FHP_AUDIT_PYTHON:-python3}" "$SD_AUDIT_EVALUATOR/gcp/sd_exp6_continue_batch.py" \
  "$@" --native-repo "$SD_AUDIT_ROOT"
