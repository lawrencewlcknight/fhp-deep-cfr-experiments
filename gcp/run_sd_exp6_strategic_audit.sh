#!/usr/bin/env bash
# User-facing launcher. All audit logic lives in the shared evaluation suite.
set -Eeuo pipefail
SD_AUDIT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SD_AUDIT_EVALUATOR="${FHP_EVALUATION_REPO:-$SD_AUDIT_ROOT/../../fhp-evaluation-suite}"
SD_AUDIT_LAUNCHER="$SD_AUDIT_EVALUATOR/gcp/sd_exp6_strategic_audit_batch.py"
if [[ ! -f "$SD_AUDIT_LAUNCHER" ]]; then
  echo "Missing evaluation-suite launcher: $SD_AUDIT_LAUNCHER" >&2
  echo "Update the sibling evaluation suite or set FHP_EVALUATION_REPO to its absolute path." >&2
  exit 1
fi
exec "${FHP_AUDIT_PYTHON:-python3}" "$SD_AUDIT_LAUNCHER" "$@" --native-repo "$SD_AUDIT_ROOT"
