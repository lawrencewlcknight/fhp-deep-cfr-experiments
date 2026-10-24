"""Experiment 6 learning recipe, with UCV Experiment 38 rich AE inputs only."""
import json
from experiments.fhp.exp6_sd_cfr_parallel_48h import config as baseline
from deep_cfr_poker.rich_ae import ENCODER_ID, make_encoder, provenance

EXPERIMENT_NAME = "exp8_sd_cfr_rich_ae_48h"
ALGORITHM_ID = "rich_ae_uniform_sd_cfr_48h"
REPORT_ID = "sd_cfr_exp8_rich_ae_48h"
SEEDS = baseline.SEEDS
HOURS, SECONDS = baseline.HOURS, baseline.SECONDS
ITERATION_CAP = baseline.ITERATION_CAP
REFERENCE_VM = baseline.REFERENCE_VM
TRAVERSAL_WORKERS = baseline.TRAVERSAL_WORKERS
RETAIN_FINAL_TRAINING_STATE = True
FEATURE_ENCODER_METADATA = make_encoder().metadata()
EXPERIMENT_METADATA = dict(
    baseline_experiment=baseline.EXPERIMENT_NAME,
    baseline_commit="bb689252d6b322adb3de6102d095a49c3ed87250",
    intended_change="rich_AE_inputs_and_necessary_lossless_replay_layout",
    encoder_source=provenance(), ucv_reference_run_id="exp38-rich48-20261019-230016",
    initialisation="fresh_from_scratch_no_warm_start",
    primary_endpoint_hours=48, evaluation="deferred_threeway_all_cross_seed_pairings",
    inference="three training seeds; historical selected UCV reference, not fresh UCV replication",
    clock="native Exp6 active time, checkpoint output excluded; includes lazy Ray startup and archive capture; not equal total cost")

def solver_config(smoke=False):
    return dict(baseline.solver_config(smoke), feature_encoder_id=ENCODER_ID)

execution_config = baseline.execution_config

def task_name(seed):
    if seed not in SEEDS:
        raise ValueError("Unexpected seed")
    return f"task_{seed:03d}_{ALGORITHM_ID}_seed_{seed}"

def checkpoint_hours(manifest):
    if manifest.get("continuation") or manifest["checkpoints_hours"] != list(HOURS):
        raise ValueError("Experiment 8 requires fresh 48-hour training")
    expected = json.loads(json.dumps(solver_config(bool(manifest.get("smoke")))))
    if manifest.get("config") != expected:
        raise ValueError("Experiment 8 training configuration mismatch")
    if manifest.get("experiment_metadata") != EXPERIMENT_METADATA:
        raise ValueError("Experiment 8 provenance mismatch")
    return HOURS
