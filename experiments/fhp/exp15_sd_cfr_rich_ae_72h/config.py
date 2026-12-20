"""Unchanged Experiment 8 recipe, with a mandatory 48-to-72-hour continuation."""
import json
from experiments.fhp.exp8_sd_cfr_rich_ae_48h import config as source
from .source import CONTRACT, SOURCE_COMMIT, SOURCE_URI
from .resources import MACHINE_TYPE, CPU_MILLI, VM_MEMORY_MIB, TASK_MEMORY_MIB

EXPERIMENT_NAME = "exp15_sd_cfr_rich_ae_72h"
ALGORITHM_ID = "rich_ae_uniform_sd_cfr_72h"
REPORT_ID = "sd_cfr_exp15_rich_ae_72h"
SEEDS = source.SEEDS
# The native resume harness checks this *source* prefix before extending it.
HOURS = source.HOURS
ADDITIONAL_HOURS = 24
TARGET_HOURS = tuple(range(6, 73, 6))
SECONDS = tuple(h * 3600 for h in TARGET_HOURS)
REFERENCE_VM = dict(source.REFERENCE_VM, machine_type=MACHINE_TYPE,
                    vcpus=CPU_MILLI // 1000, memory_gib=VM_MEMORY_MIB // 1024)
RETAIN_FINAL_TRAINING_STATE = True
FEATURE_ENCODER_METADATA = source.FEATURE_ENCODER_METADATA
solver_config = source.solver_config
execution_config = source.execution_config
EXPERIMENT_METADATA = dict(
    source_experiment=source.EXPERIMENT_NAME, source_run_id=CONTRACT["source_run_id"],
    source_uri=SOURCE_URI, learner_commit=SOURCE_COMMIT,
    learner_implementation_sha256=CONTRACT["implementation_sha256"],
    source_reference_vm=source.REFERENCE_VM,
    continuation_resources=dict(machine_type=MACHINE_TYPE, cpu_milli=CPU_MILLI,
                                vm_memory_mib=VM_MEMORY_MIB, task_memory_mib=TASK_MEMORY_MIB),
    intended_change="continue_existing_rich_AE_trajectories_from_48_to_72_active_hours_on_lower_memory_N2_VMs",
    initialisation="restore_full_48h_learner_Adam_replay_RNG_and_policy_archive",
    primary_endpoint_hours=72, additional_hours=24,
    evaluation="deferred; training exports do not measure exploitability",
    clock=source.EXPERIMENT_METADATA["clock"],
    inference="three continued original training seeds; paired with their 48h policies",
)


def task_name(seed):
    return f"task_{seed:03d}_{ALGORITHM_ID}_seed_{seed}"


def checkpoint_hours(manifest):
    continuation = manifest.get("continuation", {})
    if (manifest.get("checkpoints_hours") != list(TARGET_HOURS)
            or continuation.get("source_hours") != list(HOURS)
            or continuation.get("additional_hours") != ADDITIONAL_HOURS):
        raise ValueError("Expected the complete 48-to-72-hour continuation")
    if (manifest.get("config") != json.loads(json.dumps(solver_config(manifest.get("smoke", False))))
            or manifest.get("experiment_metadata") != EXPERIMENT_METADATA):
        raise ValueError("Continuation recipe or provenance differs")
    if not manifest.get("smoke", False):
        seed = str(manifest["seed"])
        expected = CONTRACT["workers"][seed]["files"]["training_state/manifest.json"]
        if continuation.get("source_state_sha256") != expected:
            raise ValueError("Continuation did not use the pinned Experiment 8 state")
    return TARGET_HOURS
