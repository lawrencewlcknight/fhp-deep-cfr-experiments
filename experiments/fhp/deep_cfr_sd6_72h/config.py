"""SD-CFR Experiment 6 shared components plus a conventional policy learner."""
from copy import deepcopy
import json
from pathlib import Path

EXPERIMENT_ID = 14
EXPERIMENT_NAME = "deep_cfr_sd6_fhp_72h"
SEEDS = (1234, 2025, 31415, 27182, 16180)
TRAINING_HOURS = 72.0
REFERENCE = json.loads(Path(__file__).with_name("sd6_reference.json").read_text())
RECORDING = dict(snapshot_seconds=1800.0, full_checkpoint_seconds=7200.0,
                 evaluation_pairs=1000, evaluation_seed=928371,
                 include_published_agents=True)


def build_config(smoke=False):
    config = deepcopy(REFERENCE["solver_config"])
    config.update(num_iterations=50, policy_training_mode="intermittent",
                  collect_strategy_replay=True)
    # These policy settings already existed as unused compatibility fields in
    # SD-CFR. Here they become active, matching selected Leduc Deep CFR Exp. 33.
    if smoke:
        config.update(num_iterations=2, num_traversals=8, memory_capacity=128,
                      batch_size_advantage=4, batch_size_strategy=4,
                      advantage_network_train_steps=1, policy_network_train_steps=1,
                      policy_network_train_every=2, evaluation_interval=2)
    return config


def execution_config(seed, backend="ray"):
    if seed not in SEEDS or backend not in {"ray", "serial"}:
        raise ValueError("Invalid seed or execution backend")
    return {**REFERENCE["execution_config"], "parallel_run_seed": seed,
            "parallel_backend": backend}


def make_solver(game, config, *, seed=1234, backend="ray"):
    from deep_cfr_poker.structured_deep_cfr import ParallelStructuredDeepCFRSolver
    return ParallelStructuredDeepCFRSolver(game, **config, **execution_config(seed, backend))
