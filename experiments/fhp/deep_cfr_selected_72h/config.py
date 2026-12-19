"""Direct transfer of the recorded Leduc Experiment 33 configuration to FHP."""
from copy import deepcopy
import json
from pathlib import Path

EXPERIMENT_ID = 13
EXPERIMENT_NAME = "deep_cfr_selected_fhp_72h"
SEEDS = (1234, 2025, 31415, 27182, 16180)
TRAINING_HOURS = 72.0
REFERENCE = json.loads(Path(__file__).with_name("leduc_exp33_reference.json").read_text())
RECORDING = dict(snapshot_seconds=1800.0, full_checkpoint_seconds=7200.0,
                 evaluation_pairs=1000, evaluation_seed=928371,
                 include_published_agents=True)


def build_config(smoke=False):
    # Keep even the unused selection metadata so every difference is auditable.
    config = deepcopy(REFERENCE["config"])
    config.update(game_name="FHP", experiment_name=EXPERIMENT_NAME,
                  compute_exploitability=False)
    # These two diagnostics refer specifically to Leduc's payoff scale.
    config.pop("average_policy_value_target")
    config.pop("exploitability_threshold")
    if smoke:
        # Retain the real architectures; reduce only work and replay storage.
        config.update(num_iterations=2, num_traversals=2,
                      batch_size_advantage=4, batch_size_strategy=4,
                      memory_capacity=128, advantage_network_train_steps=1,
                      policy_network_train_steps=1, policy_network_train_every=2,
                      evaluation_interval=2)
    return config
