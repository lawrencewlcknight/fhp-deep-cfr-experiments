"""Explicit scientific and recording contract for Experiment 10.

This is conventional Deep CFR with the same settings as Leduc Experiment 31.
See README for the FHP adapter and publication details requiring assumptions.
"""

from copy import deepcopy

EXPERIMENT_ID = 10
EXPERIMENT_NAME = "deep_cfr_paper_fhp_72h"
DEFAULT_SEED = 1234
COMPARISON_SEEDS = (1234, 2025, 31415, 27182, 16180)
PAPER_URL = "https://proceedings.mlr.press/v97/brown19b/brown19b.pdf"
SUPPLEMENT_URL = "https://proceedings.mlr.press/v97/brown19b/brown19b-supp.pdf"

TRAINING_CONFIG = {
    "network_width": 256,
    "num_traversals": 10_000,
    "advantage_train_steps": 4_000,
    # The policy-fitting budget is an explicit choice, not a paper specification.
    "strategy_train_steps": 4_000,
    "batch_size": 10_000,
    "memory_capacity": 40_000_000,
    "learning_rate": 0.001,
    "grad_clip_norm": 1.0,
    "normalization_epsilon": 1e-5,
    "betting_slots_per_round": 6,
    "torch_num_threads": 8,
}

RECORDING_CONFIG = {
    "training_hours": 72.0,
    "checkpoint_interval_seconds": 30 * 60,
    "node_checkpoints": [
        100_000, 250_000, 500_000, 1_000_000, 2_000_000,
        5_000_000, 10_000_000, 15_000_000,
    ],
    "evaluation_pairs_per_opponent": 1000,
    "evaluation_seed": 928371,
    "include_published_agents": True,
    "full_checkpoint_interval_seconds": 2 * 60 * 60,
}


def build_config(*, smoke=False, torch_num_threads=None):
    config = deepcopy(TRAINING_CONFIG)
    if smoke:
        config.update(network_width=8, num_traversals=4,
                      advantage_train_steps=2, strategy_train_steps=2,
                      batch_size=8, memory_capacity=64, torch_num_threads=1)
    if torch_num_threads is not None:
        if int(torch_num_threads) < 1:
            raise ValueError("torch_num_threads must be positive")
        config["torch_num_threads"] = int(torch_num_threads)
    return config

LEDUC_REFERENCE_COMMIT = "e14d4e20bade24981d9569a0f685f568b1df878f"
