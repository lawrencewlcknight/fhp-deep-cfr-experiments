"""Frozen scientific and recording contract for Experiment 11."""
from copy import deepcopy

EXPERIMENT_ID = 11
EXPERIMENT_NAME = "single_deep_cfr_steinberger_reference_72h"
DEFAULT_SEED = 1234
COMPARISON_SEEDS = (1234, 2025, 31415, 27182, 16180)
DEFAULT_TRAINING_HOURS = 72.0
AUTHOR_DEEP_CFR_COMMIT = "2e664ebbe5bf3c8f8ab56057205cbe4c2c7baeb5"
AUTHOR_POKERRL_COMMIT = "e02ea667061b96912e424231da071b6f20a262f7"
AUTHOR_DEEP_CFR_URL = "https://github.com/EricSteinberger/Deep-CFR"
AUTHOR_POKERRL_URL = "https://github.com/EricSteinberger/PokerRL"

TRAINING_CONFIG = {
    "card_width": 192,
    "network_width": 64,
    "logical_shards": 20,
    # Traversal, minibatch and replay budgets are per logical shard.
    # Replay capacity is additionally per player: 20 x 2m = 40m/player.
    "num_traversals": 15_000,
    "advantage_train_steps": 4_000,
    "batch_size": 512,
    "memory_capacity": 2_000_000,
    "learning_rate": 0.001,
    "grad_clip_norm": 10.0,
    "torch_num_threads": 8,
    "archive_chunk_iterations": 128,
    "inference_cache_size": 20_000,
}

RECORDING_CONFIG = {
    "checkpoint_interval_seconds": 30 * 60,
    "node_checkpoints": [100_000, 250_000, 500_000, 1_000_000, 2_000_000,
                         5_000_000, 10_000_000, 15_000_000],
    "evaluation_pairs_per_opponent": 1_000,
    "endpoint_rule_pairs": 10_000,
    "endpoint_hours": [24, 48, 72],
    "evaluation_seed": 928371,
    "include_published_agents": True,
    "full_checkpoint_interval_seconds": 2 * 60 * 60,
}


def build_config(*, smoke=False, torch_num_threads=None):
    config = deepcopy(TRAINING_CONFIG)
    if smoke:
        # Exercise every logical shard and the production network topology.
        config.update(num_traversals=1, advantage_train_steps=1, batch_size=2,
                      memory_capacity=32, inference_cache_size=128,
                      torch_num_threads=1)
    if torch_num_threads is not None:
        if isinstance(torch_num_threads, bool) or int(torch_num_threads) != torch_num_threads or torch_num_threads < 1:
            raise ValueError("torch_num_threads must be a positive integer")
        config["torch_num_threads"] = int(torch_num_threads)
    return config
