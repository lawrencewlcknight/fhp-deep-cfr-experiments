"""Immutable, phase-separated match schedule for Experiment 16."""

from __future__ import annotations

from itertools import product

from experiments.fhp.retrospective_sd_cfr_internal_evaluation.run import digest

from .inputs import CHECKPOINTS, PLAN, PLAN_SHA256, SEEDS

SCOPES = ("primary", "temporal", "full")
PHASES = ("smoke", "pilot", "production")
BOOTSTRAP_SEED = 160072
BOOTSTRAP_DRAWS = 10_000
LABELS = {15: "Rich inputs", 11: "Steinberger-aligned"}


def contrasts(scope):
    if scope not in SCOPES:
        raise ValueError(f"Unknown scope {scope}")
    return [
        c for c in PLAN["contrasts"]
        if scope == "full" or c["primary"] or (scope == "temporal" and c["pairing"] == "same_seed")
    ]


def seed_pairs(c):
    left = SEEDS[c["left_experiment"]]
    if c["pairing"] == "same_seed":
        return [(s, s) for s in left]
    return list(product(left, SEEDS[c["right_experiment"]]))


def schedule(scope):
    index = {(r["experiment"], r["seed"], r["nominal_hours"]): r for r in CHECKPOINTS}
    phases = {phase: [] for phase in PHASES}
    used_seeds = set()
    for c in contrasts(scope):
        for a, b in seed_pairs(c):
            cell = f"{c['id']}_s{a}_s{b}"
            left = index[c["left_experiment"], a, c["left_hours"]]
            right = index[c["right_experiment"], b, c["right_hours"]]
            for phase, pairs in [("smoke", 2), ("pilot", 128), ("production", c["pairs_per_match"])]:
                width = PLAN["duplicate_pairs_per_shard"]
                for shard, start in enumerate(range(0, pairs, width)):
                    seed = int(digest(["fhp-exp16", phase, cell, shard])[:16], 16) % (2**63)
                    if seed in used_seeds:
                        raise ValueError("Repeated evaluation stream")
                    used_seeds.add(seed)
                    phases[phase].append(dict(
                        stage=phase, task_id=f"{cell}_{shard:03d}", cell_id=cell, contrast=c["id"],
                        policy_a=left, policy_b=right, num_deals=min(width, pairs - start),
                        evaluation_seed=seed,
                    ))
    return phases


def specification(scope, phases, implementation):
    return dict(
        experiment=16, plan_sha256=PLAN_SHA256, scope=scope, implementation=implementation,
        seed_layout="split", bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS,
        phases={phase: dict(
            shards=len(tasks), duplicate_pairs=sum(t["num_deals"] for t in tasks),
            hands=2 * sum(t["num_deals"] for t in tasks), schedule_sha256=digest(tasks),
        ) for phase, tasks in phases.items()},
    )
