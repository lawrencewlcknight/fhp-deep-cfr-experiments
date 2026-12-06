"""Duplicate-deal evaluation for the author-configured FHP SD-CFR archive.

The target samples one historical network per player per hand. The shared
evaluator supplies independent mixture RNG streams through ``begin_episode``;
it never averages logits or resamples the historical network at each decision.
Winnings measure opponent-specific strength, not whole-game exploitability.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .game import load_fhp_game, serialisable_game_definition
from .paper_fhp_evaluation import (
    AlwaysCallPolicy, UniformLegalPolicy, _metric_units, _validate_game,
    evaluation_protocol, file_sha256,
)
from fhp_evaluation.duplicate import evaluate_duplicate_match

PROTOCOL = "steinberger_fhp_duplicate_monitor_v1"


def evaluate_checkpoint_policy(game, target_policy, *, num_deals: int, seed: int,
                               include_published_agents: bool = True,
                               include_diagnostic_agents: bool = True):
    """Use the same deals, opponents, units and intervals as the Deep CFR monitor."""
    _validate_game(game)
    protocol = evaluation_protocol(num_deals=num_deals, seed=seed,
                                   include_published_agents=include_published_agents)
    opponents = {"uniform_legal": UniformLegalPolicy(game),
                 "always_call": AlwaysCallPolicy(game)}
    if include_published_agents:
        from fhp_evaluation.rule_agents import published_rule_agents
        opponents.update(published_rule_agents(game))
    results = []
    for index, (name, opponent) in enumerate(opponents.items()):
        if index < 2 and not include_diagnostic_agents:
            continue
        result = evaluate_duplicate_match(
            game, target_policy, opponent, num_deals=int(num_deals),
            seed=int(seed) + 1_000_003 * index,
            policy_a_name="steinberger_sd_cfr", policy_b_name=name,
        )
        results.append(_metric_units(result))
    return {**protocol, "protocol": PROTOCOL,
            "include_diagnostic_agents": include_diagnostic_agents,
            "policy_representation": "linear historical-policy trajectory sampling",
            "game": serialisable_game_definition(), "results": results}


def load_evaluation_policy(path, game=None):
    """Load author SD-CFR, older uniform SD-CFR, or conventional policy artifacts.

    JSON formats are explicitly dispatched. Trusted local PyTorch/pickle artifacts
    use the existing conventional loader. Every loader validates the game.
    """
    game = game or load_fhp_game()
    _validate_game(game)
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        from .sd_cfr_disk import FORMAT, DiskArchiveReader, DiskSampledPolicy
        if data.get("format") == FORMAT:
            return DiskSampledPolicy(DiskArchiveReader(path, game))
        from .steinberger_fhp import load_archive_policy
        return load_archive_policy(path, game=game)
    from .paper_fhp_evaluation import load_evaluation_policy as load_conventional
    return load_conventional(path, game)


def evaluate_snapshot_pair(target_path, opponent_path, *, num_deals=50_000, seed=928_371):
    """Both-seat play between fixed saved policies, including different SD archives."""
    protocol = evaluation_protocol(num_deals=num_deals, seed=seed)
    game = load_fhp_game()
    target = load_evaluation_policy(target_path, game)
    opponent = load_evaluation_policy(opponent_path, game)
    match = evaluate_duplicate_match(
        game, target, opponent, num_deals=num_deals, seed=seed,
        policy_a_name=Path(target_path).name, policy_b_name=Path(opponent_path).name,
    )
    return {**protocol, "protocol": PROTOCOL, "game": serialisable_game_definition(),
            "target": {"path": str(target_path), "sha256": file_sha256(target_path)},
            "opponent": {"path": str(opponent_path), "sha256": file_sha256(opponent_path)},
            "results": [_metric_units(match)]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--opponent", type=Path)
    parser.add_argument("--num-deals", type=int)
    parser.add_argument("--seed", type=int, default=928_371)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Refusing to replace evaluation result: {args.output}")
    if args.opponent:
        result = evaluate_snapshot_pair(args.target, args.opponent,
                                        num_deals=50_000 if args.num_deals is None else args.num_deals,
                                        seed=args.seed)
    else:
        game = load_fhp_game()
        result = evaluate_checkpoint_policy(game, load_evaluation_policy(args.target, game),
                                            num_deals=10_000 if args.num_deals is None else args.num_deals,
                                            seed=args.seed, include_diagnostic_agents=False)
        result["target"] = {"path": str(args.target), "sha256": file_sha256(args.target)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    return result


if __name__ == "__main__":
    main()
