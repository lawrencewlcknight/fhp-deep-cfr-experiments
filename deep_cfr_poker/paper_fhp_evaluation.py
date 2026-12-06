"""Comparable, bounded-cost evaluation of paper-configured FHP checkpoints.

The checkpoint monitor uses the repository's established duplicate-deal protocol:
A plays the same card deal in both seats, and the mean of that pair is the unit
of statistical inference. Its confidence interval measures Monte Carlo error
conditional on the saved policies, not uncertainty across training seeds.

Head-to-head winnings against these opponents are not exploitability, a best
response bound, or a reproduction of the Deep CFR paper's exploitability curve.
Lightweight average-policy snapshots also support subsequent, separately
budgeted comparisons against the existing FHP checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from open_spiel.python import policy as osp_policy

from .game import FHP_GAME_PARAMETERS, load_fhp_game, serialisable_game_definition
from fhp_evaluation.duplicate import evaluate_duplicate_match
from fhp_evaluation.game import BIG_BLIND_CHIPS, MILLI_BIG_BLINDS_PER_CHIP

PAPER_POLICY_TYPE = "deep_cfr_paper_fhp_policy_snapshot"
PROTOCOL = "paper_fhp_duplicate_monitor_v1"


class UniformLegalPolicy(osp_policy.Policy):
    """A fixed, explicitly weak diagnostic opponent; not a learned baseline."""

    def __init__(self, game):
        super().__init__(game, list(range(game.num_players())))

    def action_probabilities(self, state, player_id=None):
        player = state.current_player() if player_id is None else int(player_id)
        legal = state.legal_actions(player)
        return {int(action): 1.0 / len(legal) for action in legal} if legal else {}


class AlwaysCallPolicy(osp_policy.Policy):
    """Check or call every decision; all legal FHP decisions allow action 1."""

    def __init__(self, game):
        super().__init__(game, list(range(game.num_players())))

    def action_probabilities(self, state, player_id=None):
        player = state.current_player() if player_id is None else int(player_id)
        legal = state.legal_actions(player)
        if not legal:
            return {}
        if 1 not in legal:
            raise ValueError("FHP check/call action is not legal")
        return {1: 1.0}


def _validate_game(game):
    actual = game.get_parameters()
    if any(str(actual.get(key)) != str(value) for key, value in FHP_GAME_PARAMETERS.items()):
        raise ValueError("Evaluation requires the canonical paper FHP game")


def evaluation_protocol(*, num_deals: int, seed: int, include_published_agents=False):
    if isinstance(num_deals, bool) or int(num_deals) != num_deals or num_deals < 2:
        raise ValueError("At least two integer duplicate-deal pairs are required")
    return {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "num_deal_pairs_per_opponent": int(num_deals),
        "num_hands_per_opponent": 2 * int(num_deals),
        "base_seed": int(seed),
        "opponent_seed_stride": 1_000_003,
        "include_published_agents": bool(include_published_agents),
        "big_blind_chips": BIG_BLIND_CHIPS,
        "uncertainty_unit": "independent duplicate-deal pair",
        "confidence_interval": "two-sided Student-t 95%; Monte Carlo uncertainty only",
        "metric": "opponent-specific seat-averaged winnings; not exploitability",
        "checkpoint_comparison": "same fixed seeds at every checkpoint; correlated estimates",
    }


def _metric_units(result):
    row = result.to_dict()
    row.update(
        mean_bb_per_hand=row["mean_chips_per_hand"] / BIG_BLIND_CHIPS,
        ci95_low_mbb_per_hand=row["ci95_low_chips_per_hand"] * MILLI_BIG_BLINDS_PER_CHIP,
        ci95_high_mbb_per_hand=row["ci95_high_chips_per_hand"] * MILLI_BIG_BLINDS_PER_CHIP,
    )
    return row


def evaluate_checkpoint_policy(
    game,
    target_policy,
    *,
    num_deals: int,
    seed: int,
    include_published_agents: bool = False,
):
    """Monitor one policy without enumeration or training-RNG consumption.

    ``num_deals`` is the number of independent duplicate pairs per opponent.
    Simple opponents keep frequent training checkpoints cheap. The optional
    five published rule agents use exactly the existing thesis evaluation
    implementation, including its documented loose-aggressive correction.
    """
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
        result = evaluate_duplicate_match(
            game, target_policy, opponent,
            num_deals=int(num_deals), seed=int(seed) + 1_000_003 * index,
            policy_a_name="paper_deep_cfr", policy_b_name=name,
        )
        results.append(_metric_units(result))
    return {**protocol, "game": serialisable_game_definition(), "results": results}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_evaluation_policy(snapshot_path, game=None):
    """Load paper-network or existing MLP snapshots with their original inputs.

    This accepts trusted local torch/pickle artefacts, not untrusted downloads.
    SD-CFR historical trajectory mixtures use a separate trajectory sampler;
    they must not be silently replaced by an average of action probabilities.
    """
    game = game or load_fhp_game()
    _validate_game(game)
    path = Path(snapshot_path)
    if path.suffix.lower() == ".json":
        raise ValueError("SD-CFR trajectory archives require their trajectory evaluator")
    if path.suffix.lower() in {".pkl", ".pickle"}:
        from fhp_evaluation.loaders import load_checkpoint_policy
        return load_checkpoint_policy(game, path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Policy snapshot must contain a dictionary")
    if payload.get("type") != PAPER_POLICY_TYPE:
        from fhp_evaluation.loaders import load_checkpoint_policy
        return load_checkpoint_policy(game, path)
    stored_game = payload.get("game")
    if isinstance(stored_game, dict):
        if stored_game.get("parameters") != dict(FHP_GAME_PARAMETERS):
            raise ValueError("Paper snapshot does not use the canonical FHP game")
    elif stored_game not in {"FHP", "universal_poker"}:
        raise ValueError("Paper snapshot has an absent or incompatible game contract")
    from .paper_fhp import PaperFHPNetwork, PaperFHPPolicy
    # Constructing a network initialises random weights before loading them;
    # preserve the caller's training RNG if this loader is used during a run.
    with torch.random.fork_rng(devices=[]):
        network = PaperFHPNetwork(dict(payload["solver_config"]))
        network.load_state_dict(payload["policy_state_dict"], strict=True)
    network.eval()
    return PaperFHPPolicy(network, game=game)


def evaluate_snapshot_pair(target_path, opponent_path, *, num_deals: int, seed: int):
    """Compare two saved average policies using the established match protocol."""
    protocol = evaluation_protocol(num_deals=num_deals, seed=seed)
    game = load_fhp_game()
    result = evaluate_duplicate_match(
        game, load_evaluation_policy(target_path, game),
        load_evaluation_policy(opponent_path, game), num_deals=num_deals, seed=seed,
        policy_a_name=str(Path(target_path).name), policy_b_name=str(Path(opponent_path).name),
    )
    return {
        **protocol,
        "game": serialisable_game_definition(),
        "target": {"path": str(target_path), "sha256": file_sha256(target_path)},
        "opponent": {"path": str(opponent_path), "sha256": file_sha256(opponent_path)},
        "results": [_metric_units(result)],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--opponent", type=Path)
    parser.add_argument("--num-deals", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=928_371)
    parser.add_argument("--published-agents", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.opponent is not None and args.published_agents:
        parser.error("Select a saved opponent or the published agent benchmark")
    if args.output.exists():
        raise FileExistsError(f"Refusing to replace evaluation result: {args.output}")
    if args.opponent is not None:
        result = evaluate_snapshot_pair(args.target, args.opponent,
                                        num_deals=args.num_deals, seed=args.seed)
    else:
        game = load_fhp_game()
        result = evaluate_checkpoint_policy(game, load_evaluation_policy(args.target, game),
                                             num_deals=args.num_deals, seed=args.seed,
                                             include_published_agents=args.published_agents)
        result["target"] = {"path": str(args.target), "sha256": file_sha256(args.target)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    return result


if __name__ == "__main__":
    main()
