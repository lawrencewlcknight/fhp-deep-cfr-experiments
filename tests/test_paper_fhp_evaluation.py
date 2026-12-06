"""The FHP monitor preserves the existing paired-deal evaluation contract."""
import json
import random
import sys

import numpy as np
import pytest
import torch

from deep_cfr_poker.game import load_fhp_game
from deep_cfr_poker import paper_fhp_evaluation as evaluation
from fhp_evaluation.duplicate import evaluate_duplicate_match


class RaisePolicy:
    def action_probabilities(self, state, player_id=None):
        legal = state.legal_actions(state.current_player() if player_id is None else player_id)
        return {2 if 2 in legal else 1: 1.0}


class FoldPolicy:
    def action_probabilities(self, state, player_id=None):
        legal = state.legal_actions(state.current_player() if player_id is None else player_id)
        return {0 if 0 in legal else 1: 1.0}


def test_pairing_and_big_blind_conversion_have_known_payoff():
    game = load_fhp_game()
    result = evaluation._metric_units(evaluate_duplicate_match(
        game, RaisePolicy(), FoldPolicy(), num_deals=8, seed=71))
    assert result["mean_chips_per_hand"] == 75.0
    assert result["mean_bb_per_hand"] == .75
    assert result["mean_mbb_per_hand"] == 750.0
    assert result["num_games"] == 16
    assert result["num_deal_pairs"] == 8
    assert result["se_mbb_per_hand"] == 0.0
    assert result["ci95_low_mbb_per_hand"] == result["ci95_high_mbb_per_hand"] == 750.0


def test_monitor_is_deterministic_and_does_not_consume_training_rng():
    game = load_fhp_game()
    target = evaluation.UniformLegalPolicy(game)
    random.seed(17)
    np.random.seed(18)
    torch.manual_seed(19)
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
    first = evaluation.evaluate_checkpoint_policy(game, target, num_deals=20, seed=22)
    second = evaluation.evaluate_checkpoint_policy(game, target, num_deals=20, seed=22)
    assert first == second
    assert random.getstate() == before[0]
    assert np.random.get_state()[0] == before[1][0]
    np.testing.assert_array_equal(np.random.get_state()[1], before[1][1])
    assert np.random.get_state()[2:] == before[1][2:]
    assert torch.equal(torch.get_rng_state(), before[2])
    assert first["results"][0]["mean_chips_per_hand"] == 0.0
    assert first["results"][0]["policy_b"] == "uniform_legal"
    assert first["results"][1]["policy_b"] == "always_call"
    assert first["num_hands_per_opponent"] == 40
    assert "not exploitability" in first["metric"]
    json.dumps(first, allow_nan=False)


def test_monitor_uses_existing_match_evaluator_without_changing_protocol():
    game = load_fhp_game()
    policy = evaluation.UniformLegalPolicy(game)
    actual = evaluation.evaluate_checkpoint_policy(game, policy, num_deals=30, seed=45)
    expected = evaluate_duplicate_match(
        game, policy, evaluation.AlwaysCallPolicy(game), num_deals=30,
        seed=45 + 1_000_003, policy_a_name="paper_deep_cfr", policy_b_name="always_call")
    assert actual["results"][1] == evaluation._metric_units(expected)


def test_optional_published_opponents_reuse_five_existing_agents(monkeypatch):
    from fhp_evaluation import rule_agents
    game = load_fhp_game()
    called = []
    names = rule_agents.PUBLISHED_AGENT_NAMES

    def agents(actual_game):
        assert actual_game is game
        called.append(True)
        return {name: evaluation.AlwaysCallPolicy(game) for name in names}

    monkeypatch.setattr(rule_agents, "published_rule_agents", agents)
    result = evaluation.evaluate_checkpoint_policy(
        game, evaluation.AlwaysCallPolicy(game), num_deals=2, seed=67,
        include_published_agents=True)
    assert called == [True]
    assert [row["policy_b"] for row in result["results"]] == [
        "uniform_legal", "always_call", *names]
    assert all(row["mean_chips_per_hand"] == 0.0 for row in result["results"][1:])


@pytest.mark.parametrize("num_deals", [0, 1, -1, 2.5, True])
def test_invalid_pair_count_rejected_before_training_monitor(num_deals):
    with pytest.raises(ValueError, match="two integer"):
        evaluation.evaluation_protocol(num_deals=num_deals, seed=1)


def test_noncanonical_game_and_sd_trajectory_rejected(tmp_path):
    import pyspiel
    with pytest.raises(ValueError, match="canonical"):
        evaluation.evaluate_checkpoint_policy(pyspiel.load_game("leduc_poker"), None,
                                              num_deals=2, seed=1)
    archive = tmp_path / "checkpoint.json"
    archive.write_text('{"format":"sd_cfr_chunked_uniform_v1"}')
    with pytest.raises(ValueError, match="trajectory"):
        evaluation.load_evaluation_policy(archive)


def _legacy_snapshot(path):
    from deep_cfr_poker.networks import MLP
    network = MLP(190, [8], 3)
    torch.save({"type": "deep_cfr_policy_snapshot", "game": "FHP",
                "policy_state_dict": network.state_dict()}, path)
    return path


def test_legacy_snapshot_pair_and_cli_preserve_artifact_hashes(tmp_path):
    target = _legacy_snapshot(tmp_path / "policy.pt")
    result = evaluation.evaluate_snapshot_pair(target, target, num_deals=2, seed=1)
    assert result["target"]["sha256"] == evaluation.file_sha256(target)
    assert result["opponent"] == result["target"]
    assert result["results"][0]["mean_chips_per_hand"] == 0.0
    output = tmp_path / "analysis" / "result.json"
    args = ["--target", str(target), "--opponent", str(target), "--num-deals", "2",
            "--seed", "1", "--output", str(output)]
    evaluation.main(args)
    assert json.loads(output.read_text()) == result
    with pytest.raises(FileExistsError):
        evaluation.main(args)


def test_paper_snapshot_loader_uses_matching_config_and_preserves_rng(tmp_path):
    # A stand-in isolates the loader contract from the expensive training module;
    # the core's own tests verify its network and observable FHP input encoding.
    class Network(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.weights = torch.nn.Linear(2, 3)

    class Policy:
        def __init__(self, network, game=None):
            self.network, self.game = network, game

    import types
    fake_core = types.ModuleType("deep_cfr_poker.paper_fhp")
    fake_core.PaperFHPNetwork, fake_core.PaperFHPPolicy = Network, Policy
    old_module = sys.modules.get("deep_cfr_poker.paper_fhp")
    sys.modules["deep_cfr_poker.paper_fhp"] = fake_core
    try:
        network = Network({"network_width": 8})
        path = tmp_path / "paper.pt"
        torch.save({"type": evaluation.PAPER_POLICY_TYPE, "game": "FHP",
                    "solver_config": {"network_width": 8},
                    "policy_state_dict": network.state_dict()}, path)
        before = torch.get_rng_state().clone()
        loaded = evaluation.load_evaluation_policy(path)
        assert torch.equal(before, torch.get_rng_state())
        assert loaded.network.config == {"network_width": 8}
        for name, value in network.state_dict().items():
            assert torch.equal(value, loaded.network.state_dict()[name])
        payload = torch.load(path, weights_only=False)
        payload["game"] = "leduc_poker"
        torch.save(payload, path)
        with pytest.raises(ValueError, match="incompatible game"):
            evaluation.load_evaluation_policy(path)
    finally:
        if old_module is None:
            sys.modules.pop("deep_cfr_poker.paper_fhp", None)
        else:
            sys.modules["deep_cfr_poker.paper_fhp"] = old_module
