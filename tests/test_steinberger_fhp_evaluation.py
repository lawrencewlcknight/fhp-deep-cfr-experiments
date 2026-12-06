"""Compatibility and independent policy-mixture randomness in FHP evaluation."""
import json
import random

import numpy as np
import pytest
import torch

from deep_cfr_poker import steinberger_fhp_evaluation as evaluation
from deep_cfr_poker.game import load_fhp_game


class EpisodePolicy:
    """Choose one deterministic legal strategy for each complete hand."""
    def __init__(self):
        self.beginnings = 0

    def begin_episode(self, *, seed):
        self.beginnings += 1
        self.action = int(np.random.default_rng(seed).choice([0, 1, 2]))

    def action_probabilities(self, state, player_id=None):
        legal = state.legal_actions(state.current_player() if player_id is None else player_id)
        return {self.action if self.action in legal else 1: 1.0}


def test_monitor_starts_one_trajectory_per_hand_and_preserves_training_rng():
    game, target = load_fhp_game(), EpisodePolicy()
    random.seed(31)
    np.random.seed(32)
    torch.manual_seed(33)
    before = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
    first = evaluation.evaluate_checkpoint_policy(game, target, num_deals=6, seed=45,
                                                  include_published_agents=False)
    assert target.beginnings == 6 * 2 * 2  # pairs, seats, opponents
    second = evaluation.evaluate_checkpoint_policy(game, target, num_deals=6, seed=45,
                                                   include_published_agents=False)
    assert first == second
    assert random.getstate() == before[0]
    np.testing.assert_equal(np.random.get_state(), before[1])
    assert torch.equal(torch.get_rng_state(), before[2])
    assert all(row['policy_a'] == 'steinberger_sd_cfr' for row in first['results'])
    assert 'not exploitability' in first['metric']
    assert 'Monte Carlo' in first['confidence_interval']


def test_endpoint_rules_keep_monitor_deal_streams(monkeypatch):
    from fhp_evaluation import rule_agents
    game = load_fhp_game()
    monkeypatch.setattr(rule_agents, 'published_rule_agents', lambda g: {
        'rule_a': evaluation.AlwaysCallPolicy(g),
        'rule_b': evaluation.UniformLegalPolicy(g),
    })
    full = evaluation.evaluate_checkpoint_policy(game, EpisodePolicy(), num_deals=5, seed=17)
    rules = evaluation.evaluate_checkpoint_policy(game, EpisodePolicy(), num_deals=5, seed=17,
                                                  include_diagnostic_agents=False)
    assert rules['results'] == full['results'][2:]
    assert [row['seed'] for row in rules['results']] == [17 + 2 * 1_000_003, 17 + 3 * 1_000_003]
    json.dumps(rules, allow_nan=False)


@pytest.mark.parametrize('count', [0, 1, -2, True, 2.5])
def test_invalid_evaluation_budget_rejected(count):
    with pytest.raises(ValueError):
        evaluation.evaluate_checkpoint_policy(load_fhp_game(), EpisodePolicy(),
                                               num_deals=count, seed=1)


def test_conventional_opponent_adapter_and_cli(tmp_path):
    from deep_cfr_poker.networks import MLP
    path = tmp_path / 'conventional.pt'
    network = MLP(190, [8], 3)
    torch.save({'type': 'deep_cfr_policy_snapshot', 'game': 'FHP',
                'policy_state_dict': network.state_dict()}, path)
    result = evaluation.evaluate_snapshot_pair(path, path, num_deals=3, seed=71)
    assert result['results'][0]['mean_chips_per_hand'] == 0
    assert result['target']['sha256'] == evaluation.file_sha256(path)
    output = tmp_path / 'match.json'
    args = ['--target', str(path), '--opponent', str(path), '--num-deals', '3',
            '--seed', '71', '--output', str(output)]
    evaluation.main(args)
    assert json.loads(output.read_text()) == result
    with pytest.raises(FileExistsError):
        evaluation.main(args)
    with pytest.raises(ValueError):
        evaluation.main([*args[:-1], str(tmp_path / 'bad.json'), '--num-deals', '0'])
