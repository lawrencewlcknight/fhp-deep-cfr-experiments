"""Experiment 10 scientific outputs, deterministic continuation and provenance."""
import copy
import json

import numpy as np
import pytest
import torch

from deep_cfr_poker.game import load_fhp_game
from deep_cfr_poker.paper_fhp_evaluation import load_evaluation_policy
from experiments.fhp.deep_cfr_paper_fhp_72h.config import (
    TRAINING_CONFIG, RECORDING_CONFIG, LEDUC_REFERENCE_COMMIT,
)
from experiments.fhp.deep_cfr_paper_fhp_72h.run import (
    read_json, run_training, software_metadata, validate_resume_environment,
)


def equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    else:
        assert a == b


def pilot(directory, iterations, **kwargs):
    return run_training(output_dir=directory, smoke=True, training_hours=72,
                        max_iterations=iterations, checkpoint_interval_seconds=3600,
                        **kwargs)


def test_configuration_matches_frozen_leduc_experiment31():
    # Entire training contract from e14d4e2, not only headline hyperparameters.
    assert LEDUC_REFERENCE_COMMIT == 'e14d4e20bade24981d9569a0f685f568b1df878f'
    assert TRAINING_CONFIG == {
        'network_width':256, 'num_traversals':10000,
        'advantage_train_steps':4000, 'strategy_train_steps':4000,
        'batch_size':10000, 'memory_capacity':40000000,
        'learning_rate':0.001, 'grad_clip_norm':1.0,
        'normalization_epsilon':1e-5, 'betting_slots_per_round':6,
        'torch_num_threads':8,
    }
    assert RECORDING_CONFIG['training_hours'] == 72


def test_resume_preserves_exact_learner_and_old_endpoint(tmp_path):
    uninterrupted, resumed = tmp_path/'full', tmp_path/'resumed'
    pilot(uninterrupted, 4)
    first = pilot(resumed, 2)
    old_end = resumed/first['end_checkpoint_path']
    old_bytes = old_end.read_bytes()
    result = pilot(resumed, 4, resume=True)
    a = torch.load(uninterrupted/'checkpoints/latest.pt', weights_only=False)
    b = torch.load(resumed/'checkpoints/latest.pt', weights_only=False)
    equal(a['solver'], b['solver'])
    assert old_end.read_bytes() == old_bytes
    assert result['status'] == 'iteration_limit_reached'
    assert result['iteration'] == 4 and result['resume_count'] == 1
    assert not (resumed/'checkpoints/end_72h.pt').exists()
    rows = read_json(resumed/'analysis/checkpoint_metrics.json')
    assert len({r['iteration'] for r in rows}) == len(rows)
    assert rows[-1]['nodes_touched'] == b['solver']['nodes_touched']
    assert rows[-1]['total_training_seconds'] >= rows[-1]['active_training_seconds']
    assert all('exploitability' not in r and 'nash_conv' not in r for r in rows)


def test_snapshot_roundtrip_and_fixed_evaluation_evidence(tmp_path):
    result = pilot(tmp_path, 2)
    game = load_fhp_game()
    loaded = load_evaluation_policy(tmp_path/result['policy_snapshot_path'], game)
    state = game.new_initial_state()
    while state.is_chance_node():
        state.apply_action(state.chance_outcomes()[0][0])
    probabilities = loaded.action_probabilities(state)
    assert sum(probabilities.values()) == pytest.approx(1)
    assert set(probabilities) == set(state.legal_actions())
    rows = read_json(tmp_path/'analysis/checkpoint_metrics.json')
    for row in rows:
        evaluation = read_json(tmp_path/row['evaluation_path'])
        assert evaluation['base_seed'] == RECORDING_CONFIG['evaluation_seed']
        assert evaluation['num_deal_pairs_per_opponent'] == 2
        assert evaluation['coordinates']['iteration'] == row['iteration']
        assert evaluation['policy_snapshot_sha256'] == row['policy_snapshot_sha256']
        assert len(evaluation['results']) == 2
        assert 'not exploitability' in evaluation['metric']
    arrays = np.load(tmp_path/'multiseed_curves.npz', allow_pickle=False)
    assert len(arrays['iteration']) == len(rows)


def test_endpoint_full_state_and_guardrails(tmp_path):
    result = run_training(output_dir=tmp_path, smoke=True, training_hours=1e-12)
    assert result['status'] == 'complete' and result['iteration'] == 1
    assert (tmp_path/'checkpoints/end_1e-12h.pt').exists()
    endpoint = tmp_path/result['end_checkpoint_path']
    assert endpoint.read_bytes() == (tmp_path/'checkpoints/latest.pt').read_bytes()
    payload = torch.load(endpoint, weights_only=False)
    assert payload['run']['end_checkpoint'] == result['end_checkpoint_path']
    assert payload['run']['completed_session_wall_seconds'] > 0
    assert read_json(tmp_path/'experiment_metadata.json')['completed_seeds'] == [1234]
    with pytest.raises(FileExistsError):
        run_training(output_dir=tmp_path, smoke=True)
    with pytest.raises(ValueError, match='seed and learning'):
        run_training(output_dir=tmp_path, smoke=True, seed=2025, resume=True)


def test_resume_validates_game_code_and_runtime():
    saved = software_metadata()
    modified = copy.deepcopy(saved)
    modified['versions']['torch'] = 'other'
    with pytest.raises(ValueError, match='recorded torch'):
        validate_resume_environment(saved, modified)
    modified = copy.deepcopy(saved)
    modified['source_sha256']['deep_cfr_poker/game.py'] = 'other'
    with pytest.raises(ValueError, match='source has changed'):
        validate_resume_environment(saved, modified)
