"""Sharded-source contracts, author targets and uninterrupted/resumed equality."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from deep_cfr_poker.game import load_fhp_game
from deep_cfr_poker.steinberger_fhp import (
    DEFAULT_CONFIG, SteinbergerFHPSolver, mean_shard_gradients,
)
from deep_cfr_poker.steinberger_fhp_core import weighted_regret_loss
from deep_cfr_poker.steinberger_fhp_storage import CompactAdvantageReplay


SMALL = dict(logical_shards=20, num_traversals=1, advantage_train_steps=1,
             batch_size=2, memory_capacity=13, torch_num_threads=1,
             archive_chunk_iterations=2, inference_cache_size=128)


def first_decision():
    state = load_fhp_game().new_initial_state()
    for card in (0, 1, 2, 3): state.apply_action(card)
    return state


def assert_equal(case, left, right):
    if isinstance(left, torch.Tensor):
        case.assertTrue(torch.equal(left, right))
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        case.assertEqual(set(left), set(right))
        for key in left: assert_equal(case, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        case.assertEqual(len(left), len(right))
        for a, b in zip(left, right): assert_equal(case, a, b)
    else:
        case.assertEqual(left, right)


class ShardGradientTests(unittest.TestCase):
    def test_twenty_shard_mean_matches_literal_source_and_omits_underfilled(self):
        class Encoder:
            def encode_batch(self, records, device='cpu'):
                return (torch.tensor(records.astype(np.float32)[:, None], device=device),
                        torch.ones((len(records), 3), device=device))
        class Net(torch.nn.Linear):
            def forward(self, x, masks): return super().forward(x) * masks
        network = Net(1, 3, bias=False)
        with torch.no_grad(): network.weight.copy_(torch.tensor([[.1], [.2], [.3]]))
        buffers, generators = [], []
        for actor in range(20):
            buffer = CompactAdvantageReplay(10, np.random.RandomState(actor))
            for item in range(1 if actor == 19 else 4):
                buffer.add(item + 1, [actor, actor * 2, -actor], item + 1)
            buffers.append(buffer)
            generators.append(torch.Generator().manual_seed(actor + 71))
        states = [g.get_state() for g in generators]
        actual, loss, count = mean_shard_gradients(network, buffers, Encoder(), generators, batch_size=2)
        expected, losses = [], []
        for actor in range(19):
            generator = torch.Generator().set_state(states[actor])
            batch = buffers[actor].sample(2, generator)
            features, masks = Encoder().encode_batch(batch.records)
            network.zero_grad(set_to_none=True)
            local_loss = weighted_regret_loss(network(features, masks), batch.targets, batch.loss_weights)
            local_loss.backward()
            expected.append(network.weight.grad.clone())
            losses.append(local_loss.item())
        self.assertEqual(count, 19)
        self.assertTrue(torch.equal(actual['weight'], torch.stack(expected).mean(0)))
        self.assertEqual(loss, float(np.mean(losses)))
        self.assertTrue(torch.equal(generators[19].get_state(), states[19]))
        self.assertGreater(actual['weight'].norm().item(), 10., 'Averaging function must not clip local gradients')


class SolverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def solver(self, directory='archive', **config):
        return SteinbergerFHPSolver({**SMALL, **config}, seed=1234, archive_dir=self.root / directory)

    def test_default_aggregate_budget_and_actor_stream_identity(self):
        self.assertEqual(DEFAULT_CONFIG['logical_shards'], 20)
        self.assertEqual(DEFAULT_CONFIG['num_traversals'], 15_000)
        self.assertEqual(DEFAULT_CONFIG['batch_size'], 512)
        self.assertEqual(DEFAULT_CONFIG['memory_capacity'], 2_000_000)
        solver = self.solver()
        for actor in range(20):
            self.assertIs(solver.advantage_buffers[0][actor].rng, solver.actor_numpy_rngs[actor])
            self.assertIs(solver.advantage_buffers[1][actor].rng, solver.actor_numpy_rngs[actor])
        self.assertEqual(len({id(rng) for rng in solver.actor_numpy_rngs}), 20)
        self.assertEqual(solver.fidelity_metadata()['network_parameters'], 109188)

    def test_author_reward_scale_and_division_by_sampled_actions(self):
        solver = self.solver()
        record = solver.encoder.encode(first_decision())
        class Terminal:
            def __init__(self, value): self.value = value
            def is_terminal(self): return True
            def returns(self): return [self.value, -self.value]
        class Decision:
            def is_terminal(self): return False
            def is_chance_node(self): return False
            def current_player(self): return 0
            def legal_actions(self): return [1, 2]
            def child(self, action): return Terminal({1: 4000., 2: 12000.}[action])
        with patch.object(solver.encoder, 'encode', return_value=record), \
             patch.object(solver, '_strategy', return_value=np.array([0, .25, .75], np.float32)):
            result = solver._traverse(Decision(), 0, 7, 0)
        self.assertEqual(result, 2.5)
        np.testing.assert_array_equal(solver.advantage_buffers[0][0].targets[0], [0., -.75, .25])
        self.assertEqual(solver.advantage_buffers[0][0].last_accepted_iteration, 7)
        self.assertEqual(solver.nodes_touched, 3)

    def test_alternating_updates_keep_every_postfit_history_and_reset_weights(self):
        solver = self.solver()
        initial = [{key: value.clone() for key, value in net.state_dict().items()} for net in solver.networks]
        visits = []
        original = solver._traverse
        def visit(state, player, iteration, actor):
            if not state.history():
                visits.append((player, solver.archive.count, len(solver.archive.partial), actor))
            return original(state, player, iteration, actor)
        with patch.object(solver, '_traverse', side_effect=visit):
            row = solver.train_iteration()
        self.assertEqual(visits[:20], [(0, 0, 0, actor) for actor in range(20)])
        self.assertEqual(visits[20:], [(1, 0, 1, actor) for actor in range(20)])
        self.assertEqual(row['traversals_completed'], 40)
        self.assertEqual(row['archive_sizes'], [1, 1])
        self.assertTrue(all(fit['reinitialized'] for fit in row['advantage_fits']))
        for player in range(2):
            self.assertTrue(any(not torch.equal(value, solver.networks[player].state_dict()[key])
                                for key, value in initial[player].items()))

    def test_restart_and_global_rng_noise_preserve_exact_trajectory(self):
        solver = self.solver()
        solver.train_iteration()
        path = self.root / 'full.pt'
        solver.save_checkpoint(path)
        solver.train_iteration()
        solver.train_iteration()
        expected = copy.deepcopy(solver.state_dict())
        restored = self.solver()
        restored.load_checkpoint(path)
        # Future immutable archive chunks already exist from the original run.
        self.assertEqual(restored.archive.count, 1)
        np.random.seed(987)
        np.random.random(101)
        torch.manual_seed(456)
        torch.rand(97)
        policy = restored.policy()
        policy.begin_episode(seed=55)
        policy.action_probabilities(first_decision())
        restored.train_iteration()
        restored.train_iteration()
        actual = restored.state_dict()
        assert_equal(self, expected, actual)

    def test_fresh_initialization_occurs_even_when_all_shards_underfilled(self):
        solver = self.solver()
        before = {key: value.clone() for key, value in solver.networks[0].state_dict().items()}
        stats = solver._fit_player(0)
        self.assertEqual(stats['steps'], 0)
        self.assertTrue(any(not torch.equal(value, solver.networks[0].state_dict()[key]) for key, value in before.items()))

    def test_partial_iteration_cannot_be_saved_or_exported(self):
        solver = self.solver()
        original = solver._fit_player
        def fail_second(player):
            if player == 1: raise RuntimeError('injected fitting interruption')
            return original(player)
        with patch.object(solver, '_fit_player', side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                solver.train_iteration()
        with self.assertRaisesRegex(RuntimeError, 'complete two-player'):
            solver.state_dict()
        with self.assertRaisesRegex(RuntimeError, 'complete two-player'):
            solver.policy()
        with self.assertRaisesRegex(RuntimeError, 'incomplete outer'):
            solver.train_iteration()

    def test_policy_is_fixed_for_hand_and_requires_episode_hook(self):
        solver = self.solver()
        solver.train_iteration()
        solver.train_iteration()
        policy = solver.policy()
        state = first_decision()
        with self.assertRaisesRegex(RuntimeError, 'begin_episode'):
            policy.action_probabilities(state)
        before = torch.get_rng_state().clone()
        with patch.object(policy.reader, 'weights', wraps=policy.reader.weights) as loads:
            policy.begin_episode(seed=234)
            selected = dict(policy.selected_iterations)
            self.assertEqual(set(selected), {0, 1})
            self.assertEqual(loads.call_count, 0)
            probabilities = policy.action_probabilities(state)
            self.assertEqual(probabilities, policy.action_probabilities(state))
            loads.assert_called_once_with(state.current_player(), selected[state.current_player()])
        self.assertEqual(selected, policy.selected_iterations)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertAlmostEqual(sum(probabilities.values()), 1., places=6)
        self.assertEqual(set(probabilities), set(state.legal_actions()))

    def test_checkpoint_rejects_future_iteration_and_wrong_game(self):
        solver = self.solver()
        solver.train_iteration()
        saved = copy.deepcopy(solver.state_dict())
        saved['game']['parameters']['numBoardCards'] = '0 5'
        with self.assertRaisesRegex(ValueError, 'configuration, game'):
            self.solver().load_state_dict(saved)
        saved = copy.deepcopy(solver.state_dict())
        saved['buffers'][0][0]['last_accepted_iteration'] = 3
        with self.assertRaisesRegex(ValueError, 'future iteration'):
            self.solver().load_state_dict(saved)

    def test_checkpoint_counters_match_complete_training_boundaries(self):
        solver = self.solver()
        solver.train_iteration()
        saved = copy.deepcopy(solver.state_dict())
        saved['traversals_completed'] += 1
        with self.assertRaisesRegex(ValueError, 'traversal count'):
            self.solver().load_state_dict(saved)
        saved = copy.deepcopy(solver.state_dict())
        saved['advantage_gradient_steps'] = 2 * solver.config['advantage_train_steps'] + 1
        with self.assertRaisesRegex(ValueError, 'gradient count'):
            self.solver().load_state_dict(saved)


if __name__ == '__main__':
    unittest.main()
