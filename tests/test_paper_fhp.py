"""Paper-configured FHP numerical, observability and exact-resume contracts."""
import copy
import io

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from deep_cfr_poker.game import load_fhp_game
from deep_cfr_poker.paper_fhp import (
    CardEmbedding, CompactReservoir, DEFAULT_CONFIG, PaperFHPNetwork,
    PaperFHPPolicy, PaperFHPSolver, encode_state, regret_matching,
)


def tiny_config(**updates):
    return dict(network_width=8, num_traversals=6, advantage_train_steps=2,
                strategy_train_steps=3, batch_size=8, memory_capacity=11,
                torch_num_threads=1, **updates)


def assert_identical(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_identical(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_identical(a, b)
    else:
        assert left == right


def first_decision(opponent=(2, 3)):
    state = load_fhp_game().new_initial_state()
    for card in (0, 1, *opponent):
        state.apply_action(card)
    return state


def test_defaults_match_leduc_experiment31_scientific_configuration():
    assert DEFAULT_CONFIG == dict(network_width=256, num_traversals=10000,
        advantage_train_steps=4000, strategy_train_steps=4000, batch_size=10000,
        memory_capacity=40000000, learning_rate=.001, grad_clip_norm=1.,
        normalization_epsilon=1e-5, betting_slots_per_round=6, torch_num_threads=8)


def test_checkpoint_roundtrip_matches_uninterrupted_training_with_replacement():
    solver = PaperFHPSolver(tiny_config(), 1234)
    solver.train_iteration()
    solver.train_iteration()
    assert all(buffer.add_count > buffer.capacity for buffer in solver.advantage_buffers)
    assert solver.strategy_buffer.add_count > solver.strategy_buffer.capacity
    stream = io.BytesIO()
    torch.save(solver.state_dict(), stream)
    solver.train_iteration()
    expected = copy.deepcopy(solver.state_dict())
    restored = PaperFHPSolver(tiny_config(), 999)
    stream.seek(0)
    restored.load_state_dict(torch.load(stream, weights_only=False))
    restored.train_iteration()
    assert_identical(expected, restored.state_dict())


def test_policy_extraction_is_rng_isolated_and_repeatable():
    solver = PaperFHPSolver(tiny_config(), 23)
    solver.train_iteration()
    before = copy.deepcopy(solver.state_dict())
    first, _ = solver.fit_average_policy(31415)
    assert_identical(before, solver.state_dict())
    second, _ = solver.fit_average_policy(31415)
    assert_identical(first.state_dict(), second.state_dict())
    solver.train_iteration()
    after_extraction = copy.deepcopy(solver.state_dict())
    control = PaperFHPSolver(tiny_config(), 987)
    control.load_state_dict(before)
    control.train_iteration()
    assert_identical(after_extraction, control.state_dict())


def test_reservoir_matches_literal_algorithm_r_is_lazy_and_lossless():
    reservoir = CompactReservoir(7)
    assert reservoir.cards.size == 0
    reference = []
    actual_rng, reference_rng = np.random.default_rng(55), np.random.default_rng(55)
    for item in range(200):
        cards = np.array([item % 52, 51, -1, -1, -1], dtype=np.int8)
        bets = np.array([50, 100, 200, 0] + [-1] * 8, dtype=np.int16)
        reservoir.add(cards, bets, [0, 1, 1], 2, [item, 0, 0], actual_rng)
        if item < 7:
            reference.append(item)
        else:
            index = reference_rng.integers(item + 1)
            if index < 7:
                reference[index] = item
    assert reservoir.add_count == 200
    assert list(reservoir.targets[:, 0]) == reference
    assert sum(getattr(reservoir, name).nbytes for name in
               ('cards', 'bets', 'legal_bits', 'iterations', 'targets')) == 46 * 7
    cards, bets, legal, iterations, targets = reservoir.sample(50, actual_rng)
    np.testing.assert_array_equal(cards[:, 0], targets[:, 0] % 52)
    np.testing.assert_array_equal(bets, np.tile([50, 100, 200, 0] + [-1] * 8, (50, 1)))
    np.testing.assert_array_equal(legal, np.tile([False, True, True], (50, 1)))
    with pytest.raises(ValueError, match='exact FHP'):
        reservoir.add([256, 1, -1, -1, -1], bets[0], legal[0], 1, [0, 0, 0], actual_rng)


def test_zero_initialization_legal_highest_regret_and_clipped_positives():
    legal = np.asarray([False, True, True])
    np.testing.assert_allclose(regret_matching(np.array([100., -3., -1.]), legal), [0, 0, 1])
    np.testing.assert_allclose(regret_matching(np.array([100., 2., 6.]), legal), [0, .25, .75])
    np.testing.assert_allclose(regret_matching(np.zeros(3), legal), [0, 1, 0])
    solver = PaperFHPSolver(tiny_config(), 7)
    cards, bets = encode_state(first_decision())
    for network in solver.advantage_networks:
        assert torch.count_nonzero(network(torch.tensor(cards[None], dtype=torch.long),
                                          torch.tensor(bets[None], dtype=torch.float32))) == 0


def test_game_adapter_observability_and_native_chip_contributions():
    left, right = first_decision(), first_decision((12, 13))
    assert left.information_state_string() == right.information_state_string()
    for a, b in zip(encode_state(left), encode_state(right)):
        np.testing.assert_array_equal(a, b)
    left.apply_action(1)  # Small blind completes 50 chips.
    cards, bets = encode_state(left)
    np.testing.assert_array_equal(cards, [2, 3, -1, -1, -1])
    np.testing.assert_array_equal(bets, [50] + [-1] * 11)
    left.apply_action(2)  # Big blind raises another 100 chips.
    left.apply_action(1)  # Small blind calls 100 chips.
    for card in (40, 41, 42):
        left.apply_action(card)
    left.apply_action(1)  # Big blind checks the flop.
    left.apply_action(2)  # Small blind bets 100 chips.
    cards, bets = encode_state(left)
    np.testing.assert_array_equal(cards, [2, 3, 40, 41, 42])
    np.testing.assert_array_equal(bets, [50, 100, 100, -1, -1, -1, 0, 100, -1, -1, -1, -1])


def test_all_public_betting_histories_fit_and_do_not_alias():
    signatures = {}
    visits = 0
    maximum_actions = [0, 0]
    def visit(state):
        nonlocal visits
        if state.is_terminal():
            return
        if state.is_chance_node():
            # Cover every betting branch for one deterministic card deal.
            visit(state.child(state.chance_outcomes()[0][0]))
            return
        visits += 1
        cards, bets = encode_state(state)
        key = (tuple(cards), tuple(bets))
        information = state.information_state_string()
        assert signatures.get(key, information) == information
        signatures[key] = information
        for index in range(2):
            maximum_actions[index] = max(maximum_actions[index], int(np.sum(bets[index*6:(index+1)*6] >= 0)))
        for action in state.legal_actions():
            visit(state.child(action))
    visit(load_fhp_game().new_initial_state())
    assert visits == 64
    assert max(maximum_actions) <= 5


def test_appendix_architecture_and_card_masking():
    model = PaperFHPNetwork({})
    assert sum(p.numel() for p in model.parameters()) == 634115
    assert model.card1.in_features == 512
    assert model.bet1.in_features == 24
    assert model.comb1.in_features == 512
    assert not any(isinstance(module, torch.nn.LayerNorm) for module in model.modules())
    embedding = CardEmbedding(8)
    cards = torch.tensor([[0, 4], [4, 0], [-1, -1]])
    output = embedding(cards)
    assert torch.equal(output[0], output[1])
    assert torch.count_nonzero(output[2]) == 0
    cards = torch.tensor([[0, 1, -1, -1, -1], [4, 8, 12, 16, 20]])
    bets = torch.tensor([[-1.] * 12, [50., 100., 100.] + [-1.] * 9])
    x = torch.cat([model.card_embeddings[0](cards[:, :2]), model.card_embeddings[1](cards[:, 2:])], 1)
    x = F.relu(model.card1(x)); x = F.relu(model.card2(x)); x = F.relu(model.card3(x))
    y = F.relu(model.bet1(torch.cat([bets.clamp(0, 1e6), bets.ge(0).float()], 1)))
    y = F.relu(model.bet2(y) + y)
    z = F.relu(model.comb1(torch.cat([x, y], 1)))
    z = F.relu(model.comb2(z) + z); z = F.relu(model.comb3(z) + z)
    z = (z - z.mean(1, keepdim=True)) / torch.sqrt(z.var(1, correction=0, keepdim=True) + 1e-5)
    assert torch.equal(model(cards, bets), model.action_head(z))
    # A card's order inside either group conveys no information to the model.
    permuted = cards[:, [1, 0, 4, 3, 2]]
    torch.testing.assert_close(model(cards, bets), model(permuted, bets), atol=2e-6, rtol=2e-6)


def test_fresh_advantage_models_and_optimizers_each_iteration():
    solver = PaperFHPSolver(tiny_config(), 76)
    initial = list(solver.advantage_networks)
    solver.train_iteration()
    first = list(solver.advantage_networks)
    solver.train_iteration()
    for player in range(2):
        assert first[player] is not initial[player]
        assert solver.advantage_networks[player] is not first[player]
        steps = [state['step'].item() for state in solver.advantage_optimizers[player].state.values()]
        assert set(steps) == {2}


def test_paper_weighted_loss_action_sum_and_gradient_clipping():
    solver = PaperFHPSolver(tiny_config(), 18)
    state = first_decision()
    buffer = CompactReservoir(1)
    buffer.add(*encode_state(state), state.legal_actions_mask(), 3, [1., 2., 3.], solver.rng)
    network = solver.advantage_networks[0]
    optimizer = solver.advantage_optimizers[0]
    result = solver._fit(network, optimizer, buffer, 1, 6)
    assert result['last_loss'] == pytest.approx(14.)  # (2*3/6)*(1^2+2^2+3^2).
    norm = torch.sqrt(sum(parameter.grad.square().sum() for parameter in network.parameters()
                          if parameter.grad is not None))
    assert norm <= 1.00001


def test_policy_is_legal_across_sampled_hands_and_immutable():
    solver = PaperFHPSolver(tiny_config(), 19)
    solver.train_iteration()
    network, _ = solver.fit_average_policy(20)
    extracted = PaperFHPPolicy(network, cache_entries=3)
    first = first_decision()
    before = extracted.action_probabilities(first)
    with torch.no_grad():
        network.action_head.bias.fill_(1000.)
    assert before == extracted.action_probabilities(first)
    rng = np.random.default_rng(17)
    for _ in range(40):
        state = solver.game.new_initial_state()
        while not state.is_terminal():
            if state.is_chance_node():
                actions, probabilities = zip(*state.chance_outcomes())
            else:
                row = extracted.action_probabilities(state)
                actions, probabilities = zip(*row.items())
                assert set(actions) == set(state.legal_actions())
                assert all(np.isfinite(probabilities))
                assert sum(probabilities) == pytest.approx(1., abs=2e-7)
                assert len(extracted._cache) <= 3
            probabilities = np.asarray(probabilities, dtype=np.float64)
            state.apply_action(int(rng.choice(actions, p=probabilities/probabilities.sum())))


def test_resume_rejects_different_scientific_configuration_and_game():
    solver = PaperFHPSolver(tiny_config(), 25)
    state = copy.deepcopy(solver.state_dict())
    state['config']['batch_size'] += 1
    with pytest.raises(ValueError, match='configuration'):
        solver.load_state_dict(state)
    state = copy.deepcopy(solver.state_dict())
    state['game_definition']['parameters']['raiseSize'] = '200 200'
    with pytest.raises(ValueError, match='game definition'):
        solver.load_state_dict(state)


def test_empty_advantage_buffer_keeps_zero_initial_regrets():
    solver = PaperFHPSolver(tiny_config(), 23)
    before = copy.deepcopy(solver.advantage_networks[1].state_dict())
    result = solver.train_iteration()
    assert result['advantage_fits'][1]['skipped'] == 'empty_reservoir'
    assert result['advantage_fits'][1]['steps'] == 0
    assert not solver.trained[1]
    assert_identical(before, solver.advantage_networks[1].state_dict())
    assert solver.advantage_gradient_steps == 2
