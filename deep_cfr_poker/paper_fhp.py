"""Paper-configured conventional Deep CFR for the repository's FHP game.

The structured network follows Brown et al. (ICML 2019), Appendix C, including
its printed width-256 default (which differs from the main paper's parameter
count). The external-sampling recursion follows Algorithm 2 and the
OpenSpiel-derived traversal in this package. Older experiments are unchanged.
"""
from __future__ import annotations

import copy
import logging
import random
import time
from collections import OrderedDict
import numpy as np
import pyspiel
import torch
from torch import nn
from torch.nn import functional as F
from open_spiel.python import policy

from .game import load_fhp_game, serialisable_game_definition

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG = dict(network_width=256, num_traversals=10000,
    advantage_train_steps=4000, strategy_train_steps=4000, batch_size=10000,
    memory_capacity=40000000, learning_rate=.001, grad_clip_norm=1.,
    normalization_epsilon=1e-5, betting_slots_per_round=6, torch_num_threads=8)


def _capture_rng():
    result = dict(python=random.getstate(), numpy=np.random.get_state(),
                  torch=torch.get_rng_state().clone())
    if torch.cuda.is_available():
        result['cuda'] = torch.cuda.get_rng_state_all()
    if hasattr(torch, 'mps') and torch.backends.mps.is_available():
        result['mps'] = torch.mps.get_rng_state()
    return result


def _restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state['cuda']])
    if 'mps' in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state['mps'].cpu())


class CardEmbedding(nn.Module):
    """Appendix C rank + suit + physical-card embedding, summed within a set."""
    def __init__(self, width):
        super().__init__()
        self.rank = nn.Embedding(13, width)
        self.suit = nn.Embedding(4, width)
        self.card = nn.Embedding(52, width)

    def forward(self, cards):
        valid = cards.ge(0).unsqueeze(-1)
        safe = cards.clamp_min(0)
        embedded = self.card(safe) + self.rank(safe // 4) + self.suit(safe % 4)
        return (embedded * valid).sum(dim=1)


class PaperFHPNetwork(nn.Module):
    """Printed Appendix C topology, with separate hole-card and flop groups.

    The undefined appendix ``normalize`` is implemented as per-row population
    variance normalization, epsilon inside the square root, no affine weights.
    """
    def __init__(self, config):
        super().__init__()
        self.config = {**DEFAULT_CONFIG, **config}
        self.width = width = int(self.config['network_width'])
        self.epsilon = float(self.config['normalization_epsilon'])
        self.card_embeddings = nn.ModuleList([CardEmbedding(width) for _ in range(2)])
        self.card1 = nn.Linear(2 * width, width)
        self.card2 = nn.Linear(width, width)
        self.card3 = nn.Linear(width, width)
        self.bet1 = nn.Linear(4 * int(self.config['betting_slots_per_round']), width)
        self.bet2 = nn.Linear(width, width)
        self.comb1 = nn.Linear(2 * width, width)
        self.comb2 = nn.Linear(width, width)
        self.comb3 = nn.Linear(width, width)
        self.action_head = nn.Linear(width, 3)

    def forward(self, cards, bets):
        cards = torch.cat([self.card_embeddings[0](cards[:, :2]),
                           self.card_embeddings[1](cards[:, 2:])], dim=1)
        x = F.relu(self.card1(cards))
        x = F.relu(self.card2(x))
        x = F.relu(self.card3(x))
        bet_features = torch.cat([bets.clamp(0, 1e6), bets.ge(0).to(bets.dtype)], dim=1)
        y = F.relu(self.bet1(bet_features))
        y = F.relu(self.bet2(y) + y)
        z = F.relu(self.comb1(torch.cat([x, y], dim=1)))
        z = F.relu(self.comb2(z) + z)
        z = F.relu(self.comb3(z) + z)
        z = (z - z.mean(dim=1, keepdim=True)) / torch.sqrt(
            z.var(dim=1, unbiased=False, keepdim=True) + self.epsilon)
        return self.action_head(z)


def encode_state(state, betting_slots_per_round=6):
    """Encode only the acting player's observable cards and betting history.

    OpenSpiel's 52 card positions already use rank*4+suit. Two private cards
    and three public cards form separate unordered embedding groups. Unknown
    flop cards are -1. Bets record newly committed native chips (50/100 blinds,
    100-chip raises), including calls; checks are 0 and absent slots -1. Fixed
    blinds are reconstructed, not added as action slots. Seat and round are
    determined by the public action history and whether the flop is visible.
    """
    if state.is_terminal() or state.is_chance_node():
        raise ValueError('Only decision states have a model input')
    tensor = np.asarray(state.information_state_tensor(), dtype=np.float32)
    if tensor.shape != (190,):
        raise ValueError('Paper FHP encoder requires the frozen 190-value FHP game')
    private = np.flatnonzero(tensor[2:54])
    public = np.flatnonzero(tensor[54:106])
    if len(private) != 2 or len(public) not in (0, 3):
        raise ValueError('Unexpected FHP card groups')
    cards = np.full(5, -1, dtype=np.int8)
    cards[:2] = private
    cards[2:2+len(public)] = public
    bets = np.full(2 * betting_slots_per_round, -1, dtype=np.int16)
    # This string contains the acting player's information, never hidden cards.
    information = state.information_state_string()
    sequence = information.rsplit('[Sequences: ', 1)[-1]
    if not sequence.endswith(']'):
        raise ValueError('Unrecognized OpenSpiel public betting format')
    rounds = sequence[:-1].split('|')
    if len(rounds) != 1 + bool(len(public)):
        raise ValueError('Public betting rounds disagree with visible board')
    for round_index, actions in enumerate(rounds):
        if len(actions) > betting_slots_per_round:
            raise ValueError('Betting history exceeds configured slots')
        committed = [50, 100] if round_index == 0 else [0, 0]
        first_player = round_index
        for position, action in enumerate(actions):
            player = (first_player + position) % 2
            amount = max(committed) - committed[player]
            if action == 'r':
                amount += 100
            elif action != 'c':
                raise ValueError(f'Unrecognized FHP decision-history action {action!r}')
            committed[player] += amount
            bets[round_index * betting_slots_per_round + position] = amount
    return cards, bets


def _legal_bits(legal):
    legal = np.asarray(legal, dtype=np.bool_)
    if legal.shape != (3,) or not legal.any():
        raise ValueError('A replay record needs at least one legal action')
    return np.uint8(np.dot(legal, [1, 2, 4]))


def _unpack_legal(bits):
    return (np.asarray(bits)[..., None] & np.asarray([1, 2, 4], dtype=np.uint8)) != 0


def _input_key(cards, bets, legal):
    return cards.tobytes() + bets.tobytes() + bytes([int(_legal_bits(legal))])


class CompactReservoir:
    """Uniform Algorithm-R replay without a growing information-set dictionary.

    Exact native feature values use int8 cards, int16 bet amounts and one byte
    for legal actions. With twelve betting slots, each row uses 46 bytes;
    three full 40-million-record reservoirs occupy 5.52 GB (5.14 GiB), plus
    allocation/transient overhead. Arrays grow lazily; no lossy quantization.
    """
    def __init__(self, capacity, betting_slots_per_round=6):
        self.capacity = int(capacity)
        self.slots = 2 * int(betting_slots_per_round)
        if self.capacity < 1 or self.slots < 1:
            raise ValueError('Replay capacity and slot count must be positive')
        self.size = self.add_count = self._allocated = 0
        self.cards = np.empty((0, 5), dtype=np.int8)
        self.bets = np.empty((0, self.slots), dtype=np.int16)
        self.legal_bits = np.empty(0, dtype=np.uint8)
        self.iterations = np.empty(0, dtype=np.int32)
        self.targets = np.empty((0, 3), dtype=np.float32)

    def __len__(self):
        return self.size

    def _arrays(self, size):
        return [('cards', (size, 5), np.int8), ('bets', (size, self.slots), np.int16),
                ('legal_bits', (size,), np.uint8), ('iterations', (size,), np.int32),
                ('targets', (size, 3), np.float32)]

    def _grow(self):
        new_size = min(self.capacity, max(1024, 2 * self._allocated))
        for name, shape, dtype in self._arrays(new_size):
            value = np.empty(shape, dtype=dtype)
            value[:self.size] = getattr(self, name)[:self.size]
            setattr(self, name, value)
        self._allocated = new_size

    def add(self, cards, bets, legal, iteration, target, rng):
        # encode_state produces exact compact dtypes; validate external records
        # before casting to avoid silently wrapping unsupported feature values.
        cards, bets = np.asarray(cards), np.asarray(bets)
        if (cards.shape != (5,) or bets.shape != (self.slots,)
                or not np.array_equal(cards, cards.astype(np.int8))
                or np.any(cards < -1) or np.any(cards > 51)
                or not np.array_equal(bets, bets.astype(np.int16))):
            raise ValueError('Replay features exceed the exact FHP encoding')
        legal_bits = _legal_bits(legal)
        self.add_count += 1
        if self.size < self.capacity:
            if self.size == self._allocated:
                self._grow()
            index = self.size
            self.size += 1
        else:
            index = int(rng.integers(self.add_count))
            if index >= self.capacity:
                return
        self.cards[index], self.bets[index] = cards, bets
        self.legal_bits[index] = legal_bits
        self.iterations[index], self.targets[index] = iteration, target

    def sample(self, count, rng):
        if not self.size:
            raise ValueError('Cannot fit an empty replay reservoir')
        # Identical replacement minibatch convention to Leduc Experiment 31.
        indices = rng.integers(self.size, size=int(count))
        return (self.cards[indices], self.bets[indices], _unpack_legal(self.legal_bits[indices]),
                self.iterations[indices], self.targets[indices])

    def state_dict(self):
        return dict(capacity=self.capacity, slots=self.slots, size=self.size, add_count=self.add_count,
            **{name: getattr(self, name)[:self.size] for name, _, _ in self._arrays(self.size)})

    def load_state_dict(self, state):
        if int(state['capacity']) != self.capacity or int(state['slots']) != self.slots:
            raise ValueError('Checkpoint reservoir capacity or feature shape differs')
        self.size, self.add_count = int(state['size']), int(state['add_count'])
        if not 0 <= self.size <= self.capacity or self.add_count < self.size:
            raise ValueError('Invalid reservoir checkpoint counters')
        self._allocated = self.size
        for name, shape, dtype in self._arrays(self.size):
            value = np.asarray(state[name], dtype=dtype)
            if value.shape != shape:
                raise ValueError('Invalid reservoir checkpoint shapes')
            setattr(self, name, value.copy())


def regret_matching(values, legal):
    """Legal regret matching, with highest-raw-regret fallback from the paper."""
    probabilities = np.maximum(values, 0.) * legal
    total = probabilities.sum()
    if total > 0:
        return probabilities / total
    probabilities = np.zeros(3, dtype=np.float64)
    probabilities[int(np.argmax(np.where(legal, values, -np.inf)))] = 1.
    return probabilities


class PaperFHPPolicy(policy.Policy):
    """Immutable average network with bounded, on-demand inference caching."""
    def __init__(self, network, game=None, table=None, *, cache_entries=4096):
        game = game or load_fhp_game()
        super().__init__(game, list(range(game.num_players())))
        self.network = copy.deepcopy(network).eval()
        self.device = next(self.network.parameters()).device
        self.cache_entries = int(cache_entries)
        self._cache = OrderedDict()

    def action_probabilities(self, state, player_id=None):
        if state.is_terminal():
            return {}
        if state.is_chance_node():
            return dict(state.chance_outcomes())
        if player_id is not None and player_id != state.current_player():
            raise ValueError('Query must refer to acting player')
        cards, bets = encode_state(state, int(self.network.config['betting_slots_per_round']))
        legal = np.asarray(state.legal_actions_mask(), dtype=np.bool_)
        key = _input_key(cards, bets, legal)
        row = self._cache.get(key)
        if row is None:
            with torch.no_grad():
                output = self.network(torch.as_tensor(cards[None], dtype=torch.long, device=self.device),
                    torch.as_tensor(bets[None], dtype=torch.float32, device=self.device))[0]
                row = torch.softmax(output.masked_fill(
                    ~torch.as_tensor(legal, device=self.device), -torch.inf), dim=0).cpu().numpy()
            if self.cache_entries > 0:
                self._cache[key] = row
                if len(self._cache) > self.cache_entries:
                    self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        return {action: float(row[action]) for action in state.legal_actions()}


class PaperFHPSolver:
    """Conventional paper-configured Deep CFR with full restart state."""
    def __init__(self, config, seed, device='cpu'):
        self.config = {**DEFAULT_CONFIG, **config}
        for key in ['network_width', 'num_traversals', 'advantage_train_steps',
                'strategy_train_steps', 'batch_size', 'memory_capacity',
                'betting_slots_per_round', 'torch_num_threads']:
            if int(self.config[key]) < 1:
                raise ValueError(f'{key} must be positive')
        for key in ['learning_rate', 'grad_clip_norm', 'normalization_epsilon']:
            if not np.isfinite(self.config[key]) or self.config[key] <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if int(self.config['betting_slots_per_round']) < 5:
            raise ValueError('FHP requires at least five betting slots per round')
        self.seed, self.device = int(seed), torch.device(device)
        torch.set_num_threads(int(self.config['torch_num_threads']))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.rng = np.random.default_rng(seed)
        self.game = load_fhp_game()
        self.advantage_networks = [self._new_network() for _ in range(2)]
        for network in self.advantage_networks:
            nn.init.zeros_(network.action_head.weight)
            nn.init.zeros_(network.action_head.bias)
        self.advantage_optimizers = [self._new_optimizer(n) for n in self.advantage_networks]
        self.trained = [False, False]
        self.advantage_buffers = [CompactReservoir(self.config['memory_capacity'], self.config['betting_slots_per_round']) for _ in range(2)]
        self.strategy_buffer = CompactReservoir(self.config['memory_capacity'], self.config['betting_slots_per_round'])
        self.completed_iterations = self.nodes_touched = self.advantage_gradient_steps = 0
        self._strategy_cache = [OrderedDict(), OrderedDict()]

    def _new_network(self):
        return PaperFHPNetwork(self.config).to(self.device)

    def _new_optimizer(self, network):
        return torch.optim.Adam(network.parameters(), lr=float(self.config['learning_rate']))

    def _strategy(self, cards, bets, legal, player):
        key = _input_key(cards, bets, legal)
        cache = self._strategy_cache[player]
        cached = cache.get(key)
        if cached is None:
            if not self.trained[player]:
                values = np.zeros(3, dtype=np.float32)
            else:
                with torch.no_grad():
                    values = self.advantage_networks[player](
                        torch.as_tensor(cards[None], dtype=torch.long, device=self.device),
                        torch.as_tensor(bets[None], dtype=torch.float32, device=self.device))[0].cpu().numpy()
            cached = regret_matching(values, legal)
            cache[key] = cached
            if len(cache) > 4096:
                cache.popitem(last=False)
        else:
            cache.move_to_end(key)
        return cached

    def _traverse(self, state, traverser, iteration):
        # OpenSpiel/Algorithm 2: one chance/opponent child, all traverser children.
        self.nodes_touched += 1
        if state.is_terminal():
            return state.returns()[traverser]
        if state.is_chance_node():
            actions, probabilities = zip(*state.chance_outcomes())
            action = int(self.rng.choice(actions, p=probabilities))
            return self._traverse(state.child(action), traverser, iteration)
        actor = state.current_player()
        cards, bets = encode_state(state, int(self.config['betting_slots_per_round']))
        legal = np.asarray(state.legal_actions_mask(), dtype=np.bool_)
        probabilities = self._strategy(cards, bets, legal, actor)
        if actor == traverser:
            values = np.zeros(3, dtype=np.float64)
            for action in state.legal_actions():
                values[action] = self._traverse(state.child(action), traverser, iteration)
            value = float(probabilities @ values)
            regrets = (values - value) * legal
            self.advantage_buffers[actor].add(cards, bets, legal, iteration, regrets, self.rng)
            return value
        self.strategy_buffer.add(cards, bets, legal, iteration, probabilities, self.rng)
        action = int(self.rng.choice(3, p=probabilities))
        return self._traverse(state.child(action), traverser, iteration)

    def _fit(self, network, optimizer, buffer, steps, iteration, *, strategy=False):
        network.train()
        losses, norms = [], []
        started = time.perf_counter()
        for _ in range(int(steps)):
            cards, bets, legal, iterations, targets = buffer.sample(self.config['batch_size'], self.rng)
            cards = torch.as_tensor(cards, dtype=torch.long, device=self.device)
            bets = torch.as_tensor(bets, dtype=torch.float32, device=self.device)
            legal = torch.as_tensor(legal, device=self.device)
            targets = torch.as_tensor(targets, device=self.device)
            weights = torch.as_tensor(2. * iterations.astype(np.float32) / iteration, device=self.device)
            output = network(cards, bets)
            if strategy:
                output = torch.softmax(output.masked_fill(~legal, -torch.inf), dim=1)
            loss = (((output - targets).square() * legal).sum(dim=1) * weights).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite paper-FHP fitting loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(network.parameters(),
                float(self.config['grad_clip_norm']), error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            norms.append(float(norm.detach().cpu()))
            if (_ + 1) % 1000 == 0:
                LOGGER.info("%s fit iteration=%s step=%s/%s loss=%.6g",
                            "policy" if strategy else "advantage", iteration, _ + 1, steps, losses[-1])
        network.eval()
        return dict(steps=int(steps), last_loss=losses[-1], mean_loss=float(np.mean(losses)),
            mean_preclip_gradient_norm=float(np.mean(norms)), fit_seconds=time.perf_counter()-started)

    def train_iteration(self):
        iteration, traversal_seconds, fits = self.completed_iterations + 1, 0., []
        for player in range(2):
            LOGGER.info("Iteration %s player %s: collecting %s traversals",
                        iteration, player, self.config["num_traversals"])
            started = time.perf_counter()
            for _ in range(int(self.config['num_traversals'])):
                self._traverse(self.game.new_initial_state(), player, iteration)
            traversal_seconds += time.perf_counter() - started
            LOGGER.info("Iteration %s player %s: fitting advantage network; buffer=%s nodes=%s",
                        iteration, player, len(self.advantage_buffers[player]), self.nodes_touched)
            if len(self.advantage_buffers[player]):
                network = self._new_network()
                optimizer = self._new_optimizer(network)
                fit = self._fit(network, optimizer, self.advantage_buffers[player],
                                self.config['advantage_train_steps'], iteration)
                self.advantage_networks[player], self.advantage_optimizers[player] = network, optimizer
                self.trained[player] = True
                self._strategy_cache[player].clear()
                self.advantage_gradient_steps += int(fit['steps'])
            else:
                # An opponent can fold every sampled hand, especially in a
                # tiny smoke run. There is then no target for this player: keep
                # its initial zero regrets rather than fit fabricated examples.
                fit = dict(steps=0, last_loss=None, mean_loss=None,
                    mean_preclip_gradient_norm=None, fit_seconds=0., skipped='empty_reservoir')
            fits.append(fit)
        self.completed_iterations = iteration
        return dict(iteration=iteration, nodes_touched=self.nodes_touched,
            traversal_seconds=traversal_seconds, advantage_fit_seconds=sum(f['fit_seconds'] for f in fits),
            advantage_fits=fits, advantage_buffer_sizes=[len(b) for b in self.advantage_buffers],
            strategy_buffer_size=len(self.strategy_buffer), advantage_gradient_steps=self.advantage_gradient_steps)

    def fit_average_policy(self, extraction_seed):
        """Fresh policy extraction with every training RNG restored afterward."""
        if self.completed_iterations < 1:
            raise ValueError('Train at least one iteration before policy extraction')
        external_rng, learner_rng = _capture_rng(), self.rng
        try:
            random.seed(extraction_seed)
            np.random.seed(extraction_seed)
            torch.manual_seed(extraction_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(extraction_seed)
            self.rng = np.random.default_rng(extraction_seed)
            network = self._new_network()
            optimizer = self._new_optimizer(network)
            diagnostics = self._fit(network, optimizer, self.strategy_buffer,
                self.config['strategy_train_steps'], self.completed_iterations, strategy=True)
            diagnostics.update(extraction_seed=int(extraction_seed), iteration=self.completed_iterations,
                policy_parameter_count=sum(p.numel() for p in network.parameters()))
            return network, diagnostics
        finally:
            self.rng = learner_rng
            _restore_rng(external_rng)

    def policy_for_network(self, network):
        return PaperFHPPolicy(network, self.game)

    def state_dict(self):
        """Full restart payload for immediate torch.save between iterations.

        Replay arrays are views to avoid gigabyte copies. Deep-copy this payload
        if retaining it in memory while continuing to train.
        """
        return dict(format='paper_fhp_v1', config=copy.deepcopy(self.config), seed=self.seed,
            game_definition=serialisable_game_definition(), completed_iterations=self.completed_iterations,
            nodes_touched=self.nodes_touched, advantage_gradient_steps=self.advantage_gradient_steps,
            trained=list(self.trained), advantage_networks=[n.state_dict() for n in self.advantage_networks],
            advantage_optimizers=[o.state_dict() for o in self.advantage_optimizers],
            advantage_buffers=[b.state_dict() for b in self.advantage_buffers],
            strategy_buffer=self.strategy_buffer.state_dict(),
            learner_rng=copy.deepcopy(self.rng.bit_generator.state), rng=_capture_rng())

    def load_state_dict(self, state):
        if state.get('format') != 'paper_fhp_v1':
            raise ValueError('Unrecognized paper FHP checkpoint format')
        if state['config'] != self.config:
            raise ValueError('Checkpoint algorithm configuration differs')
        if state['game_definition'] != serialisable_game_definition():
            raise ValueError('Checkpoint FHP game definition differs')
        self.seed = int(state['seed'])
        self.completed_iterations = int(state['completed_iterations'])
        self.nodes_touched = int(state['nodes_touched'])
        self.advantage_gradient_steps = int(state['advantage_gradient_steps'])
        self.trained = list(state['trained'])
        for network, optimizer, net_state, opt_state in zip(self.advantage_networks,
                self.advantage_optimizers, state['advantage_networks'], state['advantage_optimizers']):
            network.load_state_dict(net_state)
            optimizer.load_state_dict(opt_state)
            network.eval()
        for buffer, buffer_state in zip(self.advantage_buffers, state['advantage_buffers']):
            buffer.load_state_dict(buffer_state)
        self.strategy_buffer.load_state_dict(state['strategy_buffer'])
        self.rng.bit_generator.state = copy.deepcopy(state['learner_rng'])
        self._strategy_cache = [OrderedDict(), OrderedDict()]
        _restore_rng(state['rng'])

    def fidelity_metadata(self):
        return dict(paper='https://proceedings.mlr.press/v97/brown19b/brown19b.pdf',
            network_source='https://proceedings.mlr.press/v97/brown19b/brown19b-supp.pdf#page=8',
            game=str(self.game), game_definition=serialisable_game_definition(),
            network_parameter_count=sum(p.numel() for p in self.advantage_networks[0].parameters()),
            implementation='Same paper-configured core and hyperparameters as Leduc Experiment 31; FHP game adapter and scalable replay.',
            width_choice='Appendix C default; main-paper 98,948 parameter count is not reproduced.',
            normalization='Per-row population variance; epsilon inside sqrt; no learned affine weights.',
            card_mapping='Observable OpenSpiel rank*4+suit IDs; separate two-hole/three-flop groups; unknown cards -1.',
            bet_encoding='Newly committed native chips per action; check=0, missing=-1; fixed blinds reconstructed; 12 round slots.',
            loss='Mean of 2*t/T times summed legal-action squared errors; legal-action policy softmax.',
            minibatches='Uniform independent sampling with replacement, even before buffer reaches batch size.',
            policy_extraction='Fresh policy/Adam per checkpoint; fit steps are a local assumption; RNG isolated.',
            zero_regret_ties='First legal action among tied highest raw regrets.',
            empty_reservoir='If no traverser example has ever been reached, keep zero initial regrets and record a skipped fit.',
            nodes_touched='Training recursion entries including chance and terminal nodes; evaluation excluded.',
            reservoir_storage='Exact int8 cards, int16 native bets, packed legal mask, int32 iteration, float32 targets; 46 bytes/row at 12 slots.',
            maximum_replay_bytes=3 * int(self.config['memory_capacity']) * (22 + 4 * int(self.config['betting_slots_per_round'])),
            inference='On-demand features and bounded caches; no exhaustive information-set enumeration.')
