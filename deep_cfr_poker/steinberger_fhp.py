"""Steinberger's distributed FHP learner transferred to the thesis FHP game.

The source uses Flop5Holdem; this adapter deliberately retains the thesis's
three-card fixed-limit OpenSpiel game. Logical actor/shard semantics follow
Eric Steinberger's Deep-CFR (2e664eb) and PokerRL (e02ea66), MIT licensed.
See THIRD_PARTY_NOTICES.md. Twenty logical actors execute sequentially on one
host; this is not a reproduction of the source's 24-core wall-clock results.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from .game import load_fhp_game, serialisable_game_definition
from .steinberger_fhp_core import (SteinbergerFHPValueNet, HistoricalAdam,
    historical_clip_grad_norm_, regret_matching, weighted_regret_loss)
from .steinberger_fhp_features import SteinbergerFHPEncoder, REWARD_SCALE
from .steinberger_fhp_storage import (AUTHOR_COMMIT, POKERRL_COMMIT,
    CompactAdvantageReplay, LinearHistoryArchive, atomic_torch_save,
    load_archive_policy)


DEFAULT_CONFIG = dict(card_width=192, network_width=64, logical_shards=20,
    num_traversals=15_000, advantage_train_steps=4_000, batch_size=512,
    memory_capacity=2_000_000, learning_rate=.001, grad_clip_norm=10.,
    torch_num_threads=8, archive_chunk_iterations=128, inference_cache_size=20_000)
CHECKPOINT_FORMAT = "steinberger_fhp_solver_v1"


def mean_shard_gradients(network, buffers, encoder, generators, *, batch_size, device="cpu"):
    """Source gradient contract: mean of contributing actor gradients.

    An underfilled shard contributes no gradient, not a zero gradient. Its own
    accepted-iteration denominator is applied before its local mean loss.
    Clipping and the single optimizer step belong to the central caller.
    """
    gradient_sources, losses = [], []
    for buffer, generator in zip(buffers, generators):
        if len(buffer) < batch_size:
            continue
        batch = buffer.sample(batch_size, generator, device=device)
        features, masks = encoder.encode_batch(batch.records, device=device)
        network.zero_grad(set_to_none=True)
        predictions = network(features, masks)
        loss = weighted_regret_loss(predictions, batch.targets, batch.loss_weights)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite author-shard regret loss")
        loss.backward()
        gradients = {}
        for name, parameter in network.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(f"Missing/non-finite author gradient: {name}")
            gradients[name] = parameter.grad.detach().clone()
        gradient_sources.append(gradients)
        losses.append(float(loss.detach().cpu()))
    network.zero_grad(set_to_none=True)
    if not gradient_sources:
        return None, None, 0
    gradients = {name: torch.stack([source[name] for source in gradient_sources]).mean(dim=0)
                 for name, _ in network.named_parameters()}
    return gradients, float(np.mean(losses)), len(gradient_sources)


class SteinbergerFHPSolver:
    """Two-player external sampling with independent logical actor streams.

    Each actor owns one NumPy traversal/replacement RNG and one CPU Torch
    opponent/minibatch RNG, shared across that actor's two player reservoirs.
    Central network initialization has a separate Torch stream. All stream
    states are saved; unrelated global RNG consumption cannot change training.
    Only complete outer iterations can be saved or exported.
    """
    def __init__(self, config=None, seed=1234, device="cpu", archive_dir=None):
        supplied = config or {}
        unknown = set(supplied) - set(DEFAULT_CONFIG)
        if unknown:
            raise ValueError(f"Unknown Steinberger FHP configuration fields: {sorted(unknown)}")
        self.config = {**DEFAULT_CONFIG, **supplied}
        integer_fields = ("card_width", "network_width", "logical_shards", "num_traversals",
            "advantage_train_steps", "batch_size", "memory_capacity", "torch_num_threads",
            "archive_chunk_iterations", "inference_cache_size")
        for name in integer_fields:
            value = self.config[name]
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f"{name} must be a positive integer")
            self.config[name] = int(value)
        if self.config["card_width"] != 192 or self.config["network_width"] != 64:
            raise ValueError("The author FHP topology requires card width192 and other width64")
        for name in ("learning_rate", "grad_clip_norm"):
            if not np.isfinite(self.config[name]) or self.config[name] <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if isinstance(seed, bool) or int(seed) != seed or not 0 <= seed < 2**32:
            raise ValueError("Seed must be a uint32 integer")
        self.seed, self.device = int(seed), torch.device(device)
        if self.device.type != "cpu":
            raise ValueError("The validated author-FHP transfer currently supports CPU execution")
        torch.set_num_threads(self.config["torch_num_threads"])
        self.game = load_fhp_game()
        self.encoder = SteinbergerFHPEncoder()
        self._model_rng = torch.Generator(device="cpu").manual_seed(self.seed).get_state()
        self.networks = [self._new_network() for _ in range(2)]
        self.advantage_networks = self.networks
        seeds = np.random.SeedSequence([self.seed, 203917]).spawn(self.config["logical_shards"])
        self.actor_numpy_rngs, self.actor_torch_rngs = [], []
        for sequence in seeds:
            numpy_seed, torch_seed = sequence.generate_state(2, dtype=np.uint32)
            self.actor_numpy_rngs.append(np.random.RandomState(int(numpy_seed)))
            self.actor_torch_rngs.append(torch.Generator(device="cpu").manual_seed(int(torch_seed)))
        self.advantage_buffers = [[CompactAdvantageReplay(self.config["memory_capacity"], rng)
                                  for rng in self.actor_numpy_rngs] for _ in range(2)]
        self._archive_dir_explicit = archive_dir is not None
        self._temporary_archive = None
        if archive_dir is None:
            self._temporary_archive = tempfile.TemporaryDirectory(prefix="steinberger_fhp_")
            archive_dir = self._temporary_archive.name
        self.archive = LinearHistoryArchive(archive_dir, self.networks[0],
            encoder_metadata=self.encoder.metadata(), config=self.config, seed=self.seed,
            chunk_iterations=self.config["archive_chunk_iterations"])
        self._caches = [OrderedDict(), OrderedDict()]
        self.completed_iterations = self.nodes_touched = self.advantage_gradient_steps = 0
        self.decision_nodes_touched = self.chance_nodes_touched = self.terminal_nodes_touched = 0
        self.traversals_completed = 0
        self._inside_iteration = False

    def _new_network(self):
        # Initializing or evaluating another policy must not perturb this stream.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self._model_rng)
            network = SteinbergerFHPValueNet(self.encoder,
                card_width=self.config["card_width"], width=self.config["network_width"])
            self._model_rng = torch.get_rng_state().clone()
        return network.to(self.device)

    def _strategy(self, record, player):
        key, cache = int(record), self._caches[player]
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        features, masks = self.encoder.encode_batch(np.asarray([record], dtype=np.uint64), device=self.device)
        self.networks[player].eval()
        with torch.no_grad():
            values = self.networks[player](features, masks)
            if not torch.isfinite(values).all():
                raise FloatingPointError("Non-finite current-policy regret predictions")
            probabilities = regret_matching(values, masks)[0].cpu().numpy().copy()
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("Non-finite current-policy probabilities")
        cache[key] = probabilities
        if len(cache) > self.config["inference_cache_size"]:
            cache.popitem(last=False)
        return probabilities

    def _traverse(self, state, traverser, iteration, actor):
        self.nodes_touched += 1
        if state.is_terminal():
            self.terminal_nodes_touched += 1
            return float(state.returns()[traverser]) / REWARD_SCALE
        rng = self.actor_numpy_rngs[actor]
        if state.is_chance_node():
            self.chance_nodes_touched += 1
            actions, probabilities = zip(*state.chance_outcomes())
            action = int(rng.choice(actions, p=probabilities))
            return self._traverse(state.child(action), traverser, iteration, actor)
        self.decision_nodes_touched += 1
        player = state.current_player()
        record = self.encoder.encode(state)
        probabilities = self._strategy(record, player)
        if player != traverser:
            action = int(torch.multinomial(torch.from_numpy(probabilities), 1,
                                           generator=self.actor_torch_rngs[actor]).item())
            return self._traverse(state.child(action), traverser, iteration, actor)
        actions = np.asarray(state.legal_actions(), dtype=np.int64)
        rng.shuffle(actions)
        regrets, expected_value = np.zeros(3, dtype=np.float32), 0.0
        for action in actions:
            value = self._traverse(state.child(int(action)), traverser, iteration, actor)
            contribution = float(probabilities[action]) * value
            expected_value += contribution
            regrets -= contribution
            regrets[action] += value
        mask = np.zeros(3, dtype=np.float32)
        mask[actions] = 1.
        regrets *= mask / len(actions)
        self.advantage_buffers[player][actor].add(record, regrets, iteration)
        return expected_value

    def _fit_player(self, player):
        started = time.perf_counter()
        # Unlike the released Leduc recipe, the released FHP experiment resets
        # both weights and Adam at every fit, after collecting traversal data.
        self.networks[player] = self._new_network()
        network = self.networks[player]
        network.train()
        optimizer = HistoricalAdam(network.parameters(), lr=self.config["learning_rate"])
        losses, contributor_counts, clipping_norms = [], [], []
        if any(len(b) >= self.config["batch_size"] for b in self.advantage_buffers[player]):
            for _ in range(self.config["advantage_train_steps"]):
                gradients, loss, count = mean_shard_gradients(network,
                    self.advantage_buffers[player], self.encoder, self.actor_torch_rngs,
                    batch_size=self.config["batch_size"], device=self.device)
                if gradients is None:
                    continue
                for name, parameter in network.named_parameters():
                    parameter.grad = gradients[name]
                norm = historical_clip_grad_norm_(network.parameters(), self.config["grad_clip_norm"])
                optimizer.step()
                if any(not torch.isfinite(p).all() for p in network.parameters()):
                    raise FloatingPointError("Non-finite author-network weights after fitting")
                losses.append(loss)
                contributor_counts.append(count)
                clipping_norms.append(float(norm))
        self._caches[player].clear()
        return dict(player=player, steps=len(losses), fit_seconds=time.perf_counter() - started,
                    mean_loss=float(np.mean(losses)) if losses else None,
                    last_loss=losses[-1] if losses else None,
                    contributing_shards=min(contributor_counts) if contributor_counts else 0,
                    mean_gradient_norm=float(np.mean(clipping_norms)) if clipping_norms else None,
                    reinitialized=True)

    def train_iteration(self):
        if self._inside_iteration:
            raise RuntimeError("An incomplete outer iteration must be restored from a full checkpoint")
        self._inside_iteration = True
        started = time.perf_counter()
        iteration = self.completed_iterations + 1
        traversal_seconds = archive_seconds = 0.0
        fits = []
        for player in range(2):
            clock = time.perf_counter()
            for actor in range(self.config["logical_shards"]):
                for _ in range(self.config["num_traversals"]):
                    self._traverse(self.game.new_initial_state(), player, iteration, actor)
                    self.traversals_completed += 1
            traversal_seconds += time.perf_counter() - clock
            fit = self._fit_player(player)
            fits.append(fit)
            self.advantage_gradient_steps += fit["steps"]
            clock = time.perf_counter()
            self.archive.capture(self.networks[player], player, iteration)
            archive_seconds += time.perf_counter() - clock
        self.completed_iterations = iteration
        self._inside_iteration = False
        return dict(iteration=iteration, alternating_player_updates=2 * iteration,
            nodes_touched=self.nodes_touched, decision_nodes_touched=self.decision_nodes_touched,
            chance_nodes_touched=self.chance_nodes_touched, terminal_nodes_touched=self.terminal_nodes_touched,
            traversals_completed=self.traversals_completed, traversal_seconds=traversal_seconds,
            advantage_fit_seconds=sum(fit["fit_seconds"] for fit in fits), archive_seconds=archive_seconds,
            active_seconds=time.perf_counter() - started, advantage_fits=fits,
            advantage_gradient_steps=self.advantage_gradient_steps,
            advantage_buffer_sizes=[sum(map(len, buffers)) for buffers in self.advantage_buffers],
            replay_shard_sizes=[[len(b) for b in buffers] for buffers in self.advantage_buffers],
            archive_sizes=[self.archive.count, self.archive.count])

    def _require_boundary(self):
        if self._inside_iteration or self.archive.partial or self.archive.count != self.completed_iterations:
            raise RuntimeError("Persistence/evaluation requires a complete two-player iteration")

    def state_dict(self):
        """Immediate-save payload; replay arrays are borrowed, never cloned here.

        Network initialization and all actor streams are preserved. No optimizer
        survives a complete fit; source online=False creates a fresh one next
        time. A mid-fit resume would require a different checkpoint contract.
        """
        self._require_boundary()
        return dict(format=CHECKPOINT_FORMAT, config=copy.deepcopy(self.config), seed=self.seed,
            game=serialisable_game_definition(), encoder=self.encoder.metadata(),
            author_commit=AUTHOR_COMMIT, pokerrl_commit=POKERRL_COMMIT,
            completed_iterations=self.completed_iterations, nodes_touched=self.nodes_touched,
            decision_nodes_touched=self.decision_nodes_touched, chance_nodes_touched=self.chance_nodes_touched,
            terminal_nodes_touched=self.terminal_nodes_touched, traversals_completed=self.traversals_completed,
            advantage_gradient_steps=self.advantage_gradient_steps,
            networks=[network.state_dict() for network in self.networks],
            buffers=[[buffer.state_dict() for buffer in buffers] for buffers in self.advantage_buffers],
            model_rng=self._model_rng.clone(), actor_numpy_rngs=[rng.get_state() for rng in self.actor_numpy_rngs],
            actor_torch_rngs=[rng.get_state() for rng in self.actor_torch_rngs],
            archive=self.archive.state_dict())

    def load_state_dict(self, state):
        if state.get("format") != CHECKPOINT_FORMAT:
            raise ValueError("Unsupported author-FHP solver checkpoint")
        expected = {"config": self.config, "seed": self.seed, "game": serialisable_game_definition(),
                    "encoder": self.encoder.metadata(), "author_commit": AUTHOR_COMMIT,
                    "pokerrl_commit": POKERRL_COMMIT}
        if any(state.get(key) != value for key, value in expected.items()):
            raise ValueError("Saved author-FHP configuration, game, seed or source differs")
        counters = ("completed_iterations", "nodes_touched", "decision_nodes_touched",
                    "chance_nodes_touched", "terminal_nodes_touched", "traversals_completed",
                    "advantage_gradient_steps")
        if any(not isinstance(state.get(name), int) or state[name] < 0 for name in counters):
            raise ValueError("Invalid author-FHP checkpoint counters")
        if state["nodes_touched"] != sum(state[name] for name in
                ("decision_nodes_touched", "chance_nodes_touched", "terminal_nodes_touched")):
            raise ValueError("Saved training node counters disagree")
        shards = self.config["logical_shards"]
        expected_traversals = state["completed_iterations"] * 2 * shards * self.config["num_traversals"]
        if state["traversals_completed"] != expected_traversals:
            raise ValueError("Saved traversal count disagrees with completed iterations")
        maximum_steps = state["completed_iterations"] * 2 * self.config["advantage_train_steps"]
        if state["advantage_gradient_steps"] > maximum_steps:
            raise ValueError("Saved gradient count exceeds completed player fits")
        if (len(state["networks"]) != 2 or len(state["buffers"]) != 2
                or any(len(buffers) != shards for buffers in state["buffers"])
                or len(state["actor_numpy_rngs"]) != shards or len(state["actor_torch_rngs"]) != shards):
            raise ValueError("Saved logical-actor population differs")
        if state["archive"]["manifest"]["completed_iterations"] != state["completed_iterations"]:
            raise ValueError("Replay learner and historical-policy prefix disagree")
        for buffers in state["buffers"]:
            for buffer in buffers:
                if buffer["last_accepted_iteration"] is not None and buffer["last_accepted_iteration"] > state["completed_iterations"]:
                    raise ValueError("Replay contains a future iteration")
                for start in range(0, buffer["size"], 100_000):
                    self.encoder.validate_records(buffer["records"][start:start + 100_000])
        self.archive.load_state_dict(state["archive"],
            root=self.archive.root if self._archive_dir_explicit else None)
        for player, network in enumerate(self.networks):
            network.load_state_dict(state["networks"][player], strict=True)
            if any(not torch.isfinite(p).all() for p in network.parameters()):
                raise ValueError("Saved network contains non-finite weights")
            for actor, buffer in enumerate(self.advantage_buffers[player]):
                buffer.load_state_dict(state["buffers"][player][actor])
        for actor in range(shards):
            self.actor_numpy_rngs[actor].set_state(state["actor_numpy_rngs"][actor])
            self.actor_torch_rngs[actor].set_state(state["actor_torch_rngs"][actor].cpu())
        self._model_rng = state["model_rng"].cpu().clone()
        for name in counters:
            setattr(self, name, state[name])
        self._caches = [OrderedDict(), OrderedDict()]
        self._inside_iteration = False

    def save_checkpoint(self, path):
        atomic_torch_save(path, self.state_dict())
        return Path(path)

    def load_checkpoint(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.load_state_dict(state["solver"] if "solver" in state else state)

    def policy(self, checkpoint=None):
        self._require_boundary()
        if isinstance(checkpoint, (str, Path)):
            path = Path(checkpoint)
        else:
            path = self.archive.checkpoint(checkpoint=checkpoint)
        return load_archive_policy(path, game=self.game, verify=True)

    def fidelity_metadata(self):
        parameters = sum(p.numel() for p in self.networks[0].parameters())
        return dict(author_commit=AUTHOR_COMMIT, pokerrl_commit=POKERRL_COMMIT,
            game=serialisable_game_definition(), encoder=self.encoder.metadata(),
            source_game="PokerRL Flop5Holdem; five-card board and different betting rules",
            adaptation="Author learner transferred to thesis three-card fixed-limit FHP",
            logical_shards=self.config["logical_shards"], physical_execution="sequential logical actors; central CPU fitting",
            traversals_per_player_iteration=self.config["logical_shards"] * self.config["num_traversals"],
            effective_batch_size=self.config["logical_shards"] * self.config["batch_size"],
            replay_capacity_per_player=self.config["logical_shards"] * self.config["memory_capacity"],
            maximum_replay_bytes=2 * self.config["logical_shards"] * self.config["memory_capacity"] * CompactAdvantageReplay.bytes_per_record,
            network_parameters=parameters, archive_bytes_per_outer_iteration=2 * parameters * 4,
            reward_scale=REWARD_SCALE, advantage_initialization="fresh random network and Adam per player fit",
            replay="Separate author reservoirs; last accepted iteration denominator preserved",
            gradient_aggregation="Mean contributing actor gradients, then clip once and apply Adam",
            history="All post-fit float32 networks; one-based linear mixture, sampled once per player per hand",
            rng=f"{self.config['logical_shards']} independent actor NumPy/Torch streams shared across each actor's two players; separate central initialization stream",
            checkpoint="Complete outer boundary only; no in-progress optimizer; first boundary after scheduled time",
            policy_cost="Sampled play loads selected networks; no exhaustive FHP information-set enumeration")
