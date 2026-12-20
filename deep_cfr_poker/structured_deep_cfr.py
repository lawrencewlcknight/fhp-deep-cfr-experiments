"""Conventional Deep CFR with SD-CFR Experiment 6's representation/execution.

Keep the central average-policy learner and its observations. The shared
parallel engine supplies phase seeding, ordered merging and actor lifecycle;
workers emit every advantage AND strategy observation without local sampling.
"""
import time

import numpy as np
import torch

from .fhp_features import FHPFeatureEncoder
from .game import load_fhp_game
from .replay import StrategyMemory
from .sd_cfr_structured import StructuredAdvantageReservoirBuffer
from .sd_cfr_parallel import (
    _ParallelSDCFR, _PhaseInferenceCache, _TraversalRows, _FlatWeights,
    isolated_rng, phase_seed,
)
from .solver import DeepCFRSolver


class StructuredStrategyReservoirBuffer(StructuredAdvantageReservoirBuffer):
    """The same lossless feature codec, with float32 average-strategy targets."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._record_type = StrategyMemory
        self._target_attr = "strategy_action_probs"


class StructuredDeepCFRSolver(DeepCFRSolver):
    def __init__(self, game=None, **kwargs):
        game = load_fhp_game() if game is None else game
        if str(game) != str(load_fhp_game()):
            raise ValueError("Structured Deep CFR requires the canonical FHP game")
        self.feature_encoder = FHPFeatureEncoder()
        self.learner_config = dict(kwargs)
        super().__init__(game, **kwargs)
        if (self._uses_shared_advantage_trunk or self._reinitialize_advantage_networks
                or self._replay_buffer_type != "compact"
                or not self._collect_strategy_replay or self._policy_training_mode == "disabled"):
            raise ValueError("Structured Deep CFR requires warm-start independent networks, compact replay and policy fitting")
        self._eager_advantages = self._advantage_networks
        self._scripted_advantages = [torch.jit.script(net) for net in self._eager_advantages]
        for eager, scripted in zip(self._eager_advantages, self._scripted_advantages):
            left, right = eager.state_dict(), scripted.state_dict()
            if left.keys() != right.keys() or any(left[k].data_ptr() != right[k].data_ptr() for k in left):
                raise RuntimeError("Scripted inference must share live learner weights")

    def _information_state(self, state, player):
        return self.feature_encoder.information_state(state, player)

    def _make_advantage_buffer(self, capacity, buffer_type, **kwargs):
        if buffer_type != "compact":
            raise ValueError("Structured Deep CFR requires compact replay")
        return StructuredAdvantageReservoirBuffer(capacity, **kwargs)

    def _make_strategy_buffer(self, capacity, buffer_type, **kwargs):
        if buffer_type != "compact":
            raise ValueError("Structured Deep CFR requires compact replay")
        return StructuredStrategyReservoirBuffer(capacity, **kwargs)

    def _collect_traversals_for_player(self, player):
        if self._advantage_networks is not self._eager_advantages:
            raise RuntimeError("Advantage network replacement invalidated compiled inference")
        self._advantage_networks = self._scripted_advantages
        try:
            super()._collect_traversals_for_player(player)
        finally:
            self._advantage_networks = self._eager_advantages

    def extract_full_model(self, *args, **kwargs):
        result = super().extract_full_model(*args, **kwargs)
        result["feature_encoder"] = self.feature_encoder.metadata()
        return result

    def load_full_model(self, ckpt_or_path, **kwargs):
        from os import PathLike
        payload = (torch.load(ckpt_or_path, map_location="cpu", weights_only=False)
                   if isinstance(ckpt_or_path, (str, PathLike)) else ckpt_or_path)
        if payload.get("feature_encoder") != self.feature_encoder.metadata():
            raise ValueError("Checkpoint feature encoder mismatch")
        return super().load_full_model(payload, **kwargs)


class _TraversalSolver(_PhaseInferenceCache, StructuredDeepCFRSolver):
    pass


class DeepCFRTraversalWorker:
    """Inference-only replicas, keeping both kinds of training observation."""
    def __init__(self, *, structured, solver_kwargs, worker_index, run_seed,
                 chunk_rows=4096, max_rows=1_000_000, configure_actor_threads=False,
                 inference_cache_entries=4096):
        if not structured or chunk_rows < 1 or max_rows < 1:
            raise ValueError("Expected structured inputs and positive row limits")
        if configure_actor_threads:
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        self.worker_index, self.run_seed = int(worker_index), int(run_seed)
        with isolated_rng(phase_seed(run_seed, 0, 0, worker_index)):
            self.solver = _TraversalSolver(inference_cache_entries=inference_cache_entries,
                                          **{**solver_kwargs, "memory_capacity": 1})
        self._weight_transport = _FlatWeights(self.solver._eager_advantages)
        self.collectors = [_TraversalRows(codec, chunk_rows=chunk_rows, max_rows=max_rows)
                           for codec in self.solver.advantage_buffers]
        self.strategy_collector = _TraversalRows(self.solver.strategy_buffer,
                                                chunk_rows=chunk_rows, max_rows=max_rows)
        self.solver._advantage_memories = self.collectors
        self.solver._strategy_memories = self.strategy_collector

    def ping(self):
        return dict(worker=self.worker_index, torch_threads=torch.get_num_threads())

    def collect(self, n, player, weights, iteration):
        if int(n) != n or n < 1 or player not in (0, 1) or iteration < 1:
            raise ValueError("Invalid collection phase")
        collectors = [*self.collectors, self.strategy_collector]
        for collector in collectors:
            collector.clear()
        self._weight_transport.load(weights)
        solver = self.solver
        solver._iteration, solver._num_traversals, solver._nodes_touched = int(iteration), int(n), 0
        started = time.perf_counter()
        try:
            with isolated_rng(phase_seed(self.run_seed, iteration, player, self.worker_index)):
                solver._collect_traversals_for_player(player)
            advantage, strategy = self.collectors[player], self.strategy_collector
            advantage.flush()
            strategy.flush()
            if self.collectors[1 - player].count:
                raise RuntimeError("Unexpected non-traverser advantage observations")
            return dict(worker=self.worker_index, player=player, iteration=iteration,
                        traversals=int(n), nodes_touched=solver._nodes_touched,
                        rows=advantage.count, chunks=list(advantage.chunks),
                        strategy_rows=strategy.count, strategy_chunks=list(strategy.chunks),
                        feature_encoding=advantage.codec.feature_encoding,
                        inference_cache_hits=solver.inference_cache_hits,
                        inference_cache_misses=solver.inference_cache_misses,
                        collection_seconds=time.perf_counter() - started)
        finally:
            for collector in collectors:
                collector.clear()


class ParallelStructuredDeepCFRSolver(_ParallelSDCFR, StructuredDeepCFRSolver):
    _structured_workers = True
    worker_class = DeepCFRTraversalWorker

    def _parallel_solver_kwargs(self):
        return dict(self.learner_config)

    def _set_parallel_metadata(self, metadata):
        self.parallel_metadata = {**metadata,
                                  "buffer_merge_order_per_worker": ["advantage", "strategy"],
                                  "collect_strategy_replay": True}

    def extract_full_model(self, *args, **kwargs):
        result = super().extract_full_model(*args, **kwargs)
        result["parallel_execution"] = dict(self.parallel_metadata)
        return result

    def load_full_model(self, ckpt_or_path, **kwargs):
        from os import PathLike
        payload = (torch.load(ckpt_or_path, map_location="cpu", weights_only=False)
                   if isinstance(ckpt_or_path, (str, PathLike)) else ckpt_or_path)
        if payload.get("parallel_execution") != self.parallel_metadata:
            raise ValueError("Checkpoint parallel execution mismatch")
        return super().load_full_model(payload, **kwargs)

    @property
    def execution_backend(self):
        return "ray_parallel_deep_cfr" if self._parallel_backend == "ray" else "serial_worker_reference_deep_cfr"

    def _validate_result(self, row, **kwargs):
        super()._validate_result(row, **kwargs)
        # Both buffers use the identical codec/action dimension. Validate ALL
        # actors' two payloads before mutating any central replay reservoir.
        super()._validate_result({**row, "rows": row["strategy_rows"],
                                  "chunks": row["strategy_chunks"]}, **kwargs)
        for batch in row["strategy_chunks"]:
            probs = batch["targets"]
            if np.any(probs < 0) or not np.allclose(probs.sum(axis=1), 1, rtol=0, atol=1e-6):
                raise RuntimeError("Invalid average-strategy probability targets")

    def _merge_result(self, row, *, player):
        # Stable central RNG order: worker, advantage rows, strategy rows.
        super()._merge_result(row, player=player)
        for batch in row["strategy_chunks"]:
            self.strategy_buffer.add_packed_batch(batch, feature_encoding=row["feature_encoding"])
