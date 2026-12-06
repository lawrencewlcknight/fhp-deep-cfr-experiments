"""Lossless replay and append-only linear SD-CFR history for the FHP transfer.

Reservoir acceptance and iteration weighting follow Eric Steinberger's
Deep-CFR (2e664eb), MIT licensed; see THIRD_PARTY_NOTICES.md. Physical storage
is new: compact observable records and immutable float32 history chunks.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch


ARCHIVE_FORMAT = "steinberger_fhp_linear_archive_v1"
REPLAY_FORMAT = "steinberger_fhp_compact_replay_v1"
AUTHOR_COMMIT = "2e664ebbe5bf3c8f8ab56057205cbe4c2c7baeb5"
POKERRL_COMMIT = "e02ea667061b96912e424231da071b6f20a262f7"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_torch_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class ReplayBatch(NamedTuple):
    records: np.ndarray
    targets: torch.Tensor
    loss_weights: torch.Tensor


class CompactAdvantageReplay:
    """24 bytes per arrival: uint64 observable record, 3 regrets, iteration.

    Arrays grow lazily. Saving borrows occupied views instead of copying the
    complete reservoir. Save only while training is stopped at a safe boundary.
    The supplied NumPy RandomState belongs to the logical actor, whose two
    player reservoirs share its traversal/acceptance stream as in the source.
    """
    bytes_per_record = 24

    def __init__(self, capacity=2_000_000, rng=None):
        if isinstance(capacity, bool) or int(capacity) != capacity or capacity < 1:
            raise ValueError("Replay capacity must be a positive integer")
        self.capacity = int(capacity)
        self.rng = np.random.RandomState() if rng is None else rng
        self.size = self.n_entries_seen = self._allocated = 0
        self.last_accepted_iteration = None
        self.records = np.empty(0, dtype=np.uint64)
        self.targets = np.empty((0, 3), dtype=np.float32)
        self.iterations = np.empty(0, dtype=np.float32)

    def __len__(self):
        return self.size

    def _grow(self):
        count = min(self.capacity, max(1024, 2 * self._allocated))
        for name, shape, dtype in (("records", (count,), np.uint64),
                                   ("targets", (count, 3), np.float32),
                                   ("iterations", (count,), np.float32)):
            value = np.empty(shape, dtype=dtype)
            value[:self.size] = getattr(self, name)[:self.size]
            setattr(self, name, value)
        self._allocated = count

    def add(self, record, target, iteration):
        if (isinstance(iteration, bool) or int(iteration) != iteration or
                not 1 <= iteration <= 2**24):
            raise ValueError("Replay iteration must be an exactly represented positive float32 integer")
        if self.last_accepted_iteration is not None and iteration < self.last_accepted_iteration:
            raise ValueError("Replay iteration labels must arrive monotonically")
        if not isinstance(record, (int, np.integer)) or not 0 <= int(record) < 2**64:
            raise ValueError("Observable record must fit uint64")
        target = np.asarray(target, dtype=np.float32)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Regret targets must be three finite float32 entries")
        index = None
        if self.size < self.capacity:
            if self.size == self._allocated:
                self._grow()
            index = self.size
            self.size += 1
        elif self.rng.random_sample() < self.capacity / float(self.n_entries_seen):
            # Preserve the source denominator, which excludes the current arrival.
            index = int(self.rng.randint(self.capacity))
        if index is not None:
            self.records[index] = np.uint64(record)
            self.targets[index] = target
            self.iterations[index] = iteration
            self.last_accepted_iteration = int(iteration)
        self.n_entries_seen += 1
        return index is not None

    def sample(self, batch_size, generator, device="cpu"):
        if self.size == 0 or int(batch_size) != batch_size or batch_size < 1:
            raise ValueError("Sampling requires a positive batch and nonempty reservoir")
        indices = torch.randint(self.size, (int(batch_size),), generator=generator).numpy()
        return ReplayBatch(self.records[indices],
            torch.as_tensor(self.targets[indices], device=device),
            torch.as_tensor(self.iterations[indices] / np.float32(self.last_accepted_iteration), device=device))

    def state_dict(self):
        return dict(format=REPLAY_FORMAT, capacity=self.capacity, size=self.size,
                    n_entries_seen=self.n_entries_seen,
                    last_accepted_iteration=self.last_accepted_iteration,
                    records=self.records[:self.size], targets=self.targets[:self.size],
                    iterations=self.iterations[:self.size])

    def load_state_dict(self, state):
        if state.get("format") != REPLAY_FORMAT or state.get("capacity") != self.capacity:
            raise ValueError("Replay format/capacity differs from checkpoint")
        size, seen = state.get("size"), state.get("n_entries_seen")
        if (not isinstance(size, (int, np.integer)) or not isinstance(seen, (int, np.integer))
                or seen < 0 or size != min(seen, self.capacity)):
            raise ValueError("Invalid replay stream counters")
        for name, shape, dtype in (("records", (size,), np.dtype(np.uint64)),
                                  ("targets", (size, 3), np.dtype(np.float32)),
                                  ("iterations", (size,), np.dtype(np.float32))):
            value = state.get(name)
            if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
                raise ValueError(f"Invalid replay {name} shape/dtype")
            if name != "records" and not np.isfinite(value).all():
                raise ValueError(f"Non-finite replay {name}")
        last = state.get("last_accepted_iteration")
        if size:
            labels = state["iterations"]
            if (not isinstance(last, (int, np.integer)) or not 1 <= last <= 2**24
                    or np.any(labels < 1) or np.any(labels != np.floor(labels))
                    or float(labels.max()) != float(last)):
                raise ValueError("Replay iteration denominator disagrees with stored labels")
        elif last is not None:
            raise ValueError("An empty reservoir has no accepted iteration")
        # Copies are bounded compact arrays, never expanded dense observations.
        self.records = state["records"].copy()
        self.targets = state["targets"].copy()
        self.iterations = state["iterations"].copy()
        self.size, self.n_entries_seen, self._allocated = int(size), int(seen), int(size)
        self.last_accepted_iteration = None if last is None else int(last)


class LinearHistoryArchive:
    """Every float32 network stored once; snapshots refer to immutable prefixes."""
    def __init__(self, root, network, *, encoder_metadata, config, seed, chunk_iterations=128):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunk_iterations = int(chunk_iterations)
        if self.chunk_iterations < 1:
            raise ValueError("Positive archive chunk size required")
        state = network.state_dict()
        if any(value.dtype != torch.float32 for value in state.values()):
            raise ValueError("Historical networks must retain float32 precision")
        self.layout = [dict(key=key, shape=list(value.shape), size=value.numel())
                       for key, value in state.items()]
        self.contract = dict(format=ARCHIVE_FORMAT, weighting="linear_one_based",
            layout=self.layout, encoder=encoder_metadata, config=dict(config), seed=int(seed),
            author_commit=AUTHOR_COMMIT, pokerrl_commit=POKERRL_COMMIT)
        self.count = 0
        self.chunks, self.pending, self.partial = [], [], []

    def capture(self, network, player, iteration):
        if player != len(self.partial) or iteration != self.count + 1:
            raise ValueError("Archive capture must follow contiguous player-pair updates")
        state = network.state_dict()
        if list(state) != [row["key"] for row in self.layout]:
            raise ValueError("Historical network layout changed")
        arrays = []
        for row in self.layout:
            tensor = state[row["key"]]
            if list(tensor.shape) != row["shape"] or tensor.dtype != torch.float32:
                raise ValueError("Historical network shape/precision changed")
            arrays.append(tensor.detach().cpu().numpy().reshape(-1))
        flat = np.concatenate(arrays)
        if not np.isfinite(flat).all():
            raise FloatingPointError("Refusing to retain a non-finite historical network")
        self.partial.append(flat)
        if len(self.partial) == 2:
            self.pending.append(np.stack(self.partial))
            self.partial = []
            self.count += 1
            if len(self.pending) >= self.chunk_iterations:
                self.flush()

    def flush(self):
        if self.partial:
            raise RuntimeError("Archive persistence requires a complete player pair")
        if not self.pending:
            return
        first = self.count - len(self.pending) + 1
        array = np.stack(self.pending)
        content = hashlib.sha256(array.tobytes()).hexdigest()[:20]
        path = self.root / f"chunk_{first:08d}_{self.count:08d}_{content}.npy"
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.save(stream, array, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        else:
            existing = np.load(path, mmap_mode="r", allow_pickle=False)
            if existing.shape != array.shape or existing.dtype != array.dtype or not np.array_equal(existing, array):
                raise ValueError("Immutable archive chunk name/content conflict")
        self.chunks.append(dict(path=path.name, first_iteration=first,
                                last_iteration=self.count, sha256=sha256(path),
                                size_bytes=path.stat().st_size))
        self.pending.clear()

    def manifest(self, checkpoint=None):
        self.flush()
        count = self.count if checkpoint is None else int(checkpoint)
        if not 0 <= count <= self.count:
            raise ValueError("Requested history prefix is not retained")
        return {**self.contract, "completed_iterations": count,
                "chunks": [dict(c) for c in self.chunks if c["first_iteration"] <= count]}

    def checkpoint(self, path=None, *, checkpoint=None):
        manifest = self.manifest(checkpoint)
        if manifest["completed_iterations"] < 1:
            raise ValueError("No trained policy exists before the first iteration")
        path = Path(path) if path is not None else self.root / f"policy_{manifest['completed_iterations']:08d}.json"
        manifest["archive_root"] = os.path.relpath(self.root, path.resolve().parent)
        atomic_json(path, manifest)
        return path

    def state_dict(self):
        return {"root": str(self.root), "chunk_iterations": self.chunk_iterations,
                "manifest": self.manifest()}

    def load_state_dict(self, state, *, root=None):
        manifest = state["manifest"]
        if any(manifest.get(key) != value for key, value in self.contract.items()):
            raise ValueError("Archive scientific contract differs from checkpoint")
        if int(state["chunk_iterations"]) != self.chunk_iterations:
            raise ValueError("Archive chunk size differs from checkpoint")
        candidate_root = Path(state["root"] if root is None else root).resolve()
        _validate_chunks(candidate_root, manifest, verify=True, allow_empty=True)
        # Ignore unreferenced later chunks left by a run interrupted since the
        # last full checkpoint. Content-addressed names prevent future collision.
        self.root, self.count = candidate_root, int(manifest["completed_iterations"])
        self.chunks = [dict(c) for c in manifest["chunks"]]
        self.pending, self.partial = [], []


def _validate_chunks(root, manifest, *, verify, allow_empty=False):
    count = manifest.get("completed_iterations")
    if (not isinstance(count, int) or count < (0 if allow_empty else 1)
            or manifest.get("format") != ARCHIVE_FORMAT
            or manifest.get("weighting") != "linear_one_based"):
        raise ValueError("Invalid linear historical-policy manifest")
    width = sum(row["size"] for row in manifest["layout"])
    expected = 1
    for chunk in manifest["chunks"]:
        path = root / chunk["path"]
        if path.resolve().parent != root.resolve() or chunk["first_iteration"] != expected:
            raise ValueError("Archive chunks are not an adjacent contiguous prefix")
        last = chunk["last_iteration"]
        if last < expected or expected > count:
            raise ValueError("Archive chunk is outside its declared prefix")
        if path.stat().st_size != chunk["size_bytes"] or (verify and sha256(path) != chunk["sha256"]):
            raise ValueError("Archive chunk integrity mismatch")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.dtype != np.float32 or array.shape != (last - expected + 1, 2, width):
            raise ValueError("Archive chunk shape/precision mismatch")
        expected = last + 1
    if expected <= count or (count == 0 and manifest["chunks"]):
        raise ValueError("Incomplete archive prefix")


class LinearArchiveReader:
    def __init__(self, manifest_path, *, verify=True, max_open_chunks=4):
        self.path = Path(manifest_path).resolve()
        self.manifest = json.loads(self.path.read_text())
        self.root = (self.path.parent / self.manifest["archive_root"]).resolve()
        _validate_chunks(self.root, self.manifest, verify=verify)
        self.count = int(self.manifest["completed_iterations"])
        self.layout = self.manifest["layout"]
        self._maps = OrderedDict()
        self.max_open_chunks = int(max_open_chunks)
        if self.max_open_chunks < 1:
            raise ValueError("Positive archive cache size required")

    def weights(self, player, iteration):
        if player not in (0, 1) or not 1 <= iteration <= self.count:
            raise ValueError("Historical network selection outside retained prefix")
        for index, chunk in enumerate(self.manifest["chunks"]):
            if chunk["first_iteration"] <= iteration <= chunk["last_iteration"]:
                if index not in self._maps:
                    self._maps[index] = np.load(self.root / chunk["path"], mmap_mode="r", allow_pickle=False)
                self._maps.move_to_end(index)
                while len(self._maps) > self.max_open_chunks:
                    self._maps.popitem(last=False)
                flat = self._maps[index][iteration - chunk["first_iteration"], player]
                result, offset = {}, 0
                for row in self.layout:
                    stop = offset + row["size"]
                    result[row["key"]] = torch.from_numpy(flat[offset:stop].copy()).reshape(row["shape"])
                    offset = stop
                return result
        raise ValueError("Historical network missing from archive")


def sample_linear_iteration(rng, count):
    """Draw index t with probability t / (T(T+1)/2), without an O(T) array."""
    if count < 1:
        raise ValueError("A historical draw requires at least one network")
    ticket = int(rng.integers(count * (count + 1) // 2))
    # Integer arithmetic avoids rounding a very large triangular boundary.
    return (math.isqrt(1 + 8 * ticket) - 1) // 2 + 1


class SteinbergerFHPSampledPolicy:
    """Linear historical mixture; begin_episode is called once per hand."""
    def __init__(self, manifest_path, *, seed=None, game=None, verify=True):
        from .game import load_fhp_game, serialisable_game_definition
        from .steinberger_fhp_core import SteinbergerFHPValueNet
        from .steinberger_fhp_features import SteinbergerFHPEncoder
        self.game = game or load_fhp_game()
        expected = serialisable_game_definition()["parameters"]
        if any(str(self.game.get_parameters().get(k)) != str(v) for k, v in expected.items()):
            raise ValueError("Policy requires the frozen thesis FHP game")
        self.reader = LinearArchiveReader(manifest_path, verify=verify)
        self.encoder = SteinbergerFHPEncoder()
        if self.reader.manifest["encoder"] != self.encoder.metadata():
            raise ValueError("Historical policy feature contract differs")
        config = self.reader.manifest["config"]
        with torch.random.fork_rng(devices=[]):
            self.networks = [SteinbergerFHPValueNet(self.encoder,
                card_width=config["card_width"], width=config["network_width"]).eval() for _ in range(2)]
        self.rng = np.random.default_rng(seed)
        self.selected_iterations = {}
        self._loaded_iterations = {}

    def begin_episode(self, *, seed=None):
        rng = self.rng if seed is None else np.random.default_rng(seed)
        self.selected_iterations = {}
        # Preserve both independent historical draws even when this policy is
        # assigned only one seat. Loading is deferred until that seat acts.
        for player in range(2):
            self.selected_iterations[player] = sample_linear_iteration(rng, self.reader.count)

    def action_probabilities(self, state, player_id=None):
        from .steinberger_fhp_core import regret_matching
        if not self.selected_iterations:
            raise RuntimeError("Call begin_episode once before each hand")
        player = state.current_player() if player_id is None else int(player_id)
        if state.is_terminal() or state.is_chance_node():
            return {}
        if player != state.current_player():
            raise ValueError("Only the acting player's observable policy can be queried")
        iteration = self.selected_iterations[player]
        if self._loaded_iterations.get(player) != iteration:
            self.networks[player].load_state_dict(self.reader.weights(player, iteration), strict=True)
            self._loaded_iterations[player] = iteration
        record = self.encoder.encode(state)
        features, masks = self.encoder.encode_batch(np.asarray([record], dtype=np.uint64))
        with torch.no_grad():
            values = self.networks[player](features, masks)
            if not torch.isfinite(values).all():
                raise FloatingPointError("Non-finite historical-policy predictions")
            probabilities = regret_matching(values, masks)[0].cpu().numpy()
        return {int(a): float(probabilities[a]) for a in state.legal_actions()}


def load_archive_policy(manifest_path, *, seed=None, game=None, verify=True):
    return SteinbergerFHPSampledPolicy(manifest_path, seed=seed, game=game, verify=verify)
