"""Experiment 3: change only the SD-CFR player-information representation."""
import numpy as np

from .fhp_features import DENOMINATORS, FEATURE_SIZE, FHPFeatureEncoder
from .game import load_fhp_game
from .sd_cfr_optimised import PackedAdvantageReservoirBuffer, OptimisedSingleDeepCFRSolver


class StructuredAdvantageReservoirBuffer(PackedAdvantageReservoirBuffer):
    """Lossless two-bit integer numerators; fractions reconstructed in float32.

    The 183 features occupy 46 bytes per row, not 732 float32 bytes. Replay
    insertion, replacement, sample order and RNG consumption are unchanged.
    This is exact encoding of the v1 finite alphabet, NOT lossy quantisation.
    """
    bits_per_feature = 2
    feature_encoding = "fhp_v1_two_bit_numerators_little"

    def __init__(self, capacity, *, info_state_size, num_actions):
        if info_state_size != FEATURE_SIZE:
            raise ValueError("Structured replay requires 183 features")
        super().__init__(capacity, info_state_size=info_state_size, num_actions=num_actions)

    def _pack(self, features):
        values = np.asarray(features, dtype=np.float32)
        if values.ndim not in (1, 2) or values.shape[-1] != FEATURE_SIZE:
            raise ValueError("Structured replay input shape mismatch")
        scaled = np.rint(values * DENOMINATORS)
        if (not np.isfinite(values).all() or np.any(scaled < 0) or np.any(scaled > DENOMINATORS)
                or not np.array_equal(scaled / DENOMINATORS, values)):
            raise ValueError("Features are outside the exact structured v1 alphabet")
        numerators = scaled.astype(np.uint8)
        encoded = np.zeros((*values.shape[:-1], (FEATURE_SIZE + 3) // 4), dtype=np.uint8)
        # Four vectorised lanes, not a Python loop over rows or features.
        # Avoid materialising two separate bits for every feature.
        for lane in range(4):
            part = numerators[..., lane::4]
            encoded[..., :part.shape[-1]] |= part << (2 * lane)
        return encoded

    def _unpack(self, features):
        numerators = (np.asarray(features)[..., None] >> np.asarray([0, 2, 4, 6], dtype=np.uint8)) & 3
        numerators = numerators.reshape(*numerators.shape[:-2], numerators.shape[-2] * 4)[..., :FEATURE_SIZE]
        return numerators.astype(np.float32) / DENOMINATORS


class StructuredSingleDeepCFRSolver(OptimisedSingleDeepCFRSolver):
    packed_buffer_class = StructuredAdvantageReservoirBuffer

    def __init__(self, game=None, *, metadata=None, feature_encoder_id=None, **kwargs):
        game = load_fhp_game() if game is None else game
        if str(game) != str(load_fhp_game()):
            raise ValueError("The structured encoder is specific to the frozen FHP game")
        if feature_encoder_id is None:
            self.feature_encoder = FHPFeatureEncoder()
        else:
            from .rich_ae import ENCODER_ID, make_encoder
            from .sd_cfr_rich_ae import RichAEAdvantageReservoirBuffer
            if feature_encoder_id != ENCODER_ID:
                raise ValueError("Unsupported structured training encoder")
            self.feature_encoder = make_encoder()
            self.packed_buffer_class = RichAEAdvantageReservoirBuffer
        super().__init__(game, metadata={**dict(metadata or {}),
                                       "feature_encoder": self.feature_encoder.metadata()}, **kwargs)
        if feature_encoder_id is not None:
            # Actor replicas and resumed learners must reconstruct the same input.
            self.archive.metadata["solver_config"]["feature_encoder_id"] = feature_encoder_id
        self.archive.metadata["execution_optimisations"].update(
            packed_binary_replay=False,
            packed_structured_replay=isinstance(self._advantage_memories[0], StructuredAdvantageReservoirBuffer))

    def _information_state(self, state, player):
        return self.feature_encoder.information_state(state, player)
