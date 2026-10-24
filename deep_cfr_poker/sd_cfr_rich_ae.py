"""Losslessly store v1's two-bit prefix and the rich AE float32 suffix."""
import numpy as np
from .replay import CompactAdvantageReservoirBuffer
from .sd_cfr_optimised import PackedAdvantageReservoirBuffer
from .sd_cfr_structured import StructuredAdvantageReservoirBuffer

class RichAEAdvantageReservoirBuffer(PackedAdvantageReservoirBuffer):
    feature_encoding = "fhp_ae_prefix_2bit_suffix_float32_le_v1"

    def __init__(self, capacity, *, info_state_size, num_actions):
        if info_state_size != 231:
            raise ValueError("Rich AE replay requires 231 features")
        self.feature_count = info_state_size
        self.prefix = StructuredAdvantageReservoirBuffer(1, info_state_size=183, num_actions=num_actions)
        # 46 prefix bytes + 48 float32 values: 238 bytes, with no quantisation.
        CompactAdvantageReservoirBuffer.__init__(self, capacity, info_state_size=238, num_actions=num_actions)

    def _pack(self, features):
        values = np.asarray(features, dtype=np.float32)
        if values.ndim not in (1, 2) or values.shape[-1] != 231 or not np.isfinite(values).all():
            raise ValueError("Invalid rich AE replay features")
        prefix = self.prefix._pack(values[..., :183])
        suffix = np.ascontiguousarray(values[..., 183:], dtype="<f4").view(np.uint8)
        return np.concatenate((prefix, suffix), axis=-1)

    def _unpack(self, features):
        values = np.asarray(features)
        if values.dtype != np.uint8 or values.shape[-1] != 238:
            raise ValueError("Invalid rich AE replay bytes")
        prefix = self.prefix._unpack(values[..., :46])
        suffix = np.ascontiguousarray(values[..., 46:]).view("<f4")
        return np.concatenate((prefix, suffix), axis=-1).astype(np.float32, copy=False)
