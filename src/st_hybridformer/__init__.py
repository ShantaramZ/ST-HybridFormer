"""Public API for ST-HybridFormer."""

from .config import ModelConfig
from .inference import predict_probabilities
from .model import STHybridFormer
from .preprocessing import fuse_dual_gain, validate_sensor_array, window_signals
from .voting import causal_prefix_mean, causal_vote

__all__ = [
    "ModelConfig",
    "STHybridFormer",
    "causal_prefix_mean",
    "causal_vote",
    "fuse_dual_gain",
    "predict_probabilities",
    "validate_sensor_array",
    "window_signals",
]

__version__ = "0.1.0"
