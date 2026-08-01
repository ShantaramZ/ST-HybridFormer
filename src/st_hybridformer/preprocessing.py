"""Array-level preprocessing without dataset or split assumptions."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _finite_float_array(values: ArrayLike, name: str) -> NDArray[np.float32]:
    array = np.asarray(values)
    if array.ndim == 0:
        raise ValueError(f"{name} must have at least one dimension")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values")
    converted = np.asarray(array, dtype=np.float32)
    if not np.isfinite(converted).all():
        raise ValueError(f"{name} must contain only finite values")
    return converted


def validate_sensor_array(
    signals: ArrayLike,
    *,
    channels: int | None = None,
    name: str = "signals",
) -> NDArray[np.float32]:
    """Return a finite `(channels, samples)` float32 array."""

    array = _finite_float_array(signals, name)
    if array.ndim == 1:
        array = array[np.newaxis, :]
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape (channels, samples)")
    if array.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one channel")
    if array.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one sample")
    if channels is not None and array.shape[0] != channels:
        raise ValueError(f"{name} must contain exactly {channels} channels")
    return np.ascontiguousarray(array)


def fuse_dual_gain(
    high_gain_output: ArrayLike,
    low_gain_output: ArrayLike,
    *,
    high_gain: float = 20.0,
    low_gain: float = 2.0,
    switch_threshold: float = 0.45,
    already_switched: bool = False,
) -> tuple[NDArray[np.float32], bool]:
    """Apply nominal inverse gains and switch permanently at the threshold.

    The returned Boolean is the state to pass as ``already_switched`` when a
    recording is processed in consecutive chunks.
    """

    high_output = _finite_float_array(high_gain_output, "high_gain_output")
    low_output = _finite_float_array(low_gain_output, "low_gain_output")
    if high_output.ndim != 1 or low_output.ndim != 1:
        raise ValueError("dual-gain inputs must be one-dimensional recordings")
    if high_output.size == 0:
        raise ValueError("dual-gain inputs must contain at least one sample")
    if high_output.shape != low_output.shape:
        raise ValueError("dual-gain inputs must have identical shapes")
    for name, value in (
        ("high_gain", high_gain),
        ("low_gain", low_gain),
        ("switch_threshold", switch_threshold),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not isinstance(already_switched, (bool, np.bool_)):
        raise TypeError("already_switched must be Boolean")

    high_input = high_output / np.float32(high_gain)
    low_input = low_output / np.float32(low_gain)
    if already_switched:
        return low_input.astype(np.float32, copy=False), True

    crossings = np.flatnonzero(high_input > switch_threshold)
    if crossings.size == 0:
        return high_input.astype(np.float32, copy=False), False

    switch_index = int(crossings[0])
    fused = high_input.copy()
    fused[switch_index:] = low_input[switch_index:]
    return fused.astype(np.float32, copy=False), True


def window_signals(
    signals: ArrayLike,
    *,
    window_size: int = 2_048,
    hop_size: int | None = None,
) -> NDArray[np.float32]:
    """Extract complete windows as `(windows, channels, window_size)`."""

    array = validate_sensor_array(signals)
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    hop = window_size if hop_size is None else hop_size
    if hop <= 0:
        raise ValueError("hop_size must be positive")
    if array.shape[1] < window_size:
        raise ValueError("signals are shorter than one complete window")

    starts = range(0, array.shape[1] - window_size + 1, hop)
    windows = [array[:, start : start + window_size] for start in starts]
    return np.ascontiguousarray(np.stack(windows, axis=0))
