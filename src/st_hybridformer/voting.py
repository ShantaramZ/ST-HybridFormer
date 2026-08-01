"""Causal, boundary-aware smoothing for ordered class scores."""

from collections import deque
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validate_inputs(
    scores: ArrayLike,
    segment_ids: Sequence[object],
    sample_indices: ArrayLike,
    window: int,
    index_step: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    score_array = np.asarray(scores, dtype=np.float64)
    if (
        score_array.ndim != 2
        or score_array.shape[0] == 0
        or score_array.shape[1] == 0
    ):
        raise ValueError("scores must have shape (samples, classes) and be nonempty")
    if not np.isfinite(score_array).all():
        raise ValueError("scores must contain only finite values")
    if len(segment_ids) != score_array.shape[0]:
        raise ValueError("segment_ids length must match scores")
    indices = np.asarray(sample_indices)
    if indices.ndim != 1 or len(indices) != score_array.shape[0]:
        raise ValueError("sample_indices length must match scores")
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("sample_indices must contain integers")
    if window <= 0:
        raise ValueError("window must be positive")
    if index_step <= 0:
        raise ValueError("index_step must be positive")
    return score_array, indices.astype(np.int64, copy=False)


def causal_prefix_mean(
    scores: ArrayLike,
    *,
    segment_ids: Sequence[object],
    sample_indices: ArrayLike,
    window: int = 20,
    index_step: int = 1_024,
) -> NDArray[np.float64]:
    """Average up to `window` current-and-past scores within each sequence."""

    score_array, indices = _validate_inputs(
        scores, segment_ids, sample_indices, window, index_step
    )
    smoothed = np.empty_like(score_array)
    history: deque[NDArray[np.float64]] = deque(maxlen=window)
    previous_segment: object | None = None
    previous_index: int | None = None

    for position, (score, segment, index) in enumerate(
        zip(score_array, segment_ids, indices, strict=True)
    ):
        contiguous = (
            position > 0
            and segment == previous_segment
            and previous_index is not None
            and int(index) == previous_index + index_step
        )
        if not contiguous:
            history.clear()
        history.append(score)
        smoothed[position] = np.mean(history, axis=0)
        previous_segment = segment
        previous_index = int(index)

    return smoothed


def causal_vote(
    scores: ArrayLike,
    *,
    segment_ids: Sequence[object],
    sample_indices: ArrayLike,
    window: int = 20,
    index_step: int = 1_024,
) -> NDArray[np.int64]:
    """Return the class with the largest boundary-aware causal mean score."""

    smoothed = causal_prefix_mean(
        scores,
        segment_ids=segment_ids,
        sample_indices=sample_indices,
        window=window,
        index_step=index_step,
    )
    return np.argmax(smoothed, axis=1).astype(np.int64, copy=False)
