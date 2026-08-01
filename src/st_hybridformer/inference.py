"""Batched probability inference for synchronized windows."""

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

from .model import STHybridFormer


def _input_tensor(values: ArrayLike | torch.Tensor, name: str) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        tensor = values.detach()
    else:
        tensor = torch.as_tensor(np.asarray(values))
    if tensor.ndim != 3 or tensor.shape[0] == 0:
        raise ValueError(f"{name} must be a nonempty three-dimensional batch")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def predict_probabilities(
    model: STHybridFormer,
    vibration: ArrayLike | torch.Tensor,
    sequence_voltage: ArrayLike | torch.Tensor,
    *,
    batch_size: int = 128,
) -> NDArray[np.float32]:
    """Return softmax probabilities without changing the model's train/eval state."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    vibration_tensor = _input_tensor(vibration, "vibration")
    voltage_tensor = _input_tensor(sequence_voltage, "sequence_voltage")
    if vibration_tensor.shape[0] != voltage_tensor.shape[0]:
        raise ValueError("both inputs must have the same number of windows")

    reference_parameter = next(model.parameters())
    device = reference_parameter.device
    dtype = reference_parameter.dtype
    outputs: list[torch.Tensor] = []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, vibration_tensor.shape[0], batch_size):
                stop = start + batch_size
                vibration_batch = vibration_tensor[start:stop].to(
                    device=device, dtype=dtype
                )
                voltage_batch = voltage_tensor[start:stop].to(
                    device=device, dtype=dtype
                )
                _, logits = model(vibration_batch, voltage_batch)
                outputs.append(torch.softmax(logits, dim=1).cpu())
    finally:
        model.train(was_training)

    return torch.cat(outputs, dim=0).numpy().astype(np.float32, copy=False)
