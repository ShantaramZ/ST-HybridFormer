"""Small CPU check for the public model package."""

import torch

from .config import ModelConfig
from .model import STHybridFormer


EXPECTED_PARAMETER_COUNT = 4_085_458


def main() -> None:
    torch.manual_seed(0)
    config = ModelConfig()
    model = STHybridFormer(config).cpu().eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_PARAMETER_COUNT:,} parameters, found {parameter_count:,}"
        )

    vibration = torch.zeros(
        1, config.vibration_channels, config.sequence_length
    )
    sequence_voltage = torch.zeros(
        1, config.sequence_voltage_channels, config.sequence_length
    )
    with torch.inference_mode():
        fusion, logits = model(vibration, sequence_voltage)
    if fusion.shape != (1, config.fusion_dim * 2):
        raise RuntimeError(f"unexpected fusion shape: {tuple(fusion.shape)}")
    if logits.shape != (1, config.num_classes):
        raise RuntimeError(f"unexpected logits shape: {tuple(logits.shape)}")
    if not torch.isfinite(fusion).all() or not torch.isfinite(logits).all():
        raise RuntimeError("model output contains non-finite values")

    print(f"ST-HybridFormer smoke check passed: {parameter_count:,} parameters")
    print(f"fusion={tuple(fusion.shape)}, logits={tuple(logits.shape)}")


if __name__ == "__main__":
    main()
