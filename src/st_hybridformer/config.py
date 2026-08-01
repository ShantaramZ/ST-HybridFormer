"""Side-effect-free configuration for the public model implementation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Architecture parameters used by the manuscript model."""

    sample_rate: int = 51_200
    reciprocal_frequency_hz: float = 2.5
    sequence_length: int = 2_048
    num_classes: int = 4
    vibration_channels: int = 5
    sequence_voltage_channels: int = 1

    vit_patch_size: int = 16
    vit_embedding_dim: int = 256
    vit_depth: int = 4
    vit_heads: int = 8

    temporal_patch_length: int = 128
    temporal_stride: int = 64
    temporal_embedding_dim: int = 128
    temporal_depth: int = 3
    temporal_heads: int = 4

    fusion_dim: int = 256
    classifier_dropout: float = 0.5

    def __post_init__(self) -> None:
        positive_integers = {
            "sample_rate": self.sample_rate,
            "sequence_length": self.sequence_length,
            "num_classes": self.num_classes,
            "vibration_channels": self.vibration_channels,
            "sequence_voltage_channels": self.sequence_voltage_channels,
            "vit_patch_size": self.vit_patch_size,
            "vit_embedding_dim": self.vit_embedding_dim,
            "vit_depth": self.vit_depth,
            "vit_heads": self.vit_heads,
            "temporal_patch_length": self.temporal_patch_length,
            "temporal_stride": self.temporal_stride,
            "temporal_embedding_dim": self.temporal_embedding_dim,
            "temporal_depth": self.temporal_depth,
            "temporal_heads": self.temporal_heads,
            "fusion_dim": self.fusion_dim,
        }
        for name, value in positive_integers.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.reciprocal_frequency_hz <= 0:
            raise ValueError("reciprocal_frequency_hz must be positive")
        if 64 % self.vit_patch_size:
            raise ValueError("vit_patch_size must divide the 64 x 64 CWT map")
        if self.vit_embedding_dim % self.vit_heads:
            raise ValueError("vit_embedding_dim must be divisible by vit_heads")
        if self.temporal_embedding_dim % self.temporal_heads:
            raise ValueError(
                "temporal_embedding_dim must be divisible by temporal_heads"
            )
        if self.temporal_patch_length > self.sequence_length:
            raise ValueError("temporal_patch_length cannot exceed sequence_length")
        if self.sequence_voltage_channels != 1:
            raise ValueError("ST-HybridFormer requires one sequence-voltage channel")
        if not 0.0 <= self.classifier_dropout < 1.0:
            raise ValueError("classifier_dropout must be in [0, 1)")
