"""ST-HybridFormer model definition."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


class RevIN(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine_weight = nn.Parameter(torch.ones(num_features))
        self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dimensions = tuple(range(1, x.ndim - 1))
        mean = x.mean(dim=dimensions, keepdim=True).detach()
        stdev = torch.sqrt(
            x.var(dim=dimensions, keepdim=True, unbiased=False) + self.eps
        ).detach()
        return ((x - mean) / stdev) * self.affine_weight + self.affine_bias


class PhysicsPE(nn.Module):
    def __init__(
        self,
        d_model: int,
        stride: int,
        reciprocal_frequency_hz: float,
        sample_rate: int,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.reciprocal_frequency_hz = reciprocal_frequency_hz
        self.sample_rate = sample_rate
        self.pe_proj = nn.Sequential(
            nn.Linear(3, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, length, _ = x.shape
        physical_time = (
            torch.arange(length, device=x.device, dtype=torch.float32) * self.stride
        ) / self.sample_rate
        omega = 2 * math.pi * self.reciprocal_frequency_hz
        sin_time = torch.sin(omega * physical_time)
        cos_time = torch.cos(omega * physical_time)
        direction = torch.sign(cos_time)
        features = torch.stack((sin_time, cos_time, direction), dim=-1)
        encoding = self.pe_proj(features)
        return encoding.unsqueeze(0).expand(batch_size, -1, -1)


class GPUCWTLayer(nn.Module):
    def __init__(
        self,
        num_channels: int = 5,
        sequence_length: int = 2_048,
        output_size: int = 64,
        num_scales: int = 64,
    ) -> None:
        super().__init__()
        self.output_size = output_size
        scales = torch.arange(1, num_scales + 1, dtype=torch.float32)
        kernel_size = min(128, sequence_length // 2)
        if kernel_size % 2 == 0:
            kernel_size += 1
        weights = self._ricker_weights(scales, kernel_size)
        self.wavelet_weights = nn.Parameter(weights, requires_grad=True)

    @staticmethod
    def _ricker_weights(scales: torch.Tensor, kernel_size: int) -> torch.Tensor:
        weights = torch.zeros((len(scales), 1, kernel_size))
        time = torch.linspace(-5, 5, kernel_size)
        for index, sigma in enumerate(scales):
            wavelet = (1 - (time / sigma) ** 2) * torch.exp(
                -(time**2) / (2 * sigma**2)
            )
            wavelet = wavelet / torch.sqrt(torch.sum(wavelet**2))
            weights[index, 0, :] = wavelet
        return weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, length = x.shape
        flattened = x.reshape(batch_size * channels, 1, length)
        cwt = F.conv1d(flattened, self.wavelet_weights, padding="same")
        cwt = torch.abs(cwt).unsqueeze(1)
        cwt = F.interpolate(
            cwt,
            size=(self.output_size, self.output_size),
            mode="bilinear",
            align_corners=False,
        )
        return cwt.reshape(
            batch_size, channels, self.output_size, self.output_size
        )


class SpatialEnhanceBlock(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 4) -> None:
        super().__init__()
        reduced_channels = in_channels // reduction
        if reduced_channels == 0:
            raise ValueError("in_channels must be at least as large as reduction")
        self.conv1 = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            padding=1,
            groups=in_channels,
        )
        self.in1 = nn.InstanceNorm2d(in_channels, affine=True)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            padding=1,
            groups=in_channels,
        )
        self.in2 = nn.InstanceNorm2d(in_channels, affine=True)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, reduced_channels, 1),
            nn.ReLU(),
            nn.Conv2d(reduced_channels, in_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        output = self.in1(self.conv1(x))
        output = self.act(output)
        output = self.in2(self.conv2(output))
        return residual + output * self.se(output)


class DifferenceAwareAttention(nn.Module):
    def __init__(
        self,
        dimension: int,
        num_heads: int,
        qkv_bias: bool = False,
        attention_dropout: float = 0.0,
        projection_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dimension // num_heads) ** -0.5
        self.qkv = nn.Linear(dimension, dimension * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attention_dropout)
        self.proj = nn.Linear(dimension, dimension)
        self.proj_drop = nn.Dropout(projection_dropout)
        self.gamma_diff = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, tokens, channels = x.shape
        qkv = (
            self.qkv(x)
            .reshape(
                batch_size,
                tokens,
                3,
                self.num_heads,
                channels // self.num_heads,
            )
            .permute(2, 0, 3, 1, 4)
        )
        query, key, value = qkv[0], qkv[1], qkv[2]
        attention = (query @ key.transpose(-2, -1)) * self.scale
        attention = self.attn_drop(F.softmax(attention, dim=-1))
        attended = (attention @ value).transpose(1, 2).reshape(
            batch_size, tokens, channels
        )
        centered_value = value - value.mean(dim=2, keepdim=True)
        difference = centered_value.transpose(1, 2).reshape(
            batch_size, tokens, channels
        )
        output = attended + self.gamma_diff * difference
        return self.proj_drop(self.proj(output))


class STHybridFormer(nn.Module):
    """Dual-stream ST-HybridFormer classifier."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config

        self.cwt = GPUCWTLayer(
            num_channels=cfg.vibration_channels,
            sequence_length=cfg.sequence_length,
            output_size=64,
        )
        self.sec = SpatialEnhanceBlock(cfg.vibration_channels)
        self.vit_dim = cfg.vit_embedding_dim
        self.vit_patch_size = cfg.vit_patch_size
        self.vit_num_patches = (64 // self.vit_patch_size) ** 2
        self.vit_proj = nn.Conv2d(
            cfg.vibration_channels,
            self.vit_dim,
            kernel_size=self.vit_patch_size,
            stride=self.vit_patch_size,
        )
        self.vit_cls_token = nn.Parameter(torch.zeros(1, 1, self.vit_dim))
        self.vit_pos_embed = nn.Parameter(
            torch.zeros(1, self.vit_num_patches + 1, self.vit_dim)
        )
        self.vit_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(self.vit_dim),
                    DifferenceAwareAttention(
                        self.vit_dim,
                        num_heads=cfg.vit_heads,
                        attention_dropout=0.1,
                        projection_dropout=0.1,
                    ),
                    nn.LayerNorm(self.vit_dim),
                    nn.Linear(self.vit_dim, self.vit_dim * 4),
                    nn.GELU(),
                    nn.Linear(self.vit_dim * 4, self.vit_dim),
                    nn.Dropout(0.1),
                )
                for _ in range(cfg.vit_depth)
            ]
        )

        self.revin = RevIN(cfg.sequence_voltage_channels)
        self.tst_dim = cfg.temporal_embedding_dim
        self.patch_proj = nn.Linear(cfg.temporal_patch_length, self.tst_dim)
        self.tst_num_patches = (
            (cfg.sequence_length - cfg.temporal_patch_length)
            // cfg.temporal_stride
            + 1
        )
        self.phys_pe = PhysicsPE(
            d_model=self.tst_dim,
            stride=cfg.temporal_stride,
            reciprocal_frequency_hz=cfg.reciprocal_frequency_hz,
            sample_rate=cfg.sample_rate,
        )
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=self.tst_dim,
            nhead=cfg.temporal_heads,
            dim_feedforward=self.tst_dim * 2,
            batch_first=True,
            dropout=0.1,
        )
        self.tst_encoder = nn.TransformerEncoder(
            temporal_layer, num_layers=cfg.temporal_depth
        )

        self.fusion_dim = cfg.fusion_dim
        self.v_pool_proj = nn.Linear(self.vit_dim, self.fusion_dim)
        self.s_pool_proj = nn.Linear(self.tst_dim, self.fusion_dim)
        final_dim = self.fusion_dim * 2
        self.fusion_norm = nn.LayerNorm(final_dim)
        self.cls_head = nn.Sequential(
            nn.Linear(final_dim, 128),
            nn.GELU(),
            nn.Dropout(cfg.classifier_dropout),
            nn.Linear(128, cfg.num_classes),
        )

    def _validate_inputs(
        self, vibration: torch.Tensor, sequence_voltage: torch.Tensor
    ) -> None:
        cfg = self.config
        expected_vibration = (
            cfg.vibration_channels,
            cfg.sequence_length,
        )
        expected_voltage = (
            cfg.sequence_voltage_channels,
            cfg.sequence_length,
        )
        if vibration.ndim != 3 or tuple(vibration.shape[1:]) != expected_vibration:
            raise ValueError(
                "vibration must have shape "
                f"(B, {expected_vibration[0]}, {expected_vibration[1]})"
            )
        if (
            sequence_voltage.ndim != 3
            or tuple(sequence_voltage.shape[1:]) != expected_voltage
        ):
            raise ValueError(
                "sequence_voltage must have shape "
                f"(B, {expected_voltage[0]}, {expected_voltage[1]})"
            )
        if vibration.shape[0] != sequence_voltage.shape[0]:
            raise ValueError("both inputs must have the same batch size")
        if vibration.device != sequence_voltage.device:
            raise ValueError("both inputs must be on the same device")

    def forward(
        self,
        vibration: torch.Tensor,
        sequence_voltage: torch.Tensor,
        return_features: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor]:
        self._validate_inputs(vibration, sequence_voltage)
        batch_size = vibration.shape[0]

        vibration_cwt = self.cwt(vibration)
        vibration_sec = self.sec(vibration_cwt)
        vibration_embedding = self.vit_proj(vibration_sec).flatten(2).transpose(1, 2)
        vibration_embedding = torch.cat(
            (
                self.vit_cls_token.expand(batch_size, -1, -1),
                vibration_embedding,
            ),
            dim=1,
        ) + self.vit_pos_embed
        for block in self.vit_blocks:
            vibration_embedding = block(vibration_embedding) + vibration_embedding

        normalized_voltage = self.revin(sequence_voltage.transpose(1, 2)).transpose(
            1, 2
        )
        voltage_patches = normalized_voltage.squeeze(1).unfold(
            1,
            self.config.temporal_patch_length,
            self.config.temporal_stride,
        )
        voltage_embedding = self.patch_proj(voltage_patches)
        voltage_embedding = voltage_embedding + self.phys_pe(voltage_embedding)
        voltage_output = self.tst_encoder(voltage_embedding)

        vibration_feature = self.v_pool_proj(vibration_embedding[:, 0, :])
        voltage_feature = self.s_pool_proj(voltage_output.mean(dim=1))
        fusion = self.fusion_norm(
            torch.cat((vibration_feature, voltage_feature), dim=1)
        )
        classifier_hidden = self.cls_head[0](fusion)
        classifier_hidden = self.cls_head[1](classifier_hidden)
        classifier_feature = self.cls_head[2](classifier_hidden)
        logits = self.cls_head[3](classifier_feature)

        if return_features:
            return {
                "stream_a_vibration": vibration_feature,
                "stream_b_voltage": voltage_feature,
                "fusion": fusion,
                "classifier_penultimate": classifier_feature,
                "logits": logits,
            }
        return fusion, logits
