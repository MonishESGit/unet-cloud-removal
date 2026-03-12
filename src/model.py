"""U-Net for cloud removal: encoder-decoder with optional attention gates."""
from typing import List

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, norm: str = "batch"):
        super().__init__()
        if norm == "batch":
            norm_layer = lambda c: nn.BatchNorm2d(c)
        elif norm == "instance":
            norm_layer = lambda c: nn.InstanceNorm2d(c)
        else:
            def _group(c):
                g = min(8, c)
                while g > 0 and c % g != 0:
                    g -= 1
                return nn.GroupNorm(g if g else 1, c)
            norm_layer = _group
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            norm_layer(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            norm_layer(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AttentionGate(nn.Module):
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        return x * self.psi(nn.functional.relu(g1 + x1))


class UNet(nn.Module):
    """
    U-Net with encoder-decoder and skip connections. Optional attention in decoder.
    features: e.g. [64, 128, 256, 512, 512] for 5 levels.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        features: List[int],
        use_attention: bool = True,
        dropout: float = 0.2,
        normalization: str = "batch",
    ):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)
        self.use_attention = use_attention
        self.dropout = nn.Dropout2d(dropout)
        feats = list(features)

        # Encoder
        for i, f in enumerate(feats):
            inc = in_channels if i == 0 else feats[i - 1]
            self.encoder.append(ConvBlock(inc, f, normalization))

        # Bottleneck
        self.bottleneck = ConvBlock(feats[-1], feats[-1] * 2, normalization)

        # Decoder: up then concat skip then conv
        self.ups = nn.ModuleList()
        self.att_gates = nn.ModuleList()
        self.deconvs = nn.ModuleList()
        up_ins = [feats[-1] * 2] + [feats[-1 - i] for i in range(1, len(feats))]
        for j in range(len(feats)):
            skip_c = feats[-(j + 1)]
            up_out = skip_c
            self.ups.append(nn.ConvTranspose2d(up_ins[j], up_out, 2, stride=2))
            if use_attention and j < len(feats) - 1:
                skip_c_next = feats[-(j + 2)]
                self.att_gates.append(AttentionGate(up_out, skip_c_next, max(up_out // 2, 1)))
            else:
                self.att_gates.append(None)
            conv_in = up_out + skip_c
            conv_out = feats[-(j + 2)] if j < len(feats) - 1 else feats[0]
            self.deconvs.append(ConvBlock(conv_in, conv_out, normalization))

        self.final_conv = nn.Conv2d(feats[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        h = x
        for enc in self.encoder:
            h = enc(h)
            skips.append(h)
            h = self.pool(h)
            h = self.dropout(h)

        h = self.bottleneck(h)

        for j in range(len(self.ups)):
            h = self.ups[j](h)
            skip = skips[-(j + 1)]
            if h.shape[2:] != skip.shape[2:]:
                h = nn.functional.interpolate(h, size=skip.shape[2:], mode="bilinear", align_corners=False)
            if self.att_gates[j] is not None:
                skip = self.att_gates[j](h, skip)
            h = torch.cat([skip, h], dim=1)
            h = self.deconvs[j](h)
            h = self.dropout(h)

        return self.final_conv(h)
