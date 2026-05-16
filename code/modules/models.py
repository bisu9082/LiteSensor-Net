"""Neural and classical baselines benchmarked on the six-metric framework.

Architectures (per Reviewer 2/3 requests):
    LiteSensorNet            — proposed (Sec 2.4)
    MobileNet1D              — R2.2 lightweight baseline
    InceptionTime1D          — R3.18 unified SOTA edge time-series baseline
    ResNet1D                 — original baseline
    SVM_RBF / RandomForest   — classical baselines

Notes on R3.12: depth-wise convs run along the *time* axis; cross-sensor mixing is
performed by the immediately following 1×1 point-wise conv. This is documented inline.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------
# LiteSensor-Net (proposed)
# ------------------------------------------------------------------
class DSConvBlock1D(nn.Module):
    """Depth-wise (time-axis) + Point-wise (sensor-channel mixing). R3.12."""
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3):
        super().__init__()
        # depth-wise: groups=in_ch, kernel runs over time; preserves channel separability
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size=kernel, padding=kernel // 2,
                            groups=in_ch, bias=False)
        # point-wise: cross-sensor mixing — recovers cross-channel dependencies
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class LiteSensorNet(nn.Module):
    """Proposed model, ≈47k params, INT8-quantized to ~41 kB."""
    def __init__(self, in_ch: int = 1, n_classes: int = 6,
                 widths=(32, 64, 64), dropout: float = 0.30, kernel: int = 3,
                 return_features: bool = False):
        super().__init__()
        c = in_ch
        blocks = []
        for w in widths:
            blocks.append(DSConvBlock1D(c, w, kernel))
            c = w
        self.encoder = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(c, n_classes)
        self.return_features = return_features

    def forward(self, x):
        h = self.encoder(x)
        z = self.gap(h).squeeze(-1)            # penultimate features (KD-DM hooks here)
        out = self.head(self.dropout(z))
        return (out, z) if self.return_features else out


# ------------------------------------------------------------------
# MobileNet-1D (R2.2)
# ------------------------------------------------------------------
class InvertedResidual1D(nn.Module):
    def __init__(self, in_ch, out_ch, expand_ratio=4, stride=1):
        super().__init__()
        hid = in_ch * expand_ratio
        self.use_res = stride == 1 and in_ch == out_ch
        layers = []
        if expand_ratio != 1:
            layers += [nn.Conv1d(in_ch, hid, 1, bias=False), nn.BatchNorm1d(hid), nn.ReLU6(True)]
        layers += [
            nn.Conv1d(hid, hid, 3, stride, 1, groups=hid, bias=False),
            nn.BatchNorm1d(hid), nn.ReLU6(True),
            nn.Conv1d(hid, out_ch, 1, bias=False), nn.BatchNorm1d(out_ch),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        h = self.block(x)
        return x + h if self.use_res else h


class MobileNet1D(nn.Module):
    def __init__(self, in_ch=1, n_classes=6, w=0.5, expand=4):
        super().__init__()
        c = max(8, int(32 * w))
        self.stem = nn.Sequential(nn.Conv1d(in_ch, c, 3, 1, 1, bias=False),
                                  nn.BatchNorm1d(c), nn.ReLU6(True))
        cfg = [(1, 1), (2, 2), (2, 2), (3, 1)]
        layers, in_c = [], c
        for n, s in cfg:
            out_c = max(8, int(in_c * 1.5))
            for i in range(n):
                layers.append(InvertedResidual1D(in_c, out_c, expand, s if i == 0 else 1))
                in_c = out_c
        self.body = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(in_c, n_classes)

    def forward(self, x):
        return self.head(self.gap(self.body(self.stem(x))).squeeze(-1))


# ------------------------------------------------------------------
# InceptionTime-1D (R3.18, Fawaz et al. 2020)
# ------------------------------------------------------------------
class InceptionModule1D(nn.Module):
    def __init__(self, in_ch, n_filters=16, bottleneck=8, kernels=(9, 19, 39)):
        super().__init__()
        self.bot = nn.Conv1d(in_ch, bottleneck, 1, bias=False) if in_ch > 1 else nn.Identity()
        bot_ch = bottleneck if in_ch > 1 else in_ch
        self.convs = nn.ModuleList([
            nn.Conv1d(bot_ch, n_filters, k, padding=k // 2, bias=False) for k in kernels
        ])
        self.pool = nn.Sequential(
            nn.MaxPool1d(3, 1, 1),
            nn.Conv1d(in_ch, n_filters, 1, bias=False)
        )
        self.bn = nn.BatchNorm1d(n_filters * (len(kernels) + 1))
        self.act = nn.ReLU(True)

    def forward(self, x):
        b = self.bot(x)
        ys = [c(b) for c in self.convs] + [self.pool(x)]
        return self.act(self.bn(torch.cat(ys, dim=1)))


class InceptionTime1D(nn.Module):
    def __init__(self, in_ch=1, n_classes=6, n_modules=3, n_filters=16, bottleneck=8):
        super().__init__()
        mods, c = [], in_ch
        for i in range(n_modules):
            mods.append(InceptionModule1D(c, n_filters, bottleneck))
            c = n_filters * 4
        self.body = nn.Sequential(*mods)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(c, n_classes)

    def forward(self, x):
        return self.head(self.gap(self.body(x)).squeeze(-1))


# ------------------------------------------------------------------
# ResNet-1D (original baseline)
# ------------------------------------------------------------------
class ResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.c1 = nn.Conv1d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm1d(out_ch)
        self.c2 = nn.Conv1d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm1d(out_ch)
        self.short = (nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride, bias=False),
                                    nn.BatchNorm1d(out_ch)) if stride != 1 or in_ch != out_ch else nn.Identity())

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)), inplace=True)
        h = self.b2(self.c2(h))
        return F.relu(h + self.short(x), inplace=True)


class ResNet1D(nn.Module):
    def __init__(self, in_ch=1, n_classes=6, blocks=(2, 2, 2), base=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, base, 7, 2, 3, bias=False),
                                  nn.BatchNorm1d(base), nn.ReLU(True), nn.MaxPool1d(3, 2, 1))
        c = base
        layers = []
        for i, n in enumerate(blocks):
            for j in range(n):
                stride = 2 if (i > 0 and j == 0) else 1
                out_c = c * 2 if (i > 0 and j == 0) else c
                layers.append(ResBlock1D(c, out_c, stride))
                c = out_c
        self.body = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(c, n_classes)

    def forward(self, x):
        return self.head(self.gap(self.body(self.stem(x))).squeeze(-1))


# ------------------------------------------------------------------
# Build helpers
# ------------------------------------------------------------------
def build(name: str, n_classes: int = 6, in_ch: int = 16, **kwargs) -> torch.nn.Module:
    if name == "litesensor":
        return LiteSensorNet(in_ch, n_classes,
                             widths=tuple(kwargs.get("channel_widths", [32, 64, 64])),
                             dropout=kwargs.get("dropout", 0.3),
                             kernel=kwargs.get("kernel_size", 3),
                             return_features=True)
    if name == "mobilenet1d":
        return MobileNet1D(in_ch, n_classes,
                           w=kwargs.get("width_multiplier", 0.5),
                           expand=kwargs.get("expand_ratio", 4))
    if name == "inceptiontime1d":
        return InceptionTime1D(in_ch, n_classes,
                               n_modules=kwargs.get("n_modules", 3),
                               n_filters=kwargs.get("n_filters", 16),
                               bottleneck=kwargs.get("bottleneck", 8))
    if name == "resnet1d":
        return ResNet1D(in_ch, n_classes,
                        blocks=tuple(kwargs.get("blocks", [2, 2, 2])),
                        base=kwargs.get("base_width", 32))
    raise ValueError(f"Unknown model: {name}")


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
