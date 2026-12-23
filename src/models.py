"""Residual 2.5D U-Net with center-slice predictions."""

import torch
from torch import nn
import torch.nn.functional as F


class ResBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.):
        super().__init__()
        layers = []
        for width in (in_channels, out_channels):
            layers.extend([nn.Conv2d(width, out_channels, 3, padding=1, bias=False),
                           nn.InstanceNorm2d(out_channels, affine=True),
                           nn.LeakyReLU(.01, inplace=True)])
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        self.body = nn.Sequential(*layers)
        self.skip = (nn.Identity() if in_channels == out_channels else
                     nn.Conv2d(in_channels, out_channels, 1, bias=False))

    def forward(self, x):
        return self.body(x) + self.skip(x)


class ResUNet25D(nn.Module):
    """Treat adjacent axial slices as channels. Auxiliary heads run only in training."""

    def __init__(self, in_channels=5, num_classes=3, base_channels=32,
                 channel_mults=(1, 2, 4, 8, 10), deep_supervision=True, dropout=0.):
        super().__init__()
        widths = [base_channels * m for m in channel_mults]
        if len(widths) < (4 if deep_supervision else 2):
            raise ValueError("Too few stages for requested decoder heads")
        self.factor = 2 ** (len(widths) - 1)
        self.deep_supervision = deep_supervision
        self.stem = ResBlock2D(in_channels, widths[0], dropout)
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.decode = nn.ModuleList()
        for a, b in zip(widths, widths[1:]):
            self.down.append(nn.Sequential(nn.Conv2d(a, b, 2, stride=2),
                                           ResBlock2D(b, b, dropout)))
            self.up.append(nn.ConvTranspose2d(b, a, 2, stride=2))
            self.decode.append(ResBlock2D(2 * a, a, dropout))
        self.heads = nn.ModuleList(nn.Conv2d(w, num_classes, 1)
                                   for w in widths[:3 if deep_supervision else 1])

    def forward(self, x):
        h, w = x.shape[-2:]
        f = self.factor
        ph, pw = -h % f, -w % f
        if h + ph == w + pw == f:  # InstanceNorm requires more than one spatial cell.
            ph += f
        x = self.stem(F.pad(x, (0, pw, 0, ph), mode="replicate"))
        skips = []
        for block in self.down:
            skips.append(x)
            x = block(x)
        aux = []
        for i in reversed(range(len(skips))):
            x = self.decode[i](torch.cat((self.up[i](x), skips[i]), dim=1))
            if self.training and self.deep_supervision and i in (1, 2):
                s = 2 ** i
                aux.append(self.heads[i](x)[..., :(h+s-1)//s, :(w+s-1)//s])
        main = self.heads[0](x)[..., :h, :w]
        return (main, aux[::-1]) if aux else main


def build_model(cfg):
    options = dict(cfg.get("model", cfg))
    if options.pop("name", "resunet25d") != "resunet25d":
        raise ValueError("Expected resunet25d")
    return ResUNet25D(**options)
