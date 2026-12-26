"""Residual U-Nets for axial stacks and HWD volumes."""

import torch
from torch import nn
import torch.nn.functional as F


class _ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.):
        super().__init__()
        layers = []
        for width in (in_channels, out_channels):
            layers.extend([self.conv(width, out_channels, 3, padding=1, bias=False),
                           self.norm(out_channels, affine=True),
                           nn.LeakyReLU(.01, inplace=True)])
        if dropout:
            layers.append(self.dropout(dropout))
        self.body = nn.Sequential(*layers)
        self.skip = (nn.Identity() if in_channels == out_channels else
                     self.conv(in_channels, out_channels, 1, bias=False))

    def forward(self, x):
        return self.body(x) + self.skip(x)


class ResBlock2D(_ResBlock):
    conv, norm, dropout = nn.Conv2d, nn.InstanceNorm2d, nn.Dropout2d


class ResBlock3D(_ResBlock):
    conv, norm, dropout = nn.Conv3d, nn.InstanceNorm3d, nn.Dropout3d


class _ResUNet(nn.Module):
    def __init__(self, in_channels=None, num_classes=3, base_channels=32,
                 channel_mults=(1, 2, 4, 8, 10), deep_supervision=True, dropout=0.,
                 multi_decoder: bool = False):
        super().__init__()
        widths = [base_channels * m for m in channel_mults]
        if len(widths) < (4 if deep_supervision else 2):
            raise ValueError("Too few stages for requested decoder heads")
        if in_channels is None:
            in_channels = 1 if self.dim == 3 else 5
        factor = 2 ** (len(widths) - 1)
        self.factors = (factor, factor, min(8, factor)) if self.dim == 3 else (factor, factor)
        self.deep_supervision = deep_supervision
        self.multi_decoder = multi_decoder
        self.stem = self.block(in_channels, widths[0], dropout)
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.decode = nn.ModuleList()
        if multi_decoder:
            self.up2 = nn.ModuleList()
            self.decode2 = nn.ModuleList()
        for a, b in zip(widths, widths[1:]):
            stride = (2, 2, 1) if self.dim == 3 and len(self.down) >= 3 else 2
            self.down.append(nn.Sequential(self.conv(a, b, stride, stride=stride),
                                           self.block(b, b, dropout)))
            self.up.append(self.transpose(b, a, stride, stride=stride))
            self.decode.append(self.block(2 * a, a, dropout))
            if multi_decoder:
                mode = "trilinear" if self.dim == 3 else "bilinear"
                self.up2.append(nn.Sequential(
                    nn.Upsample(scale_factor=stride, mode=mode, align_corners=False),
                    self.conv(b, a, 1)))
                self.decode2.append(self.block(2 * a, a, dropout))

        def make_heads():
            return nn.ModuleList(self.conv(w, num_classes, 1)
                                 for w in widths[:3 if deep_supervision else 1])

        self.heads = make_heads()
        if multi_decoder:
            self.heads2 = make_heads()

    def forward(self, x):
        shape = x.shape[2:]
        pad = [-n % f for n, f in zip(shape, self.factors)]
        if all(n <= f for n, f in zip(shape, self.factors)):
            pad[0] += self.factors[0]  # InstanceNorm needs multiple spatial cells.
        padding = tuple(v for p in reversed(pad) for v in (0, p))
        x = self.stem(F.pad(x, padding, mode="replicate") if any(pad) else x)

        skips = []
        for block in self.down:
            skips.append(x)
            x = block(x)
        first = self._decode(x, skips, shape, self.up, self.decode, self.heads)
        if not self.multi_decoder:
            return first
        second = self._decode(x, skips, shape, self.up2, self.decode2, self.heads2)
        return (first, second) if self.training else .5 * (first + second)

    def _decode(self, x, skips, shape, up, blocks, heads):
        def head(i):
            scale = 2 ** i
            crop = tuple(slice(0, (n + scale - 1) // scale) for n in shape)
            return heads[i](x)[(Ellipsis, *crop)]

        aux = []
        for i in reversed(range(len(skips))):
            x = blocks[i](torch.cat((up[i](x), skips[i]), dim=1))
            if self.training and self.deep_supervision and i in (1, 2):
                aux.append(head(i))
        main = head(0)
        return (main, aux[::-1]) if aux else main


class ResUNet25D(_ResUNet):
    dim, block, conv, transpose = 2, ResBlock2D, nn.Conv2d, nn.ConvTranspose2d


class ResUNet3D(_ResUNet):
    """BCHWD layout, with depth downsampling restricted to the first three stages."""
    dim, block, conv, transpose = 3, ResBlock3D, nn.Conv3d, nn.ConvTranspose3d


def build_model(cfg):
    options = dict(cfg.get("model", cfg))
    models = {"resunet25d": ResUNet25D, "resunet3d": ResUNet3D}
    name = options.pop("name", "resunet25d")
    if name not in models:
        raise ValueError(f"Unknown model: {name}")
    return models[name](**options)
