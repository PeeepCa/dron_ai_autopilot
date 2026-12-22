"""Small U-Net: a 3x384x640 image to the detector's 20 maps at a quarter of the size."""

import torch
from torch import nn
from torch.nn import functional as F


def _block(inputs, outputs, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(outputs), nn.ReLU(True))


def _up(x, skip):
    return torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), skip], 1)


class Net(nn.Module):
    """Heatmaps come out as logits."""

    def __init__(self):
        super().__init__()
        a, b, c, d, e = 16, 24, 48, 96, 128
        self.down1 = _block(3, a, 2)
        self.down2 = nn.Sequential(_block(a, b, 2), _block(b, b))
        self.down3 = nn.Sequential(_block(b, c, 2), _block(c, c))
        self.down4 = nn.Sequential(_block(c, d, 2), _block(d, d))
        self.down5 = nn.Sequential(_block(d, e, 2), _block(e, e), _block(e, e))
        self.up4 = _block(e + d, d)
        self.up3 = _block(d + c, c)
        self.up2 = _block(c + b, c)
        self.out = nn.Conv2d(c, 20, 1)
        nn.init.constant_(self.out.bias[:4], -4.0)  # corners are rare

    def forward(self, x):
        x2 = self.down2(self.down1(x))
        x3 = self.down3(x2)
        x4 = self.down4(x3)
        y = self.up4(_up(self.down5(x4), x4))
        y = self.up3(_up(y, x3))
        return self.out(self.up2(_up(y, x2)))
