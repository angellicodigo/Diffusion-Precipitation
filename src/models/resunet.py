import torch
import torch.nn as nn
from .modules import ResnetBlock, UpBlock, DownBlock


class ResUNet(nn.Module):
    def __init__(self, in_channels, out_channels, negative_slope=0):
        super().__init__()
        self.encoder1 = ResnetBlock(in_channels, 32, negative_slope=negative_slope)
        self.down1 = DownBlock(32, 32, kernel_size=3, stride=2, padding=1)

        self.encoder2 = ResnetBlock(32, 64, negative_slope=negative_slope)
        self.down2 = DownBlock(64, 64, kernel_size=3, stride=2, padding=1)

        self.bottleneck = ResnetBlock(64, 128, negative_slope=negative_slope)

        self.up2 = UpBlock(128, 64, kernel_size=4, stride=2, padding=1)
        self.decoder2 = ResnetBlock(64 + 64, 32, negative_slope=negative_slope)

        self.up1 = UpBlock(32, 32, kernel_size=4, stride=2, padding=1)
        self.decoder1 = ResnetBlock(32 + 32, 32, negative_slope=negative_slope)

        self.output = nn.Conv2d(32, out_channels, kernel_size=3, padding=1)
    
    def forward(self, x, t):
        e1 = self.encoder1(x, t)
        d1 = self.down1(e1)

        e2 = self.encoder2(d1, t)
        d2 = self.down2(e2)

        b = self.bottleneck(d2, t)

        u2 = self.up2(b)
        u2 = torch.cat([u2, e2], dim=1)
        d2 = self.decoder2(u2, t)

        u1 = self.up1(d2)
        u1 = torch.cat([u1, e1], dim=1)
        d1 = self.decoder1(u1, t)

        return self.output(d1)