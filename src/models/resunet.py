import torch
import torch.nn as nn
from .modules import ResBlock3D, UpSample3D, DownBlock3D, ResBlock2D, UpBlock2D, DownBlock2D


class ResUNet3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, negative_slope: float = 0.0):
        super().__init__()
        self.encoder1 = ResBlock3D(
            in_channels, 32, negative_slope=negative_slope, kernel_size=(1, 3, 3), padding=(0, 1, 1)) # type: ignore
        self.down1 = DownBlock3D(
            32, 32,
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )

        self.encoder2 = ResBlock3D(32, 64, negative_slope=negative_slope, kernel_size=(1, 3, 3), padding=(0, 1, 1)) # type: ignore
        self.down2 = DownBlock3D(
            64, 64,
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )

        self.bottleneck = ResBlock3D(64, 128, negative_slope=negative_slope, kernel_size=(1, 3, 3), padding=(0, 1, 1)) # type: ignore

        self.up2 = UpSample3D(
            128, 64,
            kernel_size=(1, 3, 3),
            stride=1,
            padding=(0, 1, 1)  # type: ignore
        )
        self.decoder2 = ResBlock3D(64 + 64, 32, negative_slope=negative_slope, kernel_size=(1, 3, 3), padding=(0, 1, 1)) # type: ignore

        self.up1 = UpSample3D(
            32, 32,
            kernel_size=(1, 3, 3),
            stride=1,
            padding=(0, 1, 1)  # type: ignore
        )
        self.decoder1 = ResBlock3D(32 + 32, 32, negative_slope=negative_slope, kernel_size=(1, 3, 3), padding=(0, 1, 1)) # type: ignore

        self.output = nn.Conv3d(32, out_channels, kernel_size=(1,3,3), padding=(0, 1, 1))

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

class ResUNet2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, negative_slope: float = 0.0):
        super().__init__()

        self.encoder1 = ResBlock2D(
            in_channels, 32,
            negative_slope=negative_slope,
            kernel_size=3,
            padding=1,
        )
        self.down1 = DownBlock2D(
            32, 32,
            kernel_size=3,
            stride=2,
            padding=1,
        )

        self.encoder2 = ResBlock2D(
            32, 64,
            negative_slope=negative_slope,
            kernel_size=3,
            padding=1,
        )
        self.down2 = DownBlock2D(
            64, 64,
            kernel_size=3,
            stride=2,
            padding=1,
        )

        self.bottleneck = ResBlock2D(
            64, 128,
            negative_slope=negative_slope,
            kernel_size=3,
            padding=1,
        )

        self.up2 = UpBlock2D(
            128, 64,
            kernel_size=4,
            stride=2,
            padding=1,
        )
        self.decoder2 = ResBlock2D(
            64 + 64, 32,
            negative_slope=negative_slope,
            kernel_size=3,
            padding=1,
        )

        self.up1 = UpBlock2D(
            32, 32,
            kernel_size=4,
            stride=2,
            padding=1,
        )
        self.decoder1 = ResBlock2D(
            32 + 32, 32,
            negative_slope=negative_slope,
            kernel_size=3,
            padding=1,
        )

        self.output = nn.Conv2d(
            32, out_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x):
        e1 = self.encoder1(x)
        d1 = self.down1(e1)

        e2 = self.encoder2(d1)
        d2 = self.down2(e2)

        b = self.bottleneck(d2)

        u2 = self.up2(b)
        u2 = torch.cat([u2, e2], dim=1)
        d2 = self.decoder2(u2)

        u1 = self.up1(d2)
        u1 = torch.cat([u1, e1], dim=1)
        d1 = self.decoder1(u1)

        return self.output(d1)


class SelfAttention3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.mha = nn.MultiheadAttention(channels, num_heads=1, batch_first=True)

    def forward(self, x):
        B, C, T, H, W = x.shape
        
        # Reshape to (B, THW, C) for multihead attention
        x_flat = x.view(B, C, -1).transpose(1, 2)  # (B, THW, C)
        
        # Apply multihead attention
        attn_out, _ = self.mha(x_flat, x_flat, x_flat)
        
        # Reshape back to (B, C, T, H, W)
        attn_out = attn_out.transpose(1, 2).view(B, C, T, H, W)
        
        # Residual connection
        return attn_out + x


class ResUNet3DAttention(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, negative_slope: float = 0.0):
        super().__init__()
        self.encoder1 = ResBlock3D(
            in_channels, 32, negative_slope=negative_slope, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.down1 = DownBlock3D(
            32, 32,
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )

        self.encoder2 = ResBlock3D(32, 64, negative_slope=negative_slope, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.down2 = DownBlock3D(
            64, 64,
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )

        self.bottleneck = ResBlock3D(64, 128, negative_slope=negative_slope, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.attention = SelfAttention3D(128)  

        self.up2 = UpSample3D(
            128, 64,
            kernel_size=(1, 3, 3),
            stride=1,
            padding=(0, 1, 1)
        )
        self.decoder2 = ResBlock3D(64 + 64, 32, negative_slope=negative_slope, kernel_size=(1, 3, 3), padding=(0, 1, 1))

        self.up1 = UpSample3D(
            32, 32,
            kernel_size=(1, 3, 3),
            stride=1,
            padding=(0, 1, 1)
        )
        self.decoder1 = ResBlock3D(32 + 32, 32, negative_slope=negative_slope, kernel_size=(1, 3, 3), padding=(0, 1, 1))

        self.output = nn.Conv3d(32, out_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, x, t):
        e1 = self.encoder1(x, t)
        d1 = self.down1(e1)

        e2 = self.encoder2(d1, t)
        d2 = self.down2(e2)

        b = self.bottleneck(d2, t)
        b = self.attention(b) 

        u2 = self.up2(b)
        u2 = torch.cat([u2, e2], dim=1)
        d2 = self.decoder2(u2, t)

        u1 = self.up1(d2)
        u1 = torch.cat([u1, e1], dim=1)
        d1 = self.decoder1(u1, t)

        return self.output(d1)