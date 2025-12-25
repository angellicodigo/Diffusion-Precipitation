import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, time_emb_dim, out_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_dim)
        )

    def forward(self, t):
        # Converts (B, ) --> (B, 1)
        return self.mlp(t.float().unsqueeze(-1))


class ResnetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_dim=32, negative_slope=0, kernel_size=3, stride=1, padding=1, bias=True):
        super().__init__()

        self.norm1 = nn.BatchNorm2d(in_channels)
        self.act1 = nn.LeakyReLU(negative_slope)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride, padding=padding, bias=bias
        )

        self.norm2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.LeakyReLU(negative_slope)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=kernel_size, padding=1, bias=bias
        )

        self.time_emb = TimeEmbedding(hidden_dim, out_channels)

        self.skip = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=kernel_size, stride=stride, padding=1, bias=bias
            ),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x, t):
        h = self.conv1(self.act1(self.norm1(x)))

        t_emb = self.time_emb(t)
        h = h + t_emb[:, :, None, None]

        h = self.conv2(self.act2(self.norm2(h)))

        return h + self.skip(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.downscale = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride, padding=padding, bias=bias
        )

    def forward(self, x):
        return self.downscale(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.upscale = nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels,
                                          kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        return self.upscale(x)
