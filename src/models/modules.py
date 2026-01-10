import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, time_emb_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_dim)
        )

    def forward(self, t):
        # Converts (B, ) --> (B, 1)
        return self.mlp(t.float().unsqueeze(-1))


def get_num_groups(channels: int, max_groups: int = 32):
    for g in reversed(range(1, max_groups + 1)):
        if channels % g == 0:
            return g
    return 1


class ResBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, hidden_dim: int = 64, max_num_groups: int = 32, negative_slope: float = 0.0, kernel_size=1, stride=1, padding=0, bias: bool = True):
        super().__init__()

        self.norm1 = nn.GroupNorm(get_num_groups(
            in_channels, max_num_groups), in_channels)
        self.act1 = nn.LeakyReLU(negative_slope)
        self.conv1 = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride, padding=padding, bias=bias
        )

        self.norm2 = nn.GroupNorm(get_num_groups(
            out_channels, max_num_groups), out_channels)
        self.act2 = nn.LeakyReLU(negative_slope)
        self.conv2 = nn.Conv3d(
            out_channels, out_channels,
            kernel_size=kernel_size, padding=padding, bias=bias
        )

        self.time_emb = TimeEmbedding(hidden_dim, out_channels)

        self.skip = nn.Sequential(
            nn.Conv3d(
                in_channels, out_channels,
                kernel_size=kernel_size, stride=stride, padding=padding, bias=bias
            ),
            nn.GroupNorm(get_num_groups(
                out_channels, max_num_groups), out_channels),
        )

    def forward(self, x, t):
        h = self.conv1(self.act1(self.norm1(x)))

        t_emb = self.time_emb(t)
        h = h + t_emb[:, :, None, None, None]

        h = self.conv2(self.act2(self.norm2(h)))

        return h + self.skip(x)


class ResBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, max_num_groups: int = 32, negative_slope: float = 0.0, kernel_size: int = 3, stride: int = 1, padding: int = 1, bias: bool = True):
        super().__init__()

        self.norm1 = nn.GroupNorm(get_num_groups(in_channels, max_num_groups), in_channels)
        self.act1 = nn.LeakyReLU(negative_slope)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)

        self.norm2 = nn.GroupNorm(get_num_groups(out_channels, max_num_groups), out_channels)
        self.act2 = nn.LeakyReLU(negative_slope)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, bias=bias,)

        self.skip = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=bias),
            nn.GroupNorm(get_num_groups(out_channels, max_num_groups), out_channels),
        )

    def forward(self, x):
        h = self.conv1(self.act1(self.norm1(x)))
        h = self.conv2(self.act2(self.norm2(h)))
        return h + self.skip(x)


class DownBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size, stride=1, padding=0, bias: bool = True):
        super().__init__()
        self.downscale = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride, padding=padding, bias=bias
        )

    def forward(self, x):
        return self.downscale(x)


class UpBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size, stride, padding, bias: bool = True):
        super().__init__()
        self.upscale = nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels,
                                          kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        return self.upscale(x)


class DownBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size, stride, padding, bias: bool = True):
        super().__init__()
        self.downscale = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride, padding=padding, bias=bias
        )

    def forward(self, x):
        return self.downscale(x)


class UpBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size, stride=1, padding=0, bias: bool = True):
        super().__init__()
        self.upscale = nn.ConvTranspose3d(in_channels=in_channels, out_channels=out_channels,
                                          kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        return self.upscale(x)


class UpSample3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size, stride=1, padding=0):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=(1, 2, 2), mode="nearest"),
            nn.Conv3d(in_channels, out_channels,
                      kernel_size=kernel_size, stride=stride, padding=padding)
        )

    def forward(self, x):
        return self.upsample(x)
