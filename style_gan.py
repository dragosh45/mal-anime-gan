"""Model B: compact style-based synthesis with deterministic multiscale controls."""
import torch
from torch import nn
from torch.nn import functional as F

from pilot import setup


class StyleBlock(nn.Module):
    def __init__(self, inputs, outputs, upsample):
        super().__init__()
        self.upsample = upsample
        self.conv = nn.Conv2d(inputs, outputs, 3, padding=1, bias=False)
        self.norm = nn.InstanceNorm2d(outputs, affine=False)
        self.affine = nn.Linear(32, 2 * outputs)

    def forward(self, x, w):
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode='nearest')
        features = self.norm(self.conv(x))
        scale, shift = self.affine(w).chunk(2, dim=1)
        styled = features * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return F.leaky_relu(styled, 0.2)


class StyleGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.mapping = nn.Sequential(nn.Linear(32, 32), nn.LeakyReLU(0.2),
                                     nn.Linear(32, 32), nn.LeakyReLU(0.2))
        self.constant = nn.Parameter(torch.randn(1, 64, 4, 4))
        widths = (64, 64, 32, 16, 8, 8)
        self.blocks = nn.ModuleList(StyleBlock(a, b, i > 0) for i, (a, b)
                                    in enumerate(zip(widths, widths[1:])))
        self.to_rgb = nn.Sequential(nn.Conv2d(8, 3, 1), nn.Tanh())

    @torch.no_grad()
    def mean_style(self, count=10000, seed=2801):
        # Independent CPU draws leave training and evaluation RNG streams untouched.
        z = torch.randn(count, 32, generator=torch.Generator().manual_seed(seed))
        return self.mapping(z.to(self.constant)).mean(0, keepdim=True)

    def styles(self, z, psi=1.0, center=None):
        w = self.mapping(z.flatten(1))
        if psi == 1:
            return w
        if center is None or center.shape != (1, 32) or not 0 <= psi <= 1:
            raise ValueError('Truncation needs one 32-value mean style and psi in [0,1]')
        return center + psi * (w - center)

    def forward(self, z, psi=1.0, center=None):
        w = self.styles(z, psi, center)
        x = self.constant.expand(len(w), -1, -1, -1)
        for block in self.blocks:
            x = block(x, w)
        return self.to_rgb(x)


def style_state():
    # Build the same D as A. Isolate B initialization so subsequent noise and
    # permutations follow the exact baseline sequence.
    _, d, _, opt_d = setup()
    with torch.random.fork_rng(devices=[]):
        g = StyleGenerator()
    opt_g = torch.optim.Adam(g.parameters(), lr=0.0002, betas=(0.5, 0.999))
    return g, d, opt_g, opt_d
