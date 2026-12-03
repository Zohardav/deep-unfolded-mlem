"""Independent PyTorch implementation of the single-view DenseDeconNet graph.

Guo et al., Nature Biotechnology (2020), DOI: 10.1038/s41587-020-0560-x.
Architecture reference: eguomin/regDeconProject, Single_Input_DL.py at
3ca800fce083f2e936105f8334bf5ecc6ee8438b. No upstream code or weights are
distributed here. This is not a recovered implementation of the ICASSP
baseline. The 2D option substitutes planar convolutions throughout.
"""

import torch
from torch import nn
from torch.nn import functional as F


class DenseDeconNet(nn.Module):
    """Single-channel image/volume in, same-shaped signed reconstruction out.

    The upstream graph uses 3D operators. For odd spatial dimensions, this
    implementation pads the trailing edges to even sizes, then crops back.
    If an application requires nonnegative outputs, apply that constraint
    outside the reference graph.
    """

    def __init__(self, spatial_dims: int = 3):
        super().__init__()
        if spatial_dims not in (2, 3):
            raise ValueError("spatial_dims must be 2 or 3")
        self.spatial_dims = spatial_dims
        conv, transpose, norm = (
            (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d)
            if spatial_dims == 2
            else (nn.Conv3d, nn.ConvTranspose3d, nn.BatchNorm3d)
        )

        def layer(cin, cout, kernel=3, stride=1, activate=True):
            modules = [
                conv(cin, cout, kernel, stride=stride, padding=kernel % 2, bias=False),
                norm(cout, eps=1e-4, momentum=0.1),
            ]
            if activate:
                modules.append(nn.ReLU())
            return nn.Sequential(*modules)

        self.input_norm = norm(1, eps=1e-4, momentum=0.1)
        self.full = nn.ModuleList(layer(a, b) for a, b in
                                  ((1, 4), (4, 8), (12, 4), (16, 4)))
        self.down = layer(4, 8, kernel=2, stride=2)
        self.half1 = nn.ModuleList(layer(a, b) for a, b in
                                   ((8, 4), (12, 4), (16, 8)))
        self.half2 = nn.ModuleList(layer(a, b) for a, b in
                                   ((8, 4), (4, 8), (12, 4), (16, 8)))
        self.up = nn.Sequential(
            transpose(8, 4, kernel_size=2, stride=2, bias=False),
            norm(4, eps=1e-4, momentum=0.1),
        )
        self.output = layer(4, 1, activate=False)
        for module in self.modules():
            if isinstance(module, (conv, transpose)):
                nn.init.trunc_normal_(module.weight, std=0.1, a=-0.2, b=0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 + self.spatial_dims or x.shape[1] != 1:
            raise ValueError("expected a batched, single-channel image or volume")
        shape = x.shape[2:]
        if any(n < 2 for n in shape):
            raise ValueError("all spatial dimensions must have length at least 2")
        pad = tuple(v for n in reversed(shape) for v in (0, n % 2))
        if any(pad):
            x = F.pad(x, pad, mode="replicate")
        a = self.full[0](self.input_norm(x))
        b = self.full[1](a)
        c = self.full[2](torch.cat((a, b), dim=1))
        d = self.full[3](torch.cat((b, a, c), dim=1))

        e = self.down(d)
        f = self.half1[0](e)
        g = self.half1[1](torch.cat((e, f), dim=1))
        h = self.half1[2](torch.cat((f, g, e), dim=1))
        i = self.half2[0](h)
        j = self.half2[1](i)
        k = self.half2[2](torch.cat((i, j), dim=1))
        m = self.half2[3](torch.cat((j, k, i), dim=1))

        result = F.leaky_relu(self.output(F.relu(self.up(m) + a)), negative_slope=0.2)
        return result[(slice(None), slice(None), *(slice(n) for n in shape))]
