"""CPPN: (y, x, distance, bias) -> HSV. 16 layers x 23 nodes (17 identity, 4 gaussian, 1 sigmoid, 1 sine)."""
import os
import numpy as np
import torch

LAYERS, WIDTHS = 16, (17, 4, 1, 1)
C = sum(WIDTHS)
ACTS = (lambda z: z, lambda z: 2 * torch.exp(-z ** 2) - 1, lambda z: 2 * torch.sigmoid(z) - 1, torch.sin)
DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def inputs(res=256, device="cpu"):
    lin = torch.linspace(-1, 1, res, device=device)
    x, y = torch.meshgrid(lin, lin, indexing="ij")
    return torch.stack([y, x, 1.4 * torch.sqrt(x ** 2 + y ** 2), torch.ones_like(x)], -1).reshape(-1, 4)


def target(name, device="cpu"):
    import matplotlib.pyplot as plt
    img = plt.imread(os.path.join(DATA, f"{name}.png"))[:, :, :3]
    return torch.tensor(np.asarray(img, dtype=np.float32), device=device).reshape(-1, 3)


def init(seed, scale=0.5):
    """Per-seed init: lecun-normal (truncated at 2 sd), x scale. Matches the FER CPPN."""
    torch.manual_seed(seed)
    Ws = []
    for i in range(LAYERS + 1):
        fi, fo = (4 if i == 0 else C), (3 if i == LAYERS else C)
        sd = fi ** -0.5 / 0.87962566103423978
        Ws.append(torch.nn.init.trunc_normal_(torch.empty(fi, fo), std=sd, a=-2 * sd, b=2 * sd))
    return [scale * w for w in Ws]


def forward(Ws, x):
    """Ws: list of [S, in, out]; x: [n, 4] -> out [S, n, 3], feats [S, L, n, C]."""
    h = x[None].expand(Ws[0].shape[0], -1, -1)
    feats = []
    for W in Ws[:-1]:
        parts = torch.split(h @ W, WIDTHS, -1)
        h = torch.cat([f(p) for f, p in zip(ACTS, parts)], -1)
        feats.append(h)
    return h @ Ws[-1], torch.stack(feats, 1)


def hsv2rgb(h, s, v):
    h = h * 6
    c, m = v * s, v - v * s
    x = c * (1 - torch.abs(h % 2 - 1))
    z = torch.zeros_like(h)
    k = torch.floor(h).clamp(0, 5)
    rgb = [(c, x, z), (x, c, z), (z, c, x), (z, x, c), (x, z, c), (c, z, x)]
    out = sum((k == i).float()[..., None] * torch.stack(t, -1) for i, t in enumerate(rgb))
    return (out + m[..., None]).clamp(0, 1)


def ste01(x):
    return x + (x.clamp(0, 1) - x).detach()


def rgb(out):
    h, s, v = out.unbind(-1)
    return hsv2rgb((h + 1) % 1, ste01(s), ste01(v.abs()))


@torch.no_grad()
def metrics(Ws, name, res=256):
    """Image MSE and node-map symmetry (mean |corr(map, mirrored map)| over non-constant nodes, per layer then over layers)."""
    x, t = inputs(res, Ws[0].device), target(name, Ws[0].device)
    out, F = forward(Ws, x)
    mse = ((rgb(out) - t) ** 2).mean((1, 2))
    M = F.reshape(*F.shape[:2], res, res, C).permute(0, 1, 4, 2, 3)
    M = M - M.mean((3, 4), keepdim=True)
    corr = (M * M.flip(4)).sum((3, 4)) / ((M * M).sum((3, 4)) + 1e-12)
    live = F.std(2) > 1e-5
    per_layer = torch.where(live, corr.abs(), torch.zeros_like(corr)).sum(2) / live.sum(2).clamp_min(1)
    per_layer = torch.where(live.any(2), per_layer, torch.full_like(per_layer, float("nan")))
    return mse, per_layer.nanmean(1), per_layer[:, :3].nanmean(1)
