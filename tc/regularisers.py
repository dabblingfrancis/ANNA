"""Teacher contraction (TC) and the paper's UFO (selective intercomponent autoencoder)."""
import math
import torch
import torch.nn.functional as Fn


def topk_schedule(k_first, k_last, L):
    """Neighbours per layer, geometric from k_first (layer 1) to k_last (last layer)."""
    return [round(math.exp(math.log(k_first) + l / max(1, L - 1) * (math.log(k_last) - math.log(k_first)))) for l in range(L)]


def tc_terms(F, Ft, ks, all_layers=False, anchors=512, pool=1024, floor=0.25):
    """F, Ft: student / teacher activations [S, L, n, C]. Returns contraction and variance floor, each [S].
    Each anchor's ks[l] nearest pool samples by teacher cosine (no gradient); the student's L2-normalised activations of
    those pairs are pulled together. all_layers: rank neighbours once on all layers' teacher activations concatenated."""
    S, L, n, C = F.shape
    idx = torch.randperm(n, device=F.device)[:pool]
    anc = idx[:anchors]
    Sn = Fn.normalize(F, dim=-1, eps=1e-8)
    with torch.no_grad():
        Tn = Fn.normalize(Ft, dim=-1, eps=1e-8)
        if all_layers:
            Tc = Fn.normalize(Tn.permute(0, 2, 1, 3).reshape(S, n, L * C), dim=-1, eps=1e-8)
            sim_all = Tc[:, anc] @ Tc[:, idx].transpose(1, 2)
    con = 0.0
    for l in range(L):
        with torch.no_grad():
            sim = sim_all.clone() if all_layers else Tn[:, l, anc] @ Tn[:, l, idx].transpose(1, 2)
            sim[:, torch.arange(anchors), torch.arange(anchors)] = -2.0
            nb = idx[sim.topk(min(ks[l], pool - 1), dim=2).indices]
        a = Sn[:, l, anc]
        b = torch.gather(Sn[:, l], 1, nb.reshape(S, -1, 1).expand(-1, -1, C)).reshape(S, anchors, -1, C)
        con = con + ((a[:, :, None] - b) ** 2).sum(-1).mean((1, 2))
    return con / L, Fn.relu(floor - F.std(2, unbiased=False)).mean((1, 2))


class UFO(torch.nn.Module):
    """One autoencoder per seed over every pixel's z-scored layer vector + layer one-hot (bottleneck 4).
    Network update: reconstruction error with the AE frozen. AE update: only the best-reconstructed fraction s of samples."""

    def __init__(self, layers_per_seed):
        """layers_per_seed: per seed, the 4 nn.Linear layers (created right after that seed's CPPN init)."""
        super().__init__()
        self.W = torch.nn.ParameterList([torch.nn.Parameter(torch.stack([ls[k].weight.detach().t() for ls in layers_per_seed]))
                                         for k in range(4)])
        self.B = torch.nn.ParameterList([torch.nn.Parameter(torch.stack([ls[k].bias.detach()[None] for ls in layers_per_seed]))
                                         for k in range(4)])

    @staticmethod
    def new_layers(L, C, hidden=64, bottleneck=4):
        return [torch.nn.Linear(C + L, hidden), torch.nn.Linear(hidden, bottleneck), torch.nn.Linear(bottleneck, hidden), torch.nn.Linear(hidden, C)]

    @staticmethod
    def ae(x, W, B):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = Fn.silu(x @ W[0] + B[0]) @ W[1] + B[1]
            x = Fn.silu(x @ W[2] + B[2]) @ W[3] + B[3]
        return x.float()

    @staticmethod
    def terms(F, k, W, B):
        """F [S, L, n, C]; k: 0-d tensor, samples per layer the AE trains on; W, B: the AE's parameters (passed explicitly so
        torch.compile keeps their gradients). -> (network's reconstruction error [S], AE loss [S])."""
        S, L, n, C = F.shape
        Z = (F - F.mean(2, keepdim=True)) / F.std(2, keepdim=True, unbiased=False).clamp_min(1e-6)
        R = Z.reshape(S, L * n, C)
        meta = torch.eye(L, device=F.device).repeat_interleave(n, 0)[None].expand(S, -1, -1)
        errA = (UFO.ae(torch.cat([meta, R], -1), [w.detach() for w in W], [b.detach() for b in B]) - R) ** 2
        pv = errA.detach().sum(-1).reshape(S, L, n)
        thr = pv.sort(2).values.gather(2, (k - 1).view(1, 1, 1).expand(S, L, 1))
        mask = (pv <= thr).float().reshape(S, L * n, 1)
        errB = (UFO.ae(torch.cat([meta, R.detach()], -1), W, B) - R.detach()) ** 2
        return errA.mean((1, 2)), (errB * mask).sum((1, 2)) / (mask.sum((1, 2)) * C)
