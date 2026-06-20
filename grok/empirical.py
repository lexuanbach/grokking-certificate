"""Empirical grokking testbeds + train-side forecasters of the transition step t*.

Two canonical testbeds:
  * modular addition (a+b mod p) with a 1-layer transformer  (Power et al. 2022; Nanda et al. 2023),
  * k-sparse parity with a 1-hidden-layer MLP.

We log, every eval step, train/test accuracy and several TRAIN-SIDE forecasters of t* (the test-accuracy
jump). Forecasters never see test labels or t*:
  weight_norm        -- total parameter L2 norm (omnigrok-style critical-norm signal),
  grad_orthog_norm   -- our certificate's nonlinear analog: the norm of the parameter component
                        ORTHOGONAL to the span of recent train-gradient directions (the part of the
                        weights first-order-invisible to the train loss -- the analogue of ||P_N w||),
  train_loss         -- for the train-loss-plateau baseline.
"""
import numpy as np
import torch
import torch.nn as nn


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


# ----------------------------- modular addition -----------------------------
class ModAddTransformer(nn.Module):
    """Minimal 1-layer transformer: tokens [a, b] -> predict (a+b) mod p at the last position."""
    def __init__(self, p, d_model=128, n_heads=4, d_mlp=512):
        super().__init__()
        self.p = p
        self.embed = nn.Embedding(p, d_model)
        self.pos = nn.Parameter(torch.zeros(2, d_model))
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_mlp), nn.GELU(), nn.Linear(d_mlp, d_model))
        self.ln2 = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, p, bias=False)

    def forward(self, ab):                       # ab: (B, 2) integer tokens
        x = self.embed(ab) + self.pos[None, :, :]
        a, _ = self.attn(x, x, x, need_weights=False)
        x = self.ln1(x + a)
        x = self.ln2(x + self.mlp(x))
        return self.unembed(x[:, -1, :])         # logits at last position -> (B, p)


class ModAddTransformerDeep(nn.Module):
    """Two-layer variant of ModAddTransformer (same embed/unembed interface), used to test whether the
    weight-only Gini detector and its single threshold transfer across DEPTH, not just across tasks."""
    def __init__(self, p, d_model=128, n_heads=4, d_mlp=512):
        super().__init__()
        self.p = p
        self.embed = nn.Embedding(p, d_model)
        self.pos = nn.Parameter(torch.zeros(2, d_model))
        self.attn1 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln1a = nn.LayerNorm(d_model)
        self.mlp1 = nn.Sequential(nn.Linear(d_model, d_mlp), nn.GELU(), nn.Linear(d_mlp, d_model))
        self.ln1b = nn.LayerNorm(d_model)
        self.attn2 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2a = nn.LayerNorm(d_model)
        self.mlp2 = nn.Sequential(nn.Linear(d_model, d_mlp), nn.GELU(), nn.Linear(d_mlp, d_model))
        self.ln2b = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, p, bias=False)

    def forward(self, ab):
        x = self.embed(ab) + self.pos[None, :, :]
        a, _ = self.attn1(x, x, x, need_weights=False); x = self.ln1a(x + a); x = self.ln1b(x + self.mlp1(x))
        a, _ = self.attn2(x, x, x, need_weights=False); x = self.ln2a(x + a); x = self.ln2b(x + self.mlp2(x))
        return self.unembed(x[:, -1, :])


def modop_data(p, op, train_frac, seed=0):
    """Binary modular-arithmetic task (a op b) mod p, op in {add, sub, mul}. `add` reproduces the
    canonical modular-addition testbed; `sub` is a second abelian-group task (same additive Fourier
    structure), `mul` a different group (the multiplicative group on the nonzero residues), used to map
    the reach of the embedding-Fourier detector beyond a single task."""
    rng = np.random.default_rng(seed)
    ab = np.array([(a, b) for a in range(p) for b in range(p)])
    if op == "add":
        lab = (ab[:, 0] + ab[:, 1]) % p
    elif op == "sub":
        lab = (ab[:, 0] - ab[:, 1]) % p
    elif op == "mul":
        lab = (ab[:, 0] * ab[:, 1]) % p
    else:
        raise ValueError(f"unknown op {op!r}")
    perm = rng.permutation(len(ab))
    n_tr = int(train_frac * len(ab))
    tr, te = perm[:n_tr], perm[n_tr:]
    return (torch.tensor(ab[tr]), torch.tensor(lab[tr]),
            torch.tensor(ab[te]), torch.tensor(lab[te]))


def modadd_data(p, train_frac, seed=0):
    """Backward-compatible alias for the modular-addition testbed."""
    return modop_data(p, "add", train_frac, seed=seed)


# ----------------------------- sparse parity -----------------------------
class ParityMLP(nn.Module):
    def __init__(self, d, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, 2))

    def forward(self, x):
        return self.net(x)


def parity_data(d, k, n_train, n_test, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(d, k, replace=False)
    def make(m):
        X = rng.integers(0, 2, (m, d)).astype(np.float32) * 2 - 1     # +-1
        y = (X[:, idx] < 0).sum(1) % 2                                # parity of the k bits
        return torch.tensor(X), torch.tensor(y)
    Xtr, ytr = make(n_train); Xte, yte = make(n_test)
    return Xtr, ytr, Xte, yte


# ----------------------------- shared utilities -----------------------------
@torch.no_grad()
def accuracy(model, X, y, dev, bs=4096):
    model.eval()
    correct = 0
    for i in range(0, len(X), bs):
        logits = model(X[i:i + bs].to(dev))
        correct += (logits.argmax(-1).cpu() == y[i:i + bs]).sum().item()
    return correct / len(X)


def flat_params(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def grad_orthog_norm(model, grad_basis):
    """||theta - proj_{span(grad_basis)} theta||: weight norm orthogonal to the train-gradient span.

    grad_basis: (r, P) orthonormal rows spanning recent train-gradient directions. This is the
    nonlinear analogue of the provable certificate ||P_N w|| (the null space is exactly the subspace
    where the train gradient vanishes). Returns total norm too for the omnigrok baseline.
    """
    theta = flat_params(model).cpu()
    total = float(theta.norm())
    if grad_basis is None or grad_basis.shape[0] == 0:
        return total, total
    grad_basis = grad_basis.cpu()
    coeffs = grad_basis @ theta                  # (r,)
    proj = grad_basis.t() @ coeffs               # component IN the gradient span
    orth = float((theta - proj).norm())
    return orth, total


def update_grad_basis(grad_vec, basis, max_rank=64):
    """Incremental orthonormal sketch of the train-gradient span (Gram-Schmidt, capped rank)."""
    g = grad_vec / (grad_vec.norm() + 1e-12)
    if basis is None:
        return g[None, :]
    coeffs = basis @ g
    residual = g - basis.t() @ coeffs
    rn = residual.norm()
    if rn < 1e-6 or basis.shape[0] >= max_rank:   # already represented, or full
        return basis
    return torch.cat([basis, (residual / rn)[None, :]], 0)


# ------------------- weight-only, label-free feature-formation signals -------------------
# The null-space certificate does NOT transfer to transformers (the memorization is restructured,
# not a fixed blob that decays). The right object is FEATURE FORMATION: as the cyclic Fourier
# features form, the token-embedding matrix's per-frequency power spectrum CONCENTRATES. These
# signals are computed from the embedding/unembedding WEIGHTS ALONE -- no labels, logits, held-out
# set, or t* -- so they are train-side and non-leaky, like the provable certificate.
def _fourier_power(W):
    """W (p x d) real -> power per non-DC token-frequency = sum_channels |rfft_token(W)|^2."""
    Wc = W - W.mean(0, keepdims=True)
    return (np.abs(np.fft.rfft(Wc, axis=0)) ** 2).sum(1)[1:]     # drop DC


def _gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    if x.sum() <= 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)        # concentration of the spectrum


def _topk_frac(power, k=5):
    p = np.sort(power)[::-1]
    return float(p[:k].sum() / (p.sum() + 1e-12))


def _eff_rank(W):
    Wc = W - W.mean(0, keepdims=True)
    s = np.linalg.svd(Wc, compute_uv=False); s = s[s > 1e-12]
    return float((s.sum() ** 2) / ((s ** 2).sum() + 1e-12))      # participation ratio


def weight_feature_signals(model):
    """Label-free feature-formation signals from the embedding (E) and unembedding (U) weights."""
    Emb = model.embed.weight.detach().cpu().numpy()
    Un = model.unembed.weight.detach().cpu().numpy()
    pe = _fourier_power(Emb)
    return {"fourier_gini": _gini(pe), "topk_fourier_frac": _topk_frac(pe, 5),
            "embed_eff_rank": _eff_rank(Emb), "unembed_topk_frac": _topk_frac(_fourier_power(Un), 5)}
