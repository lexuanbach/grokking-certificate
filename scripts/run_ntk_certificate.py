#!/usr/bin/env python3
"""PROOF OF CONCEPT (AAAI upgrade attempt): does an empirical-NTK null-space certificate forecast the
transformer grokking transition better than weight norm?

The provable certificate is ||P_N w|| with P_N the projector onto Null(X) = null space of the (linear)
training Jacobian. The faithful nonlinear analogue is the energy of the weight change since init that
lies in the null space of the EMPIRICAL training Jacobian J_S (on a train subsample S):

    C(k) = || Delta_theta - J_S^T (J_S J_S^T)^{-1} J_S Delta_theta || ,   Delta_theta = theta_k - theta_0,

i.e. the part of what the network has learned that is first-order INVISIBLE to the training outputs --
the nonlinear "memorization" component. We log C(k), its fraction of ||Delta_theta||, weight norm, and
test accuracy on one representative grokking run, and check whether C has a feature (peak/crossing) that
locates t* better than weight norm. This decides whether the upgrade is worth a full sweep.

Writes results/ntk_poc.json.  Run: python3 scripts/run_ntk_certificate.py
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = os.path.dirname(HERE)
sys.path.insert(0, ARTIFACT)
from grok import empirical as E                                      # noqa: E402

RES = os.path.join(ARTIFACT, "results")


def jac_subset(model, Xs, dev):
    """Empirical training Jacobian J_S = d logits(Xs) / d theta, shape (|S|*p, P), on CPU."""
    params = [pp for pp in model.parameters()]
    logits = model(Xs.to(dev)).reshape(-1)          # (|S|*p,)
    rows = []
    for o in range(logits.numel()):
        g = torch.autograd.grad(logits[o], params, retain_graph=(o < logits.numel() - 1),
                                allow_unused=True)
        gv = torch.cat([(gi if gi is not None else torch.zeros_like(p)).reshape(-1)
                        for gi, p in zip(g, params)])
        rows.append(gv.detach().cpu())
    return torch.stack(rows)


def ntk_nullspace_energy(J, delta):
    """C = ||delta - J^T (J J^T)^{-1} J delta||  and its fraction of ||delta|| (CPU tensors)."""
    r = J @ delta                                   # (|S|*p,)
    G = J @ J.t()                                   # empirical-NTK Gram (|S|*p square)
    c = torch.linalg.solve(G + 1e-4 * torch.eye(G.shape[0]), r)
    proj_sq = float(r @ c)                          # energy of delta in the Jacobian row space
    total_sq = float(delta @ delta)
    cert = float(np.sqrt(max(total_sq - proj_sq, 0.0)))
    return cert, cert / (float(delta.norm()) + 1e-9)


def main(seed=0, wd=1.0, steps=7000, eval_every=250, n_sub=6):
    dev = E.device()
    torch.manual_seed(seed)
    p, train_frac = 53, 0.4
    Xtr, ytr, Xte, yte = E.modadd_data(p, train_frac, seed=seed)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(Xtr), n_sub, replace=False)
    Xs = Xtr[sub]
    model = E.ModAddTransformer(p).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd, betas=(0.9, 0.98))
    lossf = torch.nn.CrossEntropyLoss()
    Xtr_d, ytr_d = Xtr.to(dev), ytr.to(dev)
    theta0 = E.flat_params(model).cpu()
    log = {k: [] for k in ("step", "train_acc", "test_acc", "weight_norm", "ntk_cert", "ntk_frac")}
    for step in range(steps + 1):
        model.train(); opt.zero_grad()
        loss = lossf(model(Xtr_d), ytr_d)
        loss.backward(); opt.step()
        if step % eval_every == 0:
            theta = E.flat_params(model).cpu()
            J = jac_subset(model, Xs, dev)
            cert, frac = ntk_nullspace_energy(J, theta - theta0)
            log["step"].append(step)
            log["train_acc"].append(E.accuracy(model, Xtr, ytr, dev))
            log["test_acc"].append(E.accuracy(model, Xte, yte, dev))
            log["weight_norm"].append(float(theta.norm()))
            log["ntk_cert"].append(cert)
            log["ntk_frac"].append(frac)
            print(f"  step {step:5d}  train {log['train_acc'][-1]:.2f}  test {log['test_acc'][-1]:.2f}  "
                  f"wnorm {log['weight_norm'][-1]:7.1f}  ntk_cert {cert:8.2f}  frac {frac:.3f}", flush=True)
    for k in log:
        log[k] = np.array(log[k], float)
    ta, st = log["test_acc"], log["step"]
    tstar = float(st[np.where(ta >= 0.9)[0][0]]) if (ta[0] < 0.6 and ta.max() >= 0.9) else float("nan")

    def cross_decr(sig):     # first step the (post-peak) signal falls 50% from its max toward its min
        s = np.asarray(sig); hi, lo = s.max(), s.min()
        if hi - lo < 1e-9:
            return float(st[-1])
        idx = np.where(s <= hi - 0.5 * (hi - lo))[0]
        return float(st[idx[0]]) if len(idx) else float(st[-1])

    out = {"seed": seed, "wd": wd, "steps": steps, "n_sub": n_sub, "tstar": tstar,
           "series": {k: log[k].tolist() for k in log},
           "ntk_cert_crossing": cross_decr(log["ntk_cert"]),
           "ntk_frac_crossing": cross_decr(log["ntk_frac"]),
           "weight_norm_crossing": cross_decr(log["weight_norm"]),
           "ntk_cert_err": abs(cross_decr(log["ntk_cert"]) - tstar),
           "ntk_frac_err": abs(cross_decr(log["ntk_frac"]) - tstar),
           "weight_norm_err": abs(cross_decr(log["weight_norm"]) - tstar)}
    json.dump(out, open(os.path.join(RES, f"ntk_poc_s{n_sub}.json"), "w"), indent=2)
    print(f"\nt*={tstar}; crossings -> ntk_cert {out['ntk_cert_crossing']:.0f} (err {out['ntk_cert_err']:.0f}), "
          f"ntk_frac {out['ntk_frac_crossing']:.0f} (err {out['ntk_frac_err']:.0f}), "
          f"weight_norm {out['weight_norm_crossing']:.0f} (err {out['weight_norm_err']:.0f})")
    print("wrote results/ntk_poc.json")


if __name__ == "__main__":
    ns = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    main(n_sub=ns)
