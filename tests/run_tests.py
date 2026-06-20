#!/usr/bin/env python3
"""Plain-assert test suite (no pytest). Covers the provable-core invariants (null-space projector,
exact geometric decay, fast-fit/delayed-generalisation, closed-form t*, certificate crossing) and the
empirical helpers (gradient-orthogonal certificate bounds, orthonormal gradient sketch)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grok import provable as P                                       # noqa: E402

N = 0


def check(name, cond, info=""):
    global N
    N += 1
    assert cond, f"FAIL: {name} :: {info}"
    print(f"  ok: {name}")


def test_nullspace_projector():
    X, y, w_star, w0, Xte, P_N = P.make_problem(12, 60, seed=0)
    check("P_N annihilates row space (P_N X^T = 0)", np.allclose(P_N @ X.T, 0, atol=1e-8))
    check("P_N is idempotent", np.allclose(P_N @ P_N, P_N, atol=1e-8))
    check("w_star lies in row space (P_N w_star = 0)", np.allclose(P_N @ w_star, 0, atol=1e-8))
    check("init is pure null-space memorisation (X w0 = 0)", np.allclose(X @ w0, 0, atol=1e-8))


def test_exact_decay():
    X, y, w_star, w0, Xte, P_N = P.make_problem(20, 120, seed=1, init_scale=10.0)
    lr, lam = 0.3, 0.02
    W = P.gd_trajectory(X, y, w0, lam, lr, 1500)
    B = P.certificate(W, P_N)
    k = np.arange(len(B))
    B_closed = (1 - lr * lam) ** k * np.linalg.norm(P_N @ w0)
    m = B_closed > 1e-6
    rel = np.max(np.abs(B[m] - B_closed[m]) / B_closed[m])
    check("null-space norm follows (1-lr*lam)^k exactly", rel < 1e-6, f"rel err {rel:.2e}")


def test_fast_fit_delayed_generalisation():
    X, y, w_star, w0, Xte, P_N = P.make_problem(20, 120, seed=2, init_scale=12.0)
    lr, lam, gamma = 0.3, 0.01, 0.1
    W = P.gd_trajectory(X, y, w0, lam, lr, 6000)
    tl = P.train_loss(X, y, W)
    acc = P.test_accuracy(W, w_star, Xte, P_N, gamma)
    thr_fit = tl[-1] + 0.01 * (tl[0] - tl[-1])
    t_fit = np.where(tl <= thr_fit)[0][0]
    t_grok = np.where(acc >= 0.5)[0][0]
    check("train fits fast", t_fit < 100, f"t_fit={t_fit}")
    check("generalisation is delayed (t_fit << t_grok)", t_grok > 5 * t_fit, f"t_fit={t_fit}, t_grok={t_grok}")
    check("starts at low test acc, ends high (grokks)", acc[0] < 0.6 and acc[-1] > 0.9,
          f"acc {acc[0]:.2f}->{acc[-1]:.2f}")


def test_certificate_predicts_tstar():
    errs = []
    for seed in range(8):
        X, y, w_star, w0, Xte, P_N = P.make_problem(15, 90, seed=seed, init_scale=10.0)
        lr, lam, gamma = 0.3, 0.015, 0.1
        W = P.gd_trajectory(X, y, w0, lam, lr, 6000)
        acc = P.test_accuracy(W, w_star, Xte, P_N, gamma)
        B = P.certificate(W, P_N)
        t_star, tau_B, s = P.closed_form_tstar(w0, Xte, P_N, gamma, lam, lr)
        if not (acc[0] < 0.6 and acc[-1] > 0.9):
            continue
        t_acc50 = np.where(acc >= 0.5)[0][0]
        t_cross = P.crossing_step(B, tau_B)
        errs.append(abs(t_cross - t_acc50))
    errs = np.array(errs)
    check("certificate crossing predicts t* within 10 steps (mean)", errs.mean() < 10,
          f"mean abs err {errs.mean():.1f} over {len(errs)} runs")


def test_crossing_step_helper():
    v = np.array([10.0, 8.0, 4.0, 2.0, 1.0])
    c = P.crossing_step(v, 3.0)             # between idx 2 (4.0) and 3 (2.0)
    check("crossing_step interpolates in the right interval", 2.0 <= c <= 3.0, f"c={c}")
    check("crossing_step returns last idx if never crosses", P.crossing_step(v, 0.5) == 4.0)


def test_empirical_helpers():
    import torch
    from grok import empirical as Emp
    model = Emp.ParityMLP(8, width=16)
    theta = Emp.flat_params(model)
    g = torch.randn(theta.numel())
    basis = Emp.update_grad_basis(g, None)
    check("first gradient -> unit-norm 1-row basis", abs(float(basis.norm()) - 1.0) < 1e-5 and basis.shape[0] == 1)
    basis = Emp.update_grad_basis(torch.randn(theta.numel()), basis)
    gram = (basis @ basis.t()).numpy()
    check("gradient sketch stays orthonormal", np.allclose(gram, np.eye(len(gram)), atol=1e-4))
    orth, total = Emp.grad_orthog_norm(model, basis)
    check("orthogonal-component norm <= total weight norm", orth <= total + 1e-5, f"{orth} vs {total}")


def main():
    for t in [test_nullspace_projector, test_exact_decay, test_fast_fit_delayed_generalisation,
              test_certificate_predicts_tstar, test_crossing_step_helper, test_empirical_helpers]:
        t()
    print(f"\n{N}/{N} passed")


if __name__ == "__main__":
    main()
