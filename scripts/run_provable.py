#!/usr/bin/env python3
"""Numerically verify the provable-grokking Proposition and the train-side certificate.

For a grid of (n, d, lambda, init_scale, seed) we run GD on the underdetermined ridge problem and check:
  (a) the null-space norm decays EXACTLY as (1-lr*lambda)^k  (max rel. error vs the closed form),
  (b) the train loss fits FAST while generalisation is DELAYED  (t_fit << t*),
  (c) the test-accuracy transition step t_acc50 matches the closed-form t*,
  (d) the certificate B(k)=||P_N w(k)|| crosses tau_B at the SAME step the test accuracy jumps,
      and beats baselines (raw weight-norm minimum, train-loss plateau) at forecasting t_acc50.

Writes results/provable.json and results/table_provable.tex.  Run: python scripts/run_provable.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = os.path.dirname(HERE)
sys.path.insert(0, ARTIFACT)
from grok import provable as P                                       # noqa: E402
from grok.stats import bootstrap_ci, paired_bootstrap_diff           # noqa: E402

RES = os.path.join(ARTIFACT, "results")
LR, STEPS, GAMMA = 0.3, 6000, 0.1
GRID = [(n, d, lam, sc) for n in (12, 20) for d in (60, 120)
        for lam in (0.01, 0.02) for sc in (8.0, 16.0)]
SEEDS = range(5)


def acc_cross(acc, level=0.5):
    """First step where accuracy rises above `level` (linear interp)."""
    above = np.where(acc >= level)[0]
    if len(above) == 0:
        return float(len(acc) - 1)
    k = above[0]
    if k == 0:
        return 0.0
    a0, a1 = acc[k - 1], acc[k]
    f = (level - a0) / (a1 - a0 + 1e-12)
    return (k - 1) + float(np.clip(f, 0, 1))


def main():
    rows = []
    for (n, d, lam, sc) in GRID:
        for seed in SEEDS:
            X, y, w_star, w0, Xte, P_N = P.make_problem(n, d, seed=seed, init_scale=sc)
            # Prop 1(b): the timescale separation needs sigma_min^2(X) >> lambda so the fit time
            # 1/(eta sigma_min^2) is far below the decay time 1/(eta lambda). Record the ratio.
            sigmin2 = float(np.linalg.svd(X, compute_uv=False)[-1] ** 2)
            W = P.gd_trajectory(X, y, w0, lam, LR, STEPS)
            tl = P.train_loss(X, y, W)
            B = P.certificate(W, P_N)
            acc = P.test_accuracy(W, w_star, Xte, P_N, GAMMA)
            t_star, tau_B, s = P.closed_form_tstar(w0, Xte, P_N, GAMMA, lam, LR)

            # (a) exact geometric null-space decay (restrict to the non-underflow range B_closed>1e-6)
            k = np.arange(len(B))
            B_closed = (1 - LR * lam) ** k * np.linalg.norm(P_N @ w0)
            m = B_closed > 1e-6
            rel_err_decay = float(np.max(np.abs(B[m] - B_closed[m]) / B_closed[m]))
            # (b) fast fit vs delayed generalisation: train-loss plateau = first step 99% of the way
            # from the initial to the asymptotic (final) train loss
            thr_fit = tl[-1] + 0.01 * (tl[0] - tl[-1])
            fit = np.where(tl <= thr_fit)[0]
            t_fit = float(fit[0]) if len(fit) else float(len(tl) - 1)
            # (c) measured transition vs closed-form t*
            t_acc50 = acc_cross(acc, 0.5)
            # (d) certificate crossing vs the actual transition; baselines
            t_Bcross = P.crossing_step(B, tau_B)
            t_normmin = float(np.argmin(np.linalg.norm(W, axis=1)))        # baseline: raw weight-norm minimum
            # baseline (reviewer): gradient-norm minimum -- a natural train-side scalar
            G = (W @ X.T - y[None, :]) @ X + lam * W                       # full gradient along the trajectory
            t_gradnorm = float(np.argmin(np.linalg.norm(G, axis=1)))
            rows.append(dict(n=n, d=d, lam=lam, sc=sc, seed=seed,
                             rel_err_decay=rel_err_decay, t_fit=t_fit, t_star=float(t_star),
                             t_acc50=float(t_acc50), t_Bcross=float(t_Bcross),
                             t_normmin=t_normmin, t_gradnorm=t_gradnorm,
                             sigmin2_over_lam=sigmin2 / lam,
                             grokked=bool(acc[-1] > 0.9 and acc[0] < 0.6)))

    R = [r for r in rows if r["grokked"]]
    n_grok = len(R)
    err_cert = np.array([abs(r["t_Bcross"] - r["t_acc50"]) for r in R])
    err_norm = np.array([abs(r["t_normmin"] - r["t_acc50"]) for r in R])
    err_grad = np.array([abs(r["t_gradnorm"] - r["t_acc50"]) for r in R])
    err_plateau = np.array([abs(r["t_fit"] - r["t_acc50"]) for r in R])   # train-loss plateau predicts t_fit
    rel_cert = np.array([abs(r["t_Bcross"] - r["t_acc50"]) / r["t_acc50"] for r in R])
    rel_star = np.array([abs(r["t_star"] - r["t_acc50"]) / r["t_acc50"] for r in R])
    d_cn = paired_bootstrap_diff(err_norm, err_cert)
    d_cp = paired_bootstrap_diff(err_plateau, err_cert)
    d_cg = paired_bootstrap_diff(err_grad, err_cert)

    summary = dict(
        lr=LR, steps=STEPS, gamma=GAMMA, n_configs=len(GRID), n_seeds=len(list(SEEDS)),
        n_grokked=n_grok,
        max_rel_err_nullspace_decay=float(max(r["rel_err_decay"] for r in rows)),
        min_sigmin2_over_lam=float(min(r["sigmin2_over_lam"] for r in rows)),
        median_t_fit=float(np.median([r["t_fit"] for r in R])),
        median_t_acc50=float(np.median([r["t_acc50"] for r in R])),
        closedform_tstar_rel_err=dict(zip(("mean", "lo", "hi"), bootstrap_ci(rel_star))),
        certificate_abs_err_steps=dict(zip(("mean", "lo", "hi"), bootstrap_ci(err_cert))),
        certificate_rel_err=dict(zip(("mean", "lo", "hi"), bootstrap_ci(rel_cert))),
        normmin_abs_err_steps=dict(zip(("mean", "lo", "hi"), bootstrap_ci(err_norm))),
        gradnorm_abs_err_steps=dict(zip(("mean", "lo", "hi"), bootstrap_ci(err_grad))),
        plateau_abs_err_steps=dict(zip(("mean", "lo", "hi"), bootstrap_ci(err_plateau))),
        certificate_beats_normmin=dict(zip(("diff", "lo", "hi", "p"), d_cn)),
        certificate_beats_plateau=dict(zip(("diff", "lo", "hi", "p"), d_cp)),
        certificate_beats_gradnorm=dict(zip(("diff", "lo", "hi", "p"), d_cg)),
    )
    # per-run rows (grokked) for the predicted-vs-measured t* scatter figure
    summary["per_run"] = [{"lam": r["lam"], "t_acc50": r["t_acc50"], "t_Bcross": r["t_Bcross"],
                           "t_normmin": r["t_normmin"]} for r in R]
    os.makedirs(RES, exist_ok=True)
    json.dump(summary, open(os.path.join(RES, "provable.json"), "w"), indent=2)

    with open(os.path.join(RES, "table_provable.tex"), "w") as f:
        ce, nm, pl = summary["certificate_abs_err_steps"], summary["normmin_abs_err_steps"], summary["plateau_abs_err_steps"]
        gn = summary["gradnorm_abs_err_steps"]
        f.write("\\begin{tabular}{lccc}\n\\toprule\n")
        f.write("Forecaster of $t^\\star$ (test-accuracy jump) & abs.\\ error (steps) & 95\\% CI & train-side? \\\\\n\\midrule\n")
        f.write(f"Certificate $B(t)=\\lVert P_N w(t)\\rVert$ (ours) & {ce['mean']:.0f} & [{ce['lo']:.0f}, {ce['hi']:.0f}] & yes \\\\\n")
        f.write(f"Raw weight-norm minimum & {nm['mean']:.0f} & [{nm['lo']:.0f}, {nm['hi']:.0f}] & yes \\\\\n")
        f.write(f"Gradient-norm minimum & {gn['mean']:.0f} & [{gn['lo']:.0f}, {gn['hi']:.0f}] & yes \\\\\n")
        f.write(f"Train-loss plateau & {pl['mean']:.0f} & [{pl['lo']:.0f}, {pl['hi']:.0f}] & yes \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    print(f"grokked configs: {n_grok}/{len(rows)}")
    print(f"(a) max rel err of null-space decay vs (1-lr*lam)^k = {summary['max_rel_err_nullspace_decay']:.2e}")
    print(f"(b) median t_fit={summary['median_t_fit']:.0f}  <<  median t_acc50={summary['median_t_acc50']:.0f}")
    print(f"(c) closed-form t* rel err = {summary['closedform_tstar_rel_err']['mean']:.3f} "
          f"CI[{summary['closedform_tstar_rel_err']['lo']:.3f},{summary['closedform_tstar_rel_err']['hi']:.3f}]")
    print(f"(d) certificate abs err = {ce['mean']:.0f} steps CI[{ce['lo']:.0f},{ce['hi']:.0f}]; "
          f"norm-min {nm['mean']:.0f}; plateau {pl['mean']:.0f}")
    print(f"    certificate beats norm-min by {d_cn[0]:.0f} steps (p={d_cn[3]:.3f}); "
          f"beats plateau by {d_cp[0]:.0f} (p={d_cp[3]:.3f}); beats grad-norm by {d_cg[0]:.0f} "
          f"(p={d_cg[3]:.3f}), grad-norm err {summary['gradnorm_abs_err_steps']['mean']:.0f}")
    print("wrote results/provable.json + table_provable.tex")


if __name__ == "__main__":
    main()
