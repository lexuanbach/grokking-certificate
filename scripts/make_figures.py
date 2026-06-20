#!/usr/bin/env python3
"""Generate manuscript figures from committed artifact state. Run: python scripts/make_figures.py"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                      # noqa: E402
from matplotlib.transforms import ScaledTranslation                   # noqa: E402
import numpy as np                                                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = os.path.dirname(HERE)
sys.path.insert(0, ARTIFACT)
from grok import provable as P                                       # noqa: E402

FIG = os.path.join(ARTIFACT, "figures")
os.makedirs(FIG, exist_ok=True)


def fig_provable():
    """One representative run: fast train fit, delayed test grok at t*, certificate crossing tau_B."""
    X, y, w_star, w0, Xte, P_N = P.make_problem(15, 90, seed=3, init_scale=12.0)
    lr, lam, gamma = 0.3, 0.01, 0.1
    W = P.gd_trajectory(X, y, w0, lam, lr, 6000)
    tl = P.train_loss(X, y, W)
    B = P.certificate(W, P_N)
    acc = P.test_accuracy(W, w_star, Xte, P_N, gamma)
    t_star, tau_B, s = P.closed_form_tstar(w0, Xte, P_N, gamma, lam, lr)
    t_cross = P.crossing_step(B, tau_B)
    k = np.arange(len(B))

    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.2))
    ax[0].plot(k, tl / tl[0], color="tab:blue", label="train loss (normalised)")
    ax[0].plot(k, acc, color="tab:green", label="test accuracy")
    ax[0].axvline(t_cross, color="tab:red", ls="--", lw=1, label="certificate crossing")
    ax[0].set_xscale("log"); ax[0].set_xlim(1, len(B))
    ax[0].set_xlabel("training step"); ax[0].set_ylabel("value")
    ax[0].set_title("(a) fast fit, delayed grok"); ax[0].legend(fontsize=7, loc="upper left")

    ax[1].plot(k, B, color="tab:purple", label=r"certificate $B(t)=\|P_N w(t)\|$")
    ax[1].axhline(tau_B, color="black", ls=":", lw=1, label=r"threshold $\tau_B$")
    ax[1].axvline(t_star, color="tab:green", ls="-", lw=1, alpha=0.6, label=r"empirical $t^\star$")
    ax[1].axvline(t_cross, color="tab:red", ls="--", lw=1, label="crossing")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlim(1, len(B))
    ax[1].set_xlabel("training step"); ax[1].set_ylabel(r"$\|P_N w(t)\|$")
    ax[1].set_title("(b) certificate crosses at $t^\\star$"); ax[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "provable.pdf")); plt.close(fig)
    print("wrote figures/provable.pdf")


def fig_empirical():
    import json
    path = os.path.join(ARTIFACT, "results", "empirical_traces.json")
    if not os.path.exists(path):
        print("empirical_traces.json absent; skipping empirical figure"); return
    tr = json.load(open(path))
    kind, d = next(iter(tr.items()))
    step = np.array(d["step"])
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.1), sharex=True)

    ax[0].plot(step, d["train_acc"], color="tab:blue", label="train acc")
    ax[0].plot(step, d["test_acc"], color="tab:green", label="test acc")
    ax[0].set_xscale("log"); ax[0].set_xlabel("step"); ax[0].set_ylabel("accuracy")
    ax[0].set_ylim(-0.05, 1.05); ax[0].set_title("(a) accuracy")
    ax[0].legend(fontsize=7, loc="center left")

    ax[1].plot(step, d["cert_orthog"], color="tab:purple", lw=1, label="certificate")
    ax[1].plot(step, d["weight_norm"], color="tab:gray", lw=1, ls=":", label="weight norm")
    ax[1].set_xscale("log"); ax[1].set_xlabel("step"); ax[1].set_ylabel("train-side signal")
    ax[1].set_title("(b) train-side signals")
    ax[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "empirical.pdf")); plt.close(fig)
    print("wrote figures/empirical.pdf")


def _load(name):
    import json
    p = os.path.join(ARTIFACT, "results", name)
    return json.load(open(p)) if os.path.exists(p) else None


def fig_provable_diag():
    """(a) predicted-vs-measured t* across the whole grid; (b) exact geometric null-space decay."""
    prov = _load("provable.json")
    if prov is None or "per_run" not in prov:
        print("provable.json per_run absent; skipping provdiag"); return
    pr = prov["per_run"]
    ta = np.array([r["t_acc50"] for r in pr]); cb = np.array([r["t_Bcross"] for r in pr])
    nm = np.array([r["t_normmin"] for r in pr]); lam = np.array([r["lam"] for r in pr])
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.3))
    lo, hi = 1, max(ta.max(), cb.max(), nm.max()) * 1.3
    ax[0].plot([lo, hi], [lo, hi], color="black", lw=1, ls="--", label="$y=x$")
    ax[0].scatter(ta, nm, s=18, color="tab:gray", alpha=0.5, label="weight-norm min")
    sc = ax[0].scatter(ta, cb, s=22, c=lam, cmap="viridis", label="certificate $B(t)$")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlim(lo, hi); ax[0].set_ylim(lo, hi)
    ax[0].set_xlabel("measured $t^\\star$ (test jump)"); ax[0].set_ylabel("predicted step")
    ax[0].set_title("(a) predicted vs.\\ measured $t^\\star$"); ax[0].legend(fontsize=7, loc="upper left")
    fig.colorbar(sc, ax=ax[0], label="$\\lambda$", fraction=0.046, pad=0.04)
    for lam_v, col in [(0.01, "tab:blue"), (0.02, "tab:orange")]:
        X, y, w_star, w0, Xte, P_N = P.make_problem(15, 90, seed=3, init_scale=12.0)
        W = P.gd_trajectory(X, y, w0, lam_v, 0.3, 6000); B = P.certificate(W, P_N)
        k = np.arange(len(B)); closed = (1 - 0.3 * lam_v) ** k * np.linalg.norm(P_N @ w0)
        ax[1].plot(k, B / B[0], color=col, lw=1.4, label=f"$B(t)$, $\\lambda={lam_v}$")
        ax[1].plot(k, closed / closed[0], color=col, lw=1, ls=":", label=f"$(1-\\eta\\lambda)^k$, $\\lambda={lam_v}$")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlim(1, 6000)
    ax[1].set_xlabel("training step"); ax[1].set_ylabel("$\\|P_N w(t)\\|$ (normalised)")
    ax[1].set_title("(b) exact geometric decay"); ax[1].legend(fontsize=6.5, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "provdiag.pdf")); plt.close(fig)
    print("wrote figures/provdiag.pdf")


def fig_scale_transfer():
    """(a) t* ~ 1/lambda on the transformer (two moduli); (b) cross-setting transfer of one threshold."""
    emp = _load("empirical.json"); feat = _load("feature_signal.json")
    if emp is None or feat is None:
        print("empirical/feature json absent; skipping scaletransfer"); return
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.3))
    def fit(wds, ts, lab, col, mk):
        wds = np.array(wds, float); ts = np.array(ts, float)
        m = (wds > 0) & (ts > 0); wds, ts = wds[m], ts[m]
        ax[0].scatter(wds, ts, s=20, color=col, marker=mk, label=lab)
        if len(set(wds)) >= 2:
            sl = np.polyfit(np.log(wds), np.log(ts), 1)[0]
            xs = np.array([wds.min(), wds.max()])
            b = np.polyfit(np.log(wds), np.log(ts), 1)[1]
            ax[0].plot(xs, np.exp(b) * xs ** sl, color=col, lw=1, ls="--")
            return sl
        return float("nan")
    ma = emp["modadd"]
    if ma.get("n_grokked") == ma.get("n_runs") and "wd_sweep" in ma and "seeds" in ma:
        wds53 = [w for w in ma["wd_sweep"] for _ in ma["seeds"]]    # 5 levels x seeds, all grokked
        s53 = fit(wds53, ma["tstars"], None, "tab:blue", "o")       # p=53 from the empirical sweep
    else:
        s53 = fit(feat["wds"], feat["tstars"], None, "tab:blue", "o")
    x59 = feat.get("xtask", {}).get("modular addition ($p=59$)", {})
    s59 = fit(x59.get("wds", []), x59.get("tstars", []), None, "tab:red", "s") if x59.get("wds") else float("nan")
    ax[0].scatter([], [], color="tab:blue", marker="o", label=f"$p{{=}}53$ (slope {s53:.2f})")
    if s59 == s59:
        ax[0].scatter([], [], color="tab:red", marker="s", label=f"$p{{=}}59$ (slope {s59:.2f})")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("weight decay $\\lambda$"); ax[0].set_ylabel("transition $t^\\star$")
    ax[0].set_title("(a) $t^\\star\\sim1/\\lambda$ on the transformer"); ax[0].legend(fontsize=7)

    xt = feat["xtask"]; labels, ge, we = [], [], []
    short = {"modular subtraction ($p=53$)": "sub\n$p$=53", "modular addition ($p=59$)": "add\n$p$=59",
             "wide transformer ($d{=}256$)": "wide\n$d$=256", "deep transformer (2-layer)": "deep\n2-layer",
             "modular multiplication ($p=53$)": "mul\n$p$=53"}
    for name, lab in short.items():
        d = xt.get(name, {})
        if d.get("n_grokked"):
            labels.append(lab); ge.append(d["transfer_err_gini"]); we.append(d["transfer_err_wnorm"])
    x = np.arange(len(labels)); w = 0.38
    ax[1].bar(x - w / 2, ge, w, color="tab:purple", label="Gini threshold (ours)")
    ax[1].bar(x + w / 2, we, w, color="tab:gray", label="weight-norm threshold")
    ax[1].set_yscale("log"); ax[1].set_xticks(x); ax[1].set_xticklabels(labels, fontsize=7)
    ax[1].set_ylabel("transfer error in $t^\\star$ (steps)")
    ax[1].set_title("(b) one threshold transfers across settings"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "scaletransfer.pdf")); plt.close(fig)
    print("wrote figures/scaletransfer.pdf")


def fig_detector():
    """(a) feature-formation timeline; (b) threshold-robustness basin; (c) anticipatory probe."""
    feat = _load("feature_signal.json"); tr = _load("feature_traces.json")
    if feat is None or tr is None:
        print("feature json/traces absent; skipping detector figure"); return
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.3))
    runs = tr["runs"]; r = next((x for x in runs if abs(x["wd"] - 0.5) < 1e-9), runs[0])
    step = np.array(r["step"]); thr = feat["single_threshold"]["fourier_gini"]
    a = ax[0]; a.plot(step, r["test_acc"], color="tab:green", label="test acc")
    a.plot(step, r["fourier_gini"], color="tab:purple", label="embed.\\ Fourier Gini")
    a2 = a.twinx(); a2.plot(step, r["weight_norm"], color="tab:gray", ls=":", lw=1, label="weight norm")
    a.axhline(thr, color="tab:purple", ls="--", lw=0.8, alpha=0.6)
    a.axvline(r["onset"], color="tab:olive", ls="-", lw=1, alpha=0.6, label="test onset")
    a.axvline(r["tstar"], color="tab:green", ls="-", lw=1, alpha=0.4, label="$t^\\star$")
    a.set_xlabel("step"); a.set_ylabel("accuracy / Gini"); a2.set_ylabel("weight norm")
    legend_shift = ScaledTranslation(1.0 / 2.54, 0, fig.dpi_scale_trans)
    a.set_title("(a) feature-formation timeline")
    a.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0, 1),
             bbox_transform=a.transAxes + legend_shift, borderaxespad=0.2)

    tb = feat["threshold_basin"]; th = [x["thr"] for x in tb["rows"]]; er = [x["mean_err"] for x in tb["rows"]]
    b = ax[1]; b.plot(th, er, color="tab:purple")
    b.axvspan(tb["basin_lo"], tb["basin_hi"], color="tab:purple", alpha=0.15, label="flat basin")
    b.axvline(tb["best_thr"], color="black", ls="--", lw=0.8, label=f"best $\\tau={tb['best_thr']}$")
    b.set_xlabel("fixed Gini threshold $\\tau$"); b.set_ylabel("mean $|$fire$-t^\\star|$ (steps)")
    b.set_title("(b) threshold robustness"); b.legend(fontsize=7)

    c = ax[2]; absl = feat["lead_vs_onset"]["fired_minus_onset"]; vell = feat["anticipatory"]["fired_minus_onset"]
    c.axhline(0, color="black", lw=0.8, ls="--")
    jitter = (np.arange(len(absl)) - len(absl) / 2) * 0.0
    c.scatter(np.full(len(absl), 0) + np.random.default_rng(0).normal(0, 0.05, len(absl)), absl,
              s=20, color="tab:gray", label="absolute Gini")
    c.scatter(np.full(len(vell), 1) + np.random.default_rng(1).normal(0, 0.05, len(vell)), vell,
              s=20, color="tab:purple", label="Gini velocity")
    c.set_xticks([0, 1]); c.set_xticklabels(["absolute\n(detector)", "velocity\n(probe)"], fontsize=7)
    c.set_ylabel("fire $-$ onset (steps)"); c.set_title("(c) coincident vs.\\ anticipatory")
    c.legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "detector.pdf")); plt.close(fig)
    print("wrote figures/detector.pdf")


if __name__ == "__main__":
    fig_provable()
    fig_empirical()
    fig_provable_diag()
    fig_scale_transfer()
    fig_detector()
