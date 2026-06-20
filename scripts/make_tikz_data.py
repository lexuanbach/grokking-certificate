#!/usr/bin/env python3
"""Export the data behind every manuscript figure as plain .dat tables (+ a few scalar \\def's), so the
figures can be drawn natively with pgfplots/TikZ in the document font instead of imported as PDFs. Reads
the same committed artifact state as make_figures.py and writes manuscript/figures/tk_*.dat and
tk_scalars.tex. Run: python3 scripts/make_tikz_data.py"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = os.path.dirname(HERE)
sys.path.insert(0, ARTIFACT)
from grok import provable as P                                       # noqa: E402

FIG = os.path.join(ARTIFACT, "figures")
RES = os.path.join(ARTIFACT, "results")
os.makedirs(FIG, exist_ok=True)
DEFS = []


def _def(name, val):
    DEFS.append(f"\\def\\{name}{{{val}}}")


def _dat(name, header, rows):
    with open(os.path.join(FIG, name), "w") as f:
        f.write("# " + header + "\n")
        for r in rows:
            f.write(" ".join(f"{x:.6g}" for x in r) + "\n")


def _load(n):
    p = os.path.join(RES, n)
    return json.load(open(p)) if os.path.exists(p) else None


def _sub(x, n=200):
    x = np.asarray(x)
    if len(x) <= n:
        return np.arange(len(x))
    return np.unique(np.linspace(0, len(x) - 1, n).astype(int))


def provable():
    X, y, w_star, w0, Xte, P_N = P.make_problem(15, 90, seed=3, init_scale=12.0)
    lr, lam, gamma = 0.3, 0.01, 0.1
    W = P.gd_trajectory(X, y, w0, lam, lr, 6000)
    tl = P.train_loss(X, y, W); B = P.certificate(W, P_N)
    acc = P.test_accuracy(W, w_star, Xte, P_N, gamma)
    t_star, tau_B, s = P.closed_form_tstar(w0, Xte, P_N, gamma, lam, lr)
    t_cross = P.crossing_step(B, tau_B)
    k = np.arange(len(B)); ix = _sub(k)
    ix = ix[k[ix] >= 1]
    _dat("tk_provable.dat", "k trainloss_n testacc B",
         [(k[i], tl[i] / tl[0], acc[i], B[i]) for i in ix])
    _def("provTcross", f"{t_cross:.3f}"); _def("provTauB", f"{tau_B:.6g}")
    _def("provTstarF", f"{t_star:.3f}")


def provdiag():
    prov = _load("provable.json"); pr = prov["per_run"]
    _dat("tk_provdiag_scatter.dat", "tacc tbcross tnormmin lambda",
         [(r["t_acc50"], r["t_Bcross"], r["t_normmin"], r["lam"]) for r in pr])
    cols = []
    for lam in (0.01, 0.02):
        X, y, w_star, w0, Xte, P_N = P.make_problem(15, 90, seed=3, init_scale=12.0)
        W = P.gd_trajectory(X, y, w0, lam, 0.3, 6000); B = P.certificate(W, P_N)
        k = np.arange(len(B)); closed = (1 - 0.3 * lam) ** k * np.linalg.norm(P_N @ w0)
        cols.append((B / B[0], closed / closed[0]))
    k = np.arange(len(cols[0][0])); ix = _sub(k); ix = ix[k[ix] >= 1]
    _dat("tk_provdiag_decay.dat", "k B001 C001 B002 C002",
         [(k[i], cols[0][0][i], cols[0][1][i], cols[1][0][i], cols[1][1][i]) for i in ix])


def empirical():
    tr = _load("empirical_traces.json")
    if not tr:
        return
    d = tr.get("modular addition") or list(tr.values())[0]
    step = np.array(d["step"]); ix = _sub(step)
    _dat("tk_empirical.dat", "step trainacc testacc cert wnorm",
         [(step[i], d["train_acc"][i], d["test_acc"][i], d["cert_orthog"][i], d["weight_norm"][i]) for i in ix])


def scaletransfer():
    emp = _load("empirical.json"); feat = _load("feature_signal.json")
    ma = emp["modadd"]
    if ma.get("n_grokked") == ma.get("n_runs"):
        wds53 = [w for w in ma["wd_sweep"] for _ in ma["seeds"]]
    else:
        wds53 = feat["wds"]
    ts53 = ma["tstars"]
    _dat("tk_scale53.dat", "lambda tstar", sorted(zip(wds53, ts53)))
    def _fitline(name, wds, ts):
        wds = np.asarray(wds, float); ts = np.asarray(ts, float)
        sl, b = np.polyfit(np.log(wds), np.log(ts), 1)
        xs = np.array([wds.min(), wds.max()])
        _dat(name, "lambda tstar_fit", list(zip(xs, np.exp(b) * xs ** sl)))
        return sl
    x59 = feat["xtask"].get("modular addition ($p=59$)", {})
    if x59.get("wds"):
        _dat("tk_scale59.dat", "lambda tstar", sorted(zip(x59["wds"], x59["tstars"])))
        s59 = _fitline("tk_scale59_fit.dat", x59["wds"], x59["tstars"])
        _def("scaleSlopeFiftyNine", f"{s59:.2f}")
    s53 = _fitline("tk_scale53_fit.dat", wds53, ts53)
    _def("scaleSlopeFiftyThree", f"{s53:.2f}")
    # transfer bars: index, gini-err, wnorm-err  (calibration + 5 held-out settings)
    short = {"modular subtraction ($p=53$)": "sub 53", "modular addition ($p=59$)": "add 59",
             "wide transformer ($d{=}256$)": "wide", "deep transformer (2-layer)": "deep",
             "modular multiplication ($p=53$)": "mul 53"}
    rows = []; labels = ["calib"]
    rows.append((0, feat["abs_loo"]["fourier_gini"]["mean"], feat["abs_loo"]["weight_norm"]["mean"]))
    for i, (name, lab) in enumerate(short.items(), start=1):
        d = feat["xtask"].get(name, {})
        if d.get("n_grokked"):
            rows.append((i, d["transfer_err_gini"], d["transfer_err_wnorm"])); labels.append(lab)
    _dat("tk_transfer.dat", "idx ginierr wnormerr", rows)
    _def("transferLabels", ",".join(labels))


def detector():
    feat = _load("feature_signal.json"); tr = _load("feature_traces.json")
    runs = tr["runs"]; r = next((x for x in runs if abs(x["wd"] - 0.5) < 1e-9), runs[0])
    step = np.array(r["step"])
    _dat("tk_detector_timeline.dat", "step testacc gini wnorm",
         [(step[i], r["test_acc"][i], r["fourier_gini"][i], r["weight_norm"][i]) for i in range(len(step))])
    _def("detThr", f"{feat['single_threshold']['fourier_gini']:.4f}")
    _def("detOnset", f"{r['onset']:.0f}"); _def("detTstar", f"{r['tstar']:.0f}")
    tb = feat["threshold_basin"]
    _dat("tk_detector_basin.dat", "thr meanerr", [(x["thr"], x["mean_err"]) for x in tb["rows"]])
    _def("detBestThr", f"{tb['best_thr']:.3f}")
    _def("detBasinLo", f"{tb['basin_lo']:.3f}"); _def("detBasinHi", f"{tb['basin_hi']:.3f}")
    absl = feat["lead_vs_onset"]["fired_minus_onset"]; vell = feat["anticipatory"]["fired_minus_onset"]
    n = max(len(absl), len(vell))
    rows = []
    for i in range(n):
        a = absl[i] if i < len(absl) else ""
        v = vell[i] if i < len(vell) else ""
        rows.append((a if a != "" else float("nan"), v if v != "" else float("nan")))
    _dat("tk_detector_lead.dat", "absolute velocity",
         [(x[0], x[1]) for x in rows])


def main():
    provable(); provdiag(); empirical(); scaletransfer(); detector()
    with open(os.path.join(FIG, "tk_scalars.tex"), "w") as f:
        f.write("% AUTO-GENERATED by make_tikz_data.py\n" + "\n".join(DEFS) + "\n")
    print(f"wrote {len([n for n in os.listdir(FIG) if n.startswith('tk_')])} tk_* files to figures/")


if __name__ == "__main__":
    main()
