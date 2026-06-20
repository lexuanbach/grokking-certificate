#!/usr/bin/env python3
"""Empirical arm: do train-side forecasters predict the grokking step t* on real testbeds?

Trains modular-addition transformers and sparse-parity MLPs (several seeds each) with weight decay,
logs train-side signals every eval step, and evaluates each forecaster's LEAVE-ONE-RUN-OUT prediction
of t* (the test-accuracy jump). No forecaster sees test labels or t*; thresholds are calibrated on the
OTHER runs only. Reports predicted-vs-actual t* abs error with bootstrap CIs + paired comparisons.

Usage: python scripts/run_empirical.py [--smoke]   (smoke = 1 seed, short, to confirm grokking)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = os.path.dirname(HERE)
sys.path.insert(0, ARTIFACT)
from grok import empirical as E                                      # noqa: E402
from grok.stats import bootstrap_ci, paired_bootstrap_diff           # noqa: E402

RES = os.path.join(ARTIFACT, "results")


def train_run(kind, seed, steps, eval_every, dev, wd=None):
    """Train one run; return dict of logged time series + measured t*. `wd` overrides weight decay."""
    torch.manual_seed(seed)
    if kind == "modadd":
        p, train_frac = 53, 0.4
        Xtr, ytr, Xte, yte = E.modadd_data(p, train_frac, seed=seed)
        model = E.ModAddTransformer(p).to(dev)
        wd, lr = (1.0 if wd is None else wd), 1e-3
    else:
        d, k = 30, 3
        Xtr, ytr, Xte, yte = E.parity_data(d, k, 600, 2000, seed=seed)
        model = E.ParityMLP(d, width=512).to(dev)
        wd, lr = (1.0 if wd is None else wd), 1e-3
    Xtr_d, ytr_d = Xtr.to(dev), ytr.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.98))
    lossf = torch.nn.CrossEntropyLoss()
    basis = None
    log = {k: [] for k in ("step", "train_acc", "test_acc", "train_loss", "weight_norm", "cert_orthog")}
    for step in range(steps + 1):
        model.train()
        opt.zero_grad()
        logits = model(Xtr_d)
        loss = lossf(logits, ytr_d)
        loss.backward()
        is_eval = step % eval_every == 0
        gvec = (torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()]).cpu()
                if is_eval else None)
        opt.step()
        if is_eval:
            basis = E.update_grad_basis(gvec, basis)
            cert, total = E.grad_orthog_norm(model, basis.to("cpu") if basis is not None else None)
            log["step"].append(step)
            log["train_acc"].append(E.accuracy(model, Xtr, ytr, dev))
            log["test_acc"].append(E.accuracy(model, Xte, yte, dev))
            log["train_loss"].append(float(loss.item()))
            log["weight_norm"].append(total)
            log["cert_orthog"].append(cert)
    for kk in log:
        log[kk] = np.array(log[kk], float)
    # measured t*: first eval step test_acc>=0.9 having started low (<0.6)
    ta = log["test_acc"]
    if ta[0] < 0.6 and ta.max() >= 0.9:
        tstar = float(log["step"][np.where(ta >= 0.9)[0][0]])
    else:
        tstar = float("nan")
    log["tstar"] = tstar
    log["grokked"] = bool(np.isfinite(tstar))
    log["wd"] = float(wd)
    log["kind"] = kind
    # train-fit step: first eval step with train_acc >= 0.99
    tf = np.where(log["train_acc"] >= 0.99)[0]
    log["tfit"] = float(log["step"][tf[0]]) if len(tf) else float("nan")
    return log


def forecaster_event(signal, steps, level_frac, decreasing):
    """Step at which `signal` crosses level = min+level_frac*range (decreasing) or analogous rising."""
    s = np.asarray(signal, float)
    lo, hi = s.min(), s.max()
    if hi - lo < 1e-12:
        return float(steps[-1])
    if decreasing:
        thr = hi - level_frac * (hi - lo)
        idx = np.where(s <= thr)[0]
    else:
        thr = lo + level_frac * (hi - lo)
        idx = np.where(s >= thr)[0]
    return float(steps[idx[0]]) if len(idx) else float(steps[-1])


def loo_predict(runs, signal_key, decreasing):
    """Leave-one-run-out: fit level_frac on the others to minimise |event - tstar|, predict held-out."""
    grok = [r for r in runs if r["grokked"]]
    if len(grok) < 3:
        return None
    levels = np.linspace(0.05, 0.95, 19)
    errs = []
    for i, r in enumerate(grok):
        others = [g for j, g in enumerate(grok) if j != i]
        best_l, best_e = 0.5, 1e18
        for L in levels:                                   # calibrate on the OTHER runs only
            e = np.mean([abs(forecaster_event(o[signal_key], o["step"], L, decreasing) - o["tstar"]) for o in others])
            if e < best_e:
                best_e, best_l = e, L
        pred = forecaster_event(r[signal_key], r["step"], best_l, decreasing)
        errs.append(abs(pred - r["tstar"]))
    return np.array(errs)


def analyse(runs):
    """Forecaster leave-one-run-out errors + paired comparisons over a set of grokked runs."""
    grok = [r for r in runs if r["grokked"]]
    res = {}
    for key, dec in {"cert_orthog": True, "weight_norm": True, "train_loss": True}.items():
        e = loo_predict(runs, key, dec)
        if e is not None:
            res[key] = dict(zip(("mean", "lo", "hi"), bootstrap_ci(e))) | {"_raw": e.tolist()}
    if len(grok) >= 3:                                   # baseline: predict the mean t* of the OTHER runs
        rand_e = np.array([abs(np.mean([o["tstar"] for j, o in enumerate(grok) if j != i]) - r["tstar"])
                           for i, r in enumerate(grok)])
        res["random_meant"] = dict(zip(("mean", "lo", "hi"), bootstrap_ci(rand_e))) | {"_raw": rand_e.tolist()}
    if "cert_orthog" in res:
        ce = np.array(res["cert_orthog"]["_raw"])
        for other in ("weight_norm", "train_loss", "random_meant"):
            if other in res:
                res[f"cert_vs_{other}"] = dict(zip(("diff", "lo", "hi", "p"),
                                                   paired_bootstrap_diff(np.array(res[other]["_raw"]), ce)))
    if "weight_norm" in res and "random_meant" in res:   # is the best train-side signal better than constant?
        res["wnorm_vs_random"] = dict(zip(("diff", "lo", "hi", "p"),
                                          paired_bootstrap_diff(np.array(res["random_meant"]["_raw"]),
                                                                np.array(res["weight_norm"]["_raw"]))))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    dev = E.device()
    WD = [1.0] if args.smoke else [0.5, 0.75, 1.0, 1.5, 2.0]
    SEEDS = [0] if args.smoke else [0, 1, 2]
    steps = 1500 if args.smoke else 25000
    ee = 250

    # modular addition: weight-decay sweep so t* SPREADS -> theory test (t* ~ 1/lambda) + fair forecasters
    modadd = [train_run("modadd", s, steps, ee, dev, wd=w) for w in WD for s in SEEDS]
    ng = sum(r["grokked"] for r in modadd)
    print(f"[modadd] grokked {ng}/{len(modadd)}; "
          f"t*={[None if not r['grokked'] else int(r['tstar']) for r in modadd]} "
          f"wd={[r['wd'] for r in modadd]}")
    # parity attempt (single config; honestly report whether it grokked in budget)
    parity = [train_run("parity", s, steps, ee, dev, wd=1.0) for s in SEEDS]
    npg = sum(r["grokked"] for r in parity)
    print(f"[parity] grokked {npg}/{len(parity)}; "
          f"t*={[None if not r['grokked'] else int(r['tstar']) for r in parity]}")
    if args.smoke:
        for r in modadd + parity:
            print(f"  {r['kind']} wd={r['wd']}: train/test {r['train_acc'][-1]:.2f}/{r['test_acc'][-1]:.2f}; "
                  f"cert {r['cert_orthog'][0]:.1f}->{r['cert_orthog'][-1]:.1f}; t*={r['tstar']}")
        return

    grok = [r for r in modadd if r["grokked"]]
    # theory test: log t* vs log lambda  (Proposition predicts slope ~ -1)
    tstar_law = None
    if len(grok) >= 3 and len({r["wd"] for r in grok}) >= 2:
        lw = np.log([r["wd"] for r in grok]); lt = np.log([r["tstar"] for r in grok])
        slope, intercept = np.polyfit(lw, lt, 1)
        ss_res = np.sum((lt - (slope * lw + intercept)) ** 2)
        r2 = 1 - ss_res / (np.sum((lt - lt.mean()) ** 2) + 1e-12)
        # bootstrap CI on slope over runs (replicate-inflated: t* dominated by lambda within a level)
        rng = np.random.default_rng(0); sl = []
        for _ in range(2000):
            idx = rng.integers(0, len(lw), len(lw))
            if len(set(lw[idx])) >= 2:
                sl.append(np.polyfit(lw[idx], lt[idx], 1)[0])
        # per-LEVEL-mean fit: one (log lambda, mean log t*) point per distinct weight decay, so the
        # design-point count is the number of LEVELS, not the replicate-inflated run count.
        levels = sorted({r["wd"] for r in grok})
        lwl = np.log(levels)
        ltl = np.array([np.mean([np.log(r["tstar"]) for r in grok if r["wd"] == w]) for w in levels])
        slope_lvl, icpt_lvl = np.polyfit(lwl, ltl, 1)
        ssl = np.sum((ltl - (slope_lvl * lwl + icpt_lvl)) ** 2)
        r2_lvl = 1 - ssl / (np.sum((ltl - ltl.mean()) ** 2) + 1e-12)
        sll = []
        for _ in range(2000):
            idx = rng.integers(0, len(lwl), len(lwl))
            if len(set(lwl[idx])) >= 2:
                sll.append(np.polyfit(lwl[idx], ltl[idx], 1)[0])
        tstar_law = dict(slope=float(slope), slope_ci=[float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))],
                         r2=float(r2), n_levels=len(levels),
                         slope_level=float(slope_lvl),
                         slope_level_ci=[float(np.percentile(sll, 2.5)), float(np.percentile(sll, 97.5))]
                         if sll else [float("nan"), float("nan")],
                         r2_level=float(r2_lvl),
                         note="Proposition predicts t* ~ 1/lambda, i.e. log-log slope = -1; "
                              "slope_level fits one point per distinct weight decay (honest design-point count)")

    out = dict(
        modadd=dict(n_grokked=int(ng), n_runs=len(modadd), wd_sweep=WD, seeds=list(SEEDS),
                    tstars=[r["tstar"] for r in grok], tfits=[r["tfit"] for r in grok],
                    median_tstar=float(np.median([r["tstar"] for r in grok])) if grok else None,
                    median_tfit=float(np.median([r["tfit"] for r in grok])) if grok else None,
                    tstar_vs_lambda=tstar_law, forecasters=analyse(modadd)),
        parity=dict(n_grokked=int(npg), n_runs=len(parity),
                    note="reported honestly; if 0, forecasters not evaluable on this testbed in budget"),
    )
    if npg >= 3:
        out["parity"]["forecasters"] = analyse(parity)
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, "empirical.json"), "w"), indent=2)

    # representative traces for the figure: lowest-wd grokked modadd run + (if any) a parity run
    traces = {}
    if grok:
        r = min(grok, key=lambda r: r["wd"])
        traces["modular addition"] = {k: (r[k].tolist() if hasattr(r[k], "tolist") else r[k])
                                      for k in ("step", "train_acc", "test_acc", "cert_orthog", "weight_norm")}
    json.dump(traces, open(os.path.join(RES, "empirical_traces.json"), "w"), indent=2)
    print(f"t*~1/lambda: {tstar_law}")
    print("wrote results/empirical.json + empirical_traces.json")


if __name__ == "__main__":
    main()
