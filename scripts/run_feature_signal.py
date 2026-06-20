#!/usr/bin/env python3
"""Does a WEIGHT-ONLY, label-free feature-formation signal locate transformer grokking better than
weight norm, and does the SAME fixed threshold transfer across tasks AND architectures? The provable
null-space certificate does NOT transfer (the memorization is restructured, not a fixed blob that
decays). The right object is FEATURE FORMATION: as the cyclic Fourier features form, the token-embedding
matrix's power spectrum CONCENTRATES. We:

  (1) CALIBRATION SWEEP -- modular addition (a+b mod 53) on the base one-layer transformer over a
      weight-decay sweep (t* spread ~5x) and FIVE seeds (15 runs). We log the Fourier-concentration
      signals (Gini, top-k fraction, embedding effective rank) and the weight-norm baseline, and compare
      each detector's leave-one-run-out (LORO) error in locating t* under TWO protocols (range-normalised
      and a strictly leak-free absolute threshold). We add a PAIRED significance test (paired bootstrap +
      sign test) for Gini-vs-weight-norm, a bootstrap CI on the abs error and the gain factor, and a
      per-weight-decay-level breakdown.

  (2) CROSS-TASK / CROSS-ARCHITECTURE GENERALITY -- HELD-OUT settings never used for signal selection or
      threshold calibration. We fit a SINGLE absolute Gini threshold on the calibration runs ALONE, then
      apply it unchanged to: a second abelian-group TASK (modular subtraction p=53), a second MODULUS
      (modular addition p=59), a WIDER transformer (d_model=256), and a DEEPER transformer (2 layers),
      plus an exploratory modular-MULTIPLICATION probe (a different group, expected NOT to fire). For
      each held-out setting we report the abs error in locating t*, the Gini value at t*, and -- pooled
      over all held-out runs -- a paired-bootstrap test of Gini-error vs weight-norm-error, so the
      cross-setting superiority is significance-tested, not just a mean.

We also report the lag of the firing step relative to the test-accuracy ONSET (so we are explicit that
the signal is COINCIDENT, not anticipatory).

NOTE: transformer training on MPS is not bit-deterministic, so feature_signal.json is an archived
snapshot; verify_claims checks the QUALITATIVE claims with tolerances, not bit digests. Writes
results/feature_signal.json + table_feature.tex + table_xtask.tex.  Run: python3 scripts/run_feature_signal.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = os.path.dirname(HERE)
sys.path.insert(0, ARTIFACT)
from grok import empirical as E                                      # noqa: E402
from grok.stats import bootstrap_ci, paired_bootstrap_diff          # noqa: E402

RES = os.path.join(ARTIFACT, "results")
SIGNALS = {"fourier_gini": False, "topk_fourier_frac": False, "embed_eff_rank": True,
           "unembed_topk_frac": False, "weight_norm": True}          # value: signal DECREASES at grokking?
WD = (0.5, 1.0, 2.0)                                                  # weight-decay sweep: t* spreads ~5x
CALIB_SEEDS = (0, 1, 2, 3, 4)
EE = 250
# held-out settings (never used for signal selection or threshold calibration). gated settings are
# additive-group tasks / architecture variants where the embedding-Fourier detector is expected to
# transfer; the multiplication probe is a DIFFERENT group (features in the discrete-log basis), reported
# honestly but not gated.
TRANSFER = [
    dict(label="modular subtraction ($p=53$)", kind="task", op="sub", p=53, arch="base", seeds=(0, 1, 2, 3, 4), gated=True),
    dict(label="modular addition ($p=59$)",   kind="task", op="add", p=59, arch="base", seeds=(0, 1, 2, 3, 4), gated=True),
    dict(label="wide transformer ($d{=}256$)", kind="arch", op="add", p=53, arch="wide", seeds=(0, 1, 2),       gated=True),
    dict(label="deep transformer (2-layer)",   kind="arch", op="add", p=53, arch="deep", seeds=(0, 1, 2),       gated=True),
    dict(label="modular multiplication ($p=53$)", kind="task", op="mul", p=53, arch="base", seeds=(0, 1),       gated=False),
]
ARCH_DMODEL = {"base": 128, "wide": 256}


def build_model(p, arch):
    if arch == "deep":
        return E.ModAddTransformerDeep(p)
    return E.ModAddTransformer(p, d_model=ARCH_DMODEL[arch])


def steps_for(op, p, wd):
    base = {0.5: 13000, 1.0: 8000, 2.0: 6000}[wd]
    s = base * (p / 53.0) ** 2
    if op == "mul":
        s *= 1.4                                                     # multiplication groks later
    return int(round(s / EE) * EE)


def train_run(seed, wd, op, p, arch, dev):
    steps = steps_for(op, p, wd)
    torch.manual_seed(seed)
    Xtr, ytr, Xte, yte = E.modop_data(p, op, 0.4, seed=seed)
    model = build_model(p, arch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd, betas=(0.9, 0.98))
    lossf = torch.nn.CrossEntropyLoss()
    Xtr_d, ytr_d = Xtr.to(dev), ytr.to(dev)
    keys = [k for k in SIGNALS if k != "weight_norm"]
    log = {k: [] for k in ["step", "test_acc", "weight_norm"] + keys}
    for step in range(steps + 1):
        model.train(); opt.zero_grad()
        loss = lossf(model(Xtr_d), ytr_d); loss.backward(); opt.step()
        if step % EE == 0:
            ws = E.weight_feature_signals(model)
            log["step"].append(step)
            log["test_acc"].append(E.accuracy(model, Xte, yte, dev))
            log["weight_norm"].append(float(E.flat_params(model).norm()))
            for k in keys:
                log[k].append(ws[k])
    for k in log:
        log[k] = np.array(log[k], float)
    ta, st = log["test_acc"], log["step"]
    grok = ta[0] < 0.6 and ta.max() >= 0.9
    log["tstar"] = float(st[np.where(ta >= 0.9)[0][0]]) if grok else float("nan")
    log["onset"] = float(st[np.where(ta >= 0.1)[0][0]]) if (ta[0] < 0.6 and ta.max() >= 0.1) else float("nan")
    log["grokked"] = bool(grok); log["wd"] = wd; log["seed"] = seed; log["op"] = op; log["p"] = p; log["arch"] = arch
    print(f"  {arch}/{op}{p} seed{seed} wd{wd}: t*={log['tstar']} onset={log['onset']} final={ta[-1]:.2f} "
          f"gini@end={log['fourier_gini'][-1]:.3f}", flush=True)
    return log


def event_range(sig, steps, lf, dec):
    s = np.asarray(sig, float); lo, hi = s.min(), s.max()
    if hi - lo < 1e-12:
        return float(steps[-1])
    idx = np.where(s <= hi - lf * (hi - lo))[0] if dec else np.where(s >= lo + lf * (hi - lo))[0]
    return float(steps[idx[0]]) if len(idx) else float(steps[-1])


def event_abs(sig, steps, thr, dec):
    s = np.asarray(sig, float)
    idx = np.where(s <= thr)[0] if dec else np.where(s >= thr)[0]
    return float(steps[idx[0]]) if len(idx) else float(steps[-1])


def loo_range(grok, key, dec):
    levels = np.linspace(0.05, 0.95, 19); errs = []
    for i, r in enumerate(grok):
        others = [g for j, g in enumerate(grok) if j != i]
        bl, be = 0.5, 1e18
        for L in levels:
            e = np.mean([abs(event_range(o[key], o["step"], L, dec) - o["tstar"]) for o in others])
            if e < be:
                be, bl = e, L
        errs.append(abs(event_range(r[key], r["step"], bl, dec) - r["tstar"]))
    return np.array(errs)


def loo_abs(grok, key, dec):
    errs, fired = [], []
    for i, r in enumerate(grok):
        others = [g for j, g in enumerate(grok) if j != i]
        # strictly leak-free: the candidate-threshold grid is built from the OTHER runs only.
        cands = np.percentile(np.concatenate([np.asarray(o[key], float) for o in others]),
                              np.linspace(2, 98, 49))
        bt, be = cands[0], 1e18
        for T in cands:
            e = np.mean([abs(event_abs(o[key], o["step"], T, dec) - o["tstar"]) for o in others])
            if e < be:
                be, bt = e, T
        pred = event_abs(r[key], r["step"], bt, dec)
        errs.append(abs(pred - r["tstar"])); fired.append(pred)
    return np.array(errs), np.array(fired)


def fit_single_threshold(grok, key, dec):
    """ONE absolute threshold minimising mean |event - t*| over the calibration runs (the deployed
    detector). Calibrated on the calibration setting ALONE; later applied unchanged to held-out settings."""
    cands = np.percentile(np.concatenate([np.asarray(r[key], float) for r in grok]), np.linspace(2, 98, 97))
    bt, be = cands[0], 1e18
    for T in cands:
        e = np.mean([abs(event_abs(r[key], r["step"], T, dec) - r["tstar"]) for r in grok])
        if e < be:
            be, bt = e, T
    return float(bt)


def transfer(thr, grok, key, dec):
    """Apply a fixed threshold to held-out runs: per-run abs error vs their t*, and Gini value at t*."""
    errs, ginis = [], []
    for r in grok:
        pred = event_abs(r[key], r["step"], thr, dec)
        errs.append(abs(pred - r["tstar"]))
        ix = int(np.argmin(np.abs(r["step"] - r["tstar"])))
        ginis.append(float(r["fourier_gini"][ix]))
    return np.array(errs), np.array(ginis)


def gain_ci(wn_errs, fg_errs, n_boot=2000):
    """Bootstrap CI on the gain factor mean(weight_norm err)/mean(Fourier-Gini err) over matched runs."""
    rng = np.random.default_rng(0); n = len(fg_errs); ratios = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        fg = max(fg_errs[idx].mean(), 1e-9)
        ratios.append(wn_errs[idx].mean() / fg)
    return (float(wn_errs.mean() / max(fg_errs.mean(), 1e-9)),
            float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5)))


def threshold_basin(grok, lo=0.30, hi=0.70, n=41):
    """Robustness of the single timescale-invariant threshold: mean abs error in locating t* as the
    fixed Gini threshold is swept. A flat basin means the detector is not knife-edge sensitive to tau."""
    taus = np.linspace(lo, hi, n); rows = []
    for t in taus:
        errs = [abs(event_abs(r["fourier_gini"], r["step"], float(t), False) - r["tstar"]) for r in grok]
        rows.append({"thr": round(float(t), 3), "mean_err": round(float(np.mean(errs)), 1)})
    best = min(rows, key=lambda x: x["mean_err"])
    tol = best["mean_err"] + EE                           # within one eval interval of the best
    inb = [x["thr"] for x in rows if x["mean_err"] <= tol]
    return {"rows": rows, "best_thr": best["thr"], "best_err": best["mean_err"],
            "basin_lo": round(float(min(inb)), 3), "basin_hi": round(float(max(inb)), 3), "tol_steps": EE}


def _gini_velocity(r, k=3):
    g = np.asarray(r["fourier_gini"], float); st = np.asarray(r["step"], float)
    v = np.gradient(g, st)
    return np.convolve(v, np.ones(k) / k, mode="same")    # lightly smoothed dGini/dstep


def anticipatory(grok):
    """Can a weight-only DERIVED signal (Gini velocity) fire at/before the test-accuracy onset --
    ANTICIPATE -- rather than coincide like the absolute-Gini detector? We calibrate a velocity
    threshold leave-one-run-out to locate the OTHER runs' onsets, apply it to the held-out run, and
    report (fire - onset): negative means it anticipates. Honest probe of the coincident-detector limit."""
    fired, leads = [], []
    for i, r in enumerate(grok):
        others = [g for j, g in enumerate(grok) if j != i]
        allv = np.concatenate([_gini_velocity(o) for o in others]); allv = allv[allv > 0]
        cands = np.percentile(allv, np.linspace(40, 95, 24)) if len(allv) else np.array([0.0])
        bt, be = cands[0], 1e18
        for T in cands:
            e = np.mean([abs(event_abs(_gini_velocity(o), o["step"], float(T), False) - o["onset"])
                         for o in others])
            if e < be:
                be, bt = e, float(T)
        f = event_abs(_gini_velocity(r), r["step"], bt, False)
        fired.append(f); leads.append(f - r["onset"])
    leads = np.array(leads, float)
    return {"signal": "embedding-Fourier-Gini velocity", "fired_minus_onset": [round(float(x), 1) for x in leads],
            "mean_lead": round(float(leads.mean()), 1), "median_lead": round(float(np.median(leads)), 1),
            "anticipates_mean": bool(leads.mean() <= 0),
            "frac_at_or_before_onset": round(float((leads <= 0).mean()), 2)}


def main():
    t0 = time.time(); dev = E.device()
    runs = [train_run(s, wd, "add", 53, "base", dev) for wd in WD for s in CALIB_SEEDS]
    grok = [r for r in runs if r["grokked"]]
    out = {"task": "modular addition (a+b) mod 53, one-layer transformer", "n_grokked": len(grok),
           "n_runs": len(runs), "n_seeds": len(CALIB_SEEDS), "wd_sweep": list(WD),
           "tstars": [r["tstar"] for r in grok], "onsets": [r["onset"] for r in grok],
           "wds": [r["wd"] for r in grok], "range_loo": {}, "abs_loo": {}, "abs_loo_ci": {},
           "per_wd_abs": {}, "gini_at_tstar": [], "lead_vs_onset": {}}
    for r in grok:
        ix = int(np.argmin(np.abs(r["step"] - r["tstar"])))
        out["gini_at_tstar"].append(round(float(r["fourier_gini"][ix]), 3))
    for k, dec in SIGNALS.items():
        er = loo_range(grok, k, dec)
        out["range_loo"][k] = {"mean": round(float(er.mean()), 1), "raw": [round(x, 1) for x in er]}
        ea, fired = loo_abs(grok, k, dec)
        out["abs_loo"][k] = {"mean": round(float(ea.mean()), 1), "raw": [round(x, 1) for x in ea],
                             "fired": [round(x, 1) for x in fired]}
        m, lo, hi = bootstrap_ci(ea)
        out["abs_loo_ci"][k] = {"mean": round(m, 1), "lo": round(lo, 1), "hi": round(hi, 1)}

    # --- headline statistics: Gini vs weight norm, paired + CI + per-level ---
    fg = np.array(out["abs_loo"]["fourier_gini"]["raw"])
    wn = np.array(out["abs_loo"]["weight_norm"]["raw"])
    diff, dlo, dhi, p = paired_bootstrap_diff(wn, fg)
    out["gini_vs_wnorm"] = {"diff": round(diff, 1), "lo": round(dlo, 1), "hi": round(dhi, 1),
                            "p": round(p, 3), "gini_wins": int((fg < wn).sum()),
                            "ties": int((fg == wn).sum()), "n": int(len(fg))}
    gfk = gain_ci(wn, fg)
    out["gain"] = {"factor": round(gfk[0], 1), "lo": round(gfk[1], 1), "hi": round(gfk[2], 1)}
    out["fourier_beats_wnorm_factor_abs"] = round(gfk[0], 1)
    wds = np.array([r["wd"] for r in grok])
    for w in WD:
        msk = wds == w
        out["per_wd_abs"][str(w)] = {"fourier_gini": round(float(fg[msk].mean()), 1),
                                     "weight_norm": round(float(wn[msk].mean()), 1), "n": int(msk.sum())}

    fired_g = np.array(out["abs_loo"]["fourier_gini"]["fired"])
    ts = np.array([r["tstar"] for r in grok]); on = np.array([r["onset"] for r in grok])
    out["lead_vs_onset"] = {"fired_minus_tstar": [round(x, 1) for x in (fired_g - ts)],
                            "fired_minus_onset": [round(x, 1) for x in (fired_g - on)]}
    out["gini_at_tstar_range"] = [round(float(min(out["gini_at_tstar"])), 3),
                                  round(float(max(out["gini_at_tstar"])), 3)]
    out["tstar_spread"] = round(float(max(ts) / min(ts)), 1)

    # --- threshold-robustness basin (E2) and anticipatory probe (R1), from the calibration runs ---
    out["threshold_basin"] = threshold_basin(grok)
    out["anticipatory"] = anticipatory(grok)
    # per-run traces for the feature-formation timeline figure
    traces = [{"wd": r["wd"], "seed": r["seed"], "onset": r["onset"], "tstar": r["tstar"],
               "step": [int(x) for x in r["step"]],
               "test_acc": [round(float(x), 4) for x in r["test_acc"]],
               "fourier_gini": [round(float(x), 4) for x in r["fourier_gini"]],
               "weight_norm": [round(float(x), 2) for x in r["weight_norm"]]} for r in grok]
    json.dump({"runs": traces}, open(os.path.join(RES, "feature_traces.json"), "w"), indent=2)

    # --- cross-task / cross-architecture generality: ONE threshold from calibration, applied unchanged ---
    thr_gini = fit_single_threshold(grok, "fourier_gini", False)
    thr_wn = fit_single_threshold(grok, "weight_norm", True)
    out["single_threshold"] = {"fourier_gini": round(thr_gini, 4), "weight_norm": round(thr_wn, 2)}
    out["xtask"] = {}
    pool_g, pool_w, pool_gini = [], [], []                          # pooled over gated held-out runs
    for spec in TRANSFER:
        xruns = [train_run(s, wd, spec["op"], spec["p"], spec["arch"], dev) for wd in WD for s in spec["seeds"]]
        xg = [r for r in xruns if r["grokked"]]
        name = spec["label"]
        if not xg:
            out["xtask"][name] = {"kind": spec["kind"], "gated": spec["gated"], "n_grokked": 0, "n_runs": len(xruns)}
            continue
        eg, gi = transfer(thr_gini, xg, "fourier_gini", False)
        ew, _ = transfer(thr_wn, xg, "weight_norm", True)
        out["xtask"][name] = {
            "kind": spec["kind"], "gated": spec["gated"], "n_grokked": len(xg), "n_runs": len(xruns),
            "tstars": [r["tstar"] for r in xg], "wds": [r["wd"] for r in xg],
            "transfer_err_gini": round(float(eg.mean()), 1), "transfer_err_gini_raw": [round(x, 1) for x in eg],
            "transfer_err_wnorm": round(float(ew.mean()), 1), "transfer_err_wnorm_raw": [round(x, 1) for x in ew],
            "gini_at_tstar": [round(float(x), 3) for x in gi],
            "gini_at_tstar_range": [round(float(gi.min()), 3), round(float(gi.max()), 3)]}
        if spec["gated"]:
            pool_g.extend(eg.tolist()); pool_w.extend(ew.tolist()); pool_gini.extend(gi.tolist())
    pool_g = np.array(pool_g); pool_w = np.array(pool_w); pool_gini = np.array(pool_gini)
    pd, plo, phi, pp = paired_bootstrap_diff(pool_w, pool_g)         # pooled cross-setting paired test
    out["xtask_summary"] = {
        "gated_settings": [s["label"] for s in TRANSFER if s["gated"]],
        "n_gated_runs": int(len(pool_g)),
        "transfer_err_gini": round(float(pool_g.mean()), 1),
        "transfer_err_wnorm": round(float(pool_w.mean()), 1),
        "gini_at_tstar_range": [round(float(pool_gini.min()), 3), round(float(pool_gini.max()), 3)],
        "paired": {"diff": round(float(pd), 1), "lo": round(float(plo), 1), "hi": round(float(phi), 1),
                   "p": round(float(pp), 3), "gini_wins": int((pool_g < pool_w).sum()), "n": int(len(pool_g))}}
    out["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(RES, "feature_signal.json"), "w"), indent=2)

    # calibration-task detector table
    with open(os.path.join(RES, "table_feature.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n")
        f.write("Detector of $t^\\star$ & LORO error (steps) & 95\\% CI & wt.-only? \\\\\n\\midrule\n")
        order = ["fourier_gini", "topk_fourier_frac", "embed_eff_rank", "weight_norm"]
        names = {"fourier_gini": "Embed.\\ Fourier Gini (ours)",
                 "topk_fourier_frac": "Embed.\\ top-5 fraction (ours)",
                 "embed_eff_rank": "Embed.\\ effective rank (ours)",
                 "weight_norm": "Weight norm (Omnigrok)"}
        for k in order:
            c = out["abs_loo_ci"][k]
            f.write(f"{names[k]} & {c['mean']:.0f} & $[{c['lo']:.0f},{c['hi']:.0f}]$ & yes \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # cross-task / cross-architecture transfer table
    with open(os.path.join(RES, "table_xtask.tex"), "w") as f:
        f.write("\\begin{tabular}{llccc}\n\\toprule\n")
        f.write("Held-out setting & type & groks & Gini-thr.\\ error & Gini at $t^\\star$ \\\\\n\\midrule\n")
        gr = out["gini_at_tstar_range"]
        f.write(f"modular addition ($p=53$, 1-layer) & calib. & {out['n_grokked']}/{out['n_runs']} & "
                f"{out['abs_loo']['fourier_gini']['mean']:.0f} & $[{gr[0]:.2f},{gr[1]:.2f}]$ \\\\\n\\midrule\n")
        for spec in TRANSFER:
            d = out["xtask"][spec["label"]]
            typ = {"task": "task", "arch": "arch."}[spec["kind"]] + ("" if spec["gated"] else "$^\\dagger$")
            if not d["n_grokked"]:
                f.write(f"{spec['label']} & {typ} & 0/{d['n_runs']} & --- & --- \\\\\n")
                continue
            gr = d["gini_at_tstar_range"]
            f.write(f"{spec['label']} & {typ} & {d['n_grokked']}/{d['n_runs']} & "
                    f"{d['transfer_err_gini']:.0f} & $[{gr[0]:.2f},{gr[1]:.2f}]$ \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    s = out["xtask_summary"]
    print(f"\ncalib: n_grok {out['n_grokked']}/{out['n_runs']}; gini@t* {out['gini_at_tstar_range']}; "
          f"spread {out['tstar_spread']}x; abs-LORO gini {out['abs_loo']['fourier_gini']['mean']:.0f} "
          f"CI {out['abs_loo_ci']['fourier_gini']['lo']:.0f}-{out['abs_loo_ci']['fourier_gini']['hi']:.0f} "
          f"vs wnorm {out['abs_loo']['weight_norm']['mean']:.0f} ({out['gain']['factor']}x); "
          f"paired p={out['gini_vs_wnorm']['p']} wins {out['gini_vs_wnorm']['gini_wins']}/{out['gini_vs_wnorm']['n']}")
    for n, d in out["xtask"].items():
        print(f"xtask {n}: grok {d['n_grokked']}/{d['n_runs']} gini-err {d.get('transfer_err_gini','--')} "
              f"wn-err {d.get('transfer_err_wnorm','--')} gini@t* {d.get('gini_at_tstar_range','--')}")
    print(f"POOLED gated transfer: gini {s['transfer_err_gini']} vs wnorm {s['transfer_err_wnorm']} "
          f"(paired p={s['paired']['p']}, wins {s['paired']['gini_wins']}/{s['paired']['n']}); "
          f"gini@t* {s['gini_at_tstar_range']}")
    tb = out["threshold_basin"]; an = out["anticipatory"]
    print(f"E2 basin: best thr {tb['best_thr']} err {tb['best_err']}; flat in [{tb['basin_lo']},{tb['basin_hi']}]")
    print(f"R1 anticipatory ({an['signal']}): mean lead vs onset {an['mean_lead']} "
          f"(frac at/before onset {an['frac_at_or_before_onset']}; anticipates={an['anticipates_mean']})")
    print("wrote results/feature_signal.json + feature_traces.json + table_feature.tex + table_xtask.tex")


if __name__ == "__main__":
    main()
