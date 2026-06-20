#!/usr/bin/env python3
"""Structural + integrity gate: required files present, results parse, and -- crucially -- the committed
lockstep artifacts (claims.tex, PROVENANCE.json) are NOT stale relative to results/*.json. Exit non-zero
if the artifact is not in a reproducible, consistent state.

The staleness checks here are the durable fix for a class of lockstep break in which results/*.json is
regenerated but claims.tex / PROVENANCE.json are not re-emitted, so the manuscript or the integrity
manifest silently disagree with the live data while the rest of the gate still passes."""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REQUIRED = [
    "grok/provable.py", "grok/empirical.py", "grok/stats.py",
    "scripts/run_provable.py", "scripts/run_empirical.py", "scripts/make_figures.py",
    "scripts/run_sensitivity.py", "scripts/run_feature_signal.py", "scripts/run_ntk_certificate.py",
    "tests/run_tests.py", "verify_claims.py", "make_provenance.py",
    "run_smoke.sh", "run_full.sh", "requirements.txt", "REPRODUCE.md",
    "results/provable.json", "results/table_provable.tex", "results/claims.tex",
    "results/sensitivity.json", "results/feature_signal.json", "results/table_feature.tex",
    "results/table_xtask.tex", "results/ntk_poc_s6.json", "results/feature_traces.json",
]


def main():
    fails = []
    for r in REQUIRED:
        if not os.path.exists(os.path.join(HERE, r)):
            fails.append(f"missing {r}")
    prov = os.path.join(HERE, "results", "provable.json")
    if os.path.exists(prov):
        d = json.load(open(prov))
        for k in ("max_rel_err_nullspace_decay", "closedform_tstar_rel_err", "certificate_abs_err_steps"):
            if k not in d:
                fails.append(f"provable.json missing key {k}")
    cl = os.path.join(HERE, "results", "claims.tex")
    if os.path.exists(cl) and "newcommand" not in open(cl).read():
        fails.append("claims.tex has no macros")

    # --- integrity: claims.tex must match what verify_claims would regenerate from results/*.json ---
    try:
        import verify_claims
        text, _ = verify_claims.build_macros(os.path.join(HERE, "results"))
        if os.path.exists(cl) and open(cl).read() != text:
            fails.append("STALE claims.tex: does not match results/*.json (re-run verify_claims.py)")
    except Exception as e:  # noqa: BLE001
        fails.append(f"could not verify claims.tex freshness: {e}")

    # --- integrity: PROVENANCE.json SHA-256 must match the committed result files ---
    pj = os.path.join(HERE, "results", "PROVENANCE.json")
    if os.path.exists(pj):
        recorded = json.load(open(pj)).get("sha256", {})
        live = {}
        rd = os.path.join(HERE, "results")
        for fn in sorted(os.listdir(rd)):
            if fn.startswith("PROVENANCE"):
                continue
            p = os.path.join(rd, fn)
            if os.path.isfile(p):
                live[fn] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        for fn, h in live.items():
            if fn not in recorded:
                fails.append(f"STALE PROVENANCE: {fn} not in manifest (re-run make_provenance.py)")
            elif recorded[fn] != h:
                fails.append(f"STALE PROVENANCE: digest mismatch for {fn} (re-run make_provenance.py)")
        for fn in recorded:
            if fn not in live:
                fails.append(f"STALE PROVENANCE: manifest lists missing file {fn}")
    else:
        fails.append("missing results/PROVENANCE.json")

    if fails:
        print("ARTIFACT CHECK FAILED:")
        for x in fails:
            print("  -", x)
        sys.exit(1)
    print(f"artifact check passed ({len(REQUIRED)} required paths present; claims.tex + PROVENANCE fresh)")


if __name__ == "__main__":
    main()
