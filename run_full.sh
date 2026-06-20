#!/usr/bin/env bash
# Full reproduction: provable verification + empirical weight-decay sweep + figures + claims + provenance.
set -e
cd "$(dirname "$0")"
python3 tests/run_tests.py
python3 scripts/run_provable.py
python3 scripts/run_sensitivity.py
python3 scripts/run_empirical.py
python3 scripts/run_feature_signal.py
python3 scripts/run_ntk_certificate.py 6     # Jacobian-null PoC + degeneration sweep (Stanford-4 Q3);
python3 scripts/run_ntk_certificate.py 12    # archived snapshots (MPS non-deterministic), verify_claims
python3 scripts/run_ntk_certificate.py 20    # checks the degeneracy qualitatively across constraint counts
python3 scripts/make_figures.py
python3 scripts/make_tikz_data.py
python3 verify_claims.py
python3 make_provenance.py
python3 check_artifact.py
echo "full reproduction complete"
