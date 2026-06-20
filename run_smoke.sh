#!/usr/bin/env bash
# Fast smoke: tests + a short empirical run to confirm the pipeline.
set -e
cd "$(dirname "$0")"
python3 tests/run_tests.py
python3 scripts/run_provable.py
python3 scripts/run_empirical.py --smoke
echo "smoke OK"
