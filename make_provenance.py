#!/usr/bin/env python3
"""SHA-256 digests of every committed result/table + environment, to results/PROVENANCE.{json,md}."""
import hashlib
import json
import os
import platform
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    folder = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "results")
    digests = {}
    for fn in sorted(os.listdir(folder)):
        if fn.startswith("PROVENANCE"):
            continue
        path = os.path.join(folder, fn)
        if os.path.isfile(path):
            digests[fn] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    env = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import numpy, torch  # noqa
        env["numpy"] = numpy.__version__
        env["torch"] = torch.__version__
    except Exception:  # noqa: BLE001
        pass
    json.dump({"env": env, "sha256": digests}, open(os.path.join(folder, "PROVENANCE.json"), "w"), indent=2)
    with open(os.path.join(folder, "PROVENANCE.md"), "w") as f:
        f.write("# Provenance\n\nEnvironment: " + ", ".join(f"{k}={v}" for k, v in env.items()) + "\n\n")
        f.write("| file | sha256 |\n|---|---|\n")
        for fn, h in digests.items():
            f.write(f"| {fn} | `{h[:16]}…` |\n")
    print(f"wrote PROVENANCE for {len(digests)} files")


if __name__ == "__main__":
    main()
