"""Run the UCMR 4 analysis from two public ZIP files."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("epa_zip", type=Path, help="EPA UCMR 4 occurrence data")
    p.add_argument("assay_zip", type=Path, help="HAA individual constituent archive")
    p.add_argument(
        "output",
        type=Path,
        help="New or empty directory for intermediate and final tables",
    )
    args = p.parse_args()
    for source in [args.epa_zip, args.assay_zip]:
        if not source.is_file():
            p.error(f"Missing input: {source}")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        p.error("Use a new or empty output directory.")
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )

    def run(name, *spec):
        print(f"Running {name}", flush=True)
        subprocess.run(
            [sys.executable, "-B", Path(__file__).with_name(name + ".py"), *spec],
            env=env,
            check=True,
        )

    run("match", args.epa_zip, args.assay_zip, out)
    run("build", out)
    for k in range(4):
        run("learn", out, str(k))
    for stage in (
        "evaluate",
        "ranks",
        "certify",
        "contrasts",
        "shortfall",
        "timing",
        "validation",
        "screen",
        "rank_check",
        "retest",
        "paired",
        "adaptive",
        "precision_design",
        "switches",
        "censor",
        "check_peaks",
    ):
        run(stage, out)


if __name__ == "__main__":
    main()
