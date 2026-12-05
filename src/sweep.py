"""Hyperparameter sweeps for DKT and SAKT: ONE setting changed at a time around the defaults,
scored on VALIDATION only (the test set is never opened here).

    python -m src.sweep        # runs every missing configuration; re-run until it prints ALL DONE
"""
import subprocess
import sys
import time
from pathlib import Path

CK = Path("results/checkpoints")
GRID = {
    "dkt": {"hidden": [32, 64, 256], "dropout": [0.1, 0.3], "lr": [3e-4, 3e-3, 1e-2]},
    "sakt": {"dim": [32, 128, 256], "heads": [2, 8], "dropout": [0.1, 0.3], "lr": [3e-4, 3e-3, 1e-2]},
}
BUDGET = 165  # seconds per invocation (a single shell command may not run longer than ~3 minutes)


def main():
    start = time.time()
    for model, params in GRID.items():
        for param, values in params.items():
            for v in values:
                tag = f"{param}_{v:g}"
                if (CK / f"{model}_{tag}.pt").exists():
                    continue
                remaining = BUDGET - (time.time() - start)
                if remaining < 30:
                    print("PAUSED: run `python -m src.sweep` again to continue.")
                    return
                subprocess.run([sys.executable, "-m", "src.train", "--model", model, "--tag", tag,
                                f"--{param}", str(v), "--time-budget", str(remaining - 20)], check=True)
                if not (CK / f"{model}_{tag}.pt").exists():
                    print("PAUSED mid-run: run `python -m src.sweep` again to continue.")
                    return
    print("ALL DONE")


if __name__ == "__main__":
    main()
