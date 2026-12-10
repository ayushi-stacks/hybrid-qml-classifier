"""Phase 3 sweep. Run from the repo root: python experiments/sweep.py [--epochs 60] [--seeds 0 1 2]

Writes results/runs.csv (one row per run). Every setting gets a hybrid run and a parameter-matched classical run
on the same split and seed.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from hqc.baseline import matched_bottleneck, train_baseline  # noqa: E402
from hqc.data import load_binary_digits  # noqa: E402
from hqc.hybrid import train_hybrid  # noqa: E402

FIELDS = ["model", "encoding", "n_qubits", "n_layers", "seed", "params", "bottleneck", "train_accuracy", "test_accuracy", "final_loss", "seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--qubits", type=int, nargs="+", default=[2, 4, 6])
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--encodings", nargs="+", default=["angle", "amplitude"])
    ap.add_argument("--out", default="results/runs.csv")
    a = ap.parse_args()
    torch.set_num_threads(1)
    Path(a.out).parent.mkdir(exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()

        def log(model, enc, q, l, seed, r, b, dt):
            row = dict(model=model, encoding=enc, n_qubits=q, n_layers=l, seed=seed, params=r["params"], bottleneck=b,
                       train_accuracy=r["train_accuracy"], test_accuracy=r["test_accuracy"],
                       final_loss=r["loss_history"][-1], seconds=round(dt, 3))
            w.writerow(row)
            f.flush()
            print(row, flush=True)

        for seed in a.seeds:
            split = load_binary_digits(seed=seed)
            for b in sorted({4}):
                t = time.time()
                log("classical", "", "", "", seed, train_baseline(split, bottleneck=b, epochs=a.epochs, seed=seed), b, time.time() - t)
            for enc, q, l in itertools.product(a.encodings, a.qubits, a.layers):
                t = time.time()
                r = train_hybrid(split, n_qubits=q, n_layers=l, epochs=a.epochs, seed=seed, encoding=enc)
                log("hybrid", enc, q, l, seed, r, "", time.time() - t)
                b = matched_bottleneck(r["params"])
                t = time.time()
                log("classical_matched", enc, q, l, seed, train_baseline(split, bottleneck=b, epochs=a.epochs, seed=seed), b, time.time() - t)


if __name__ == "__main__":
    main()
