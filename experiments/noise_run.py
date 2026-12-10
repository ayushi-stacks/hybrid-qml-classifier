"""Phase 3 optional run: train the hybrid model with depolarizing noise inside the circuit.

Run from the repo root: python experiments/noise_run.py
Depolarizing channel with probability p on every qubit after each layer, in training and at test time
(density-matrix simulation, no shots). Writes results/noise.csv and results/accuracy_vs_noise.png.
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from hqc.baseline import matched_bottleneck, train_baseline  # noqa: E402
from hqc.data import load_binary_digits  # noqa: E402
from hqc.hybrid import train_hybrid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.01, 0.03, 0.1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--qubits", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    torch.set_num_threads(1)
    rows = []
    for seed in a.seeds:
        split = load_binary_digits(seed=seed)
        for p in a.noise:
            t = time.time()
            r = train_hybrid(split, a.qubits, a.layers, a.epochs, seed=seed, noise=p)
            dt = time.time() - t
            c = train_baseline(split, bottleneck=matched_bottleneck(r["params"]), epochs=a.epochs, seed=seed)
            rows.append(dict(noise=p, seed=seed, params=r["params"], hybrid_test_acc=r["test_accuracy"], hybrid_train_acc=r["train_accuracy"],
                             final_loss=r["loss_history"][-1], classical_matched_test_acc=c["test_accuracy"], seconds=round(dt, 2)))
            print(rows[-1], flush=True)
    with open("results/noise.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    xs = sorted(set(a.noise))
    m = [st.mean(r["hybrid_test_acc"] for r in rows if r["noise"] == p) for p in xs]
    s = [st.stdev([r["hybrid_test_acc"] for r in rows if r["noise"] == p]) if len(a.seeds) > 1 else 0 for p in xs]
    c = [st.mean(r["classical_matched_test_acc"] for r in rows if r["noise"] == p) for p in xs]
    plt.figure(figsize=(5.5, 3.8))
    plt.errorbar(range(len(xs)), m, yerr=s, marker="o", capsize=3, label="hybrid (noisy circuit)")
    plt.plot(range(len(xs)), c, "--", marker="o", label="classical matched")
    plt.xticks(range(len(xs)), [str(p) for p in xs])
    plt.xlabel("depolarizing probability per qubit per layer")
    plt.ylabel("test accuracy")
    plt.title(f"Accuracy vs circuit noise ({a.qubits} qubits, {a.layers} layers, angle)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/accuracy_vs_noise.png", dpi=150)
    print({p: round(v, 3) for p, v in zip(xs, m)})


if __name__ == "__main__":
    main()
