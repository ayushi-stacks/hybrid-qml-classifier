"""Aggregate results/runs.csv into results/summary.md and plots. Run from the repo root."""
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

rows = list(csv.DictReader(open("results/runs.csv")))
out = Path("results")


def ms(vals):
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


groups = defaultdict(list)
for r in rows:
    groups[(r["model"], r["encoding"], r["n_qubits"], r["n_layers"])].append(r)

lines = ["| model | encoding | qubits | layers | params | test acc (mean ± std) | seconds/run | seeds |", "|---|---|---|---|---|---|---|---|"]
for k, g in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][3], kv[0][0])):
    m, s = ms([float(r["test_accuracy"]) for r in g])
    lines.append(f"| {k[0]} | {k[1] or '-'} | {k[2] or '-'} | {k[3] or '-'} | {g[0]['params']} | {m:.3f} ± {s:.3f} | {st.mean(float(r['seconds']) for r in g):.2f} | {len(g)} |")
(out / "summary.md").write_text("\n".join(lines) + "\n")


def series(model, enc, x, fixed, key="test_accuracy"):
    pts = defaultdict(list)
    for r in rows:
        if r["model"] == model and r["encoding"] == enc and all(r[a] == str(b) for a, b in fixed.items()):
            pts[int(r[x])].append(float(r[key]))
    xs = sorted(pts)
    return xs, [st.mean(pts[v]) for v in xs], [st.stdev(pts[v]) if len(pts[v]) > 1 else 0 for v in xs]


def plot(x, fixed, title, fname, key="test_accuracy", ylabel="test accuracy"):
    plt.figure(figsize=(5.5, 3.8))
    for enc in ("angle", "amplitude"):
        for model, ls in (("hybrid", "-"), ("classical_matched", "--")):
            xs, m, s = series(model, enc, x, fixed, key)
            if xs:
                plt.errorbar(xs, m, yerr=s, ls=ls, marker="o", capsize=3, label=f"{model} ({enc})")
    plt.xlabel(x.replace("n_", "").replace("_", " "))
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out / fname, dpi=150)
    plt.close()


plot("n_layers", {"n_qubits": 4}, "Accuracy vs depth (4 qubits)", "accuracy_vs_depth.png")
plot("n_qubits", {"n_layers": 2}, "Accuracy vs qubits (2 layers)", "accuracy_vs_qubits.png")
plot("n_qubits", {"n_layers": 2}, "Training time vs qubits (2 layers)", "time_vs_qubits.png", key="seconds", ylabel="seconds per run")
print("\n".join(lines))
