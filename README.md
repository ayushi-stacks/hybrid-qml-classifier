# Hybrid Quantum-Classical Digit Classifier

A small hybrid quantum-classical network compared against classical networks of (nearly) the same size, on a two-class (3 vs 6) 8x8 digit task, simulated with PennyLane.

**Headline result:** on this task the classical baseline matched or beat the hybrid model in every setting tried. See [results/RESULTS.md](results/RESULTS.md) for the table, plots and caveats. A Gradio demo (pick or draw a digit, both models side by side) is in `demo/`; it is live at https://hybrid-qml-demo.onrender.com (Render free plan, so the first load after idle can take up to a minute). Method and findings in one page: [results/WRITEUP.md](results/WRITEUP.md).

## Run

```
python -m venv .venv && source .venv/bin/activate
pip install numpy scikit-learn torch pennylane matplotlib pillow pytest
pytest -q
python experiments/sweep.py      # writes results/runs.csv (about a minute on CPU)
python experiments/analyse.py    # writes results/summary.md and plots
pip install -r demo/requirements.txt && python demo/app.py   # the demo
```

## Layout

- `src/hqc/data.py`: loads the 8x8 digits bundled with scikit-learn, picks two classes, stratified split, scaling fit on train only
- `src/hqc/baseline.py`: classical net (64 -> bottleneck -> 2), shared trainer, parameter-matching helper
- `src/hqc/hybrid.py`: hybrid net (classical compression, angle or amplitude encoding, `StronglyEntanglingLayers`, classical head)
- `experiments/sweep.py`, `experiments/analyse.py`: the Phase 3 sweep and its aggregation
- `src/hqc/predict.py`: trains both models once and handles drawing preprocessing and prediction for the demo
- `demo/`: Gradio app, requirements, screenshots
- `results/`: raw runs, summary table, plots, results notes, one-page write-up
- `tests/`: unit tests

## Limits

Small simulated dataset, 8x8 images, binary task, noiseless simulator, no hardware. On this task the quantum model did not beat the classical one, and that is reported plainly in `results/`.
