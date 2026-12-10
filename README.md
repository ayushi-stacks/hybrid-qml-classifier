# Hybrid Quantum-Classical Digit Classifier

A small hybrid quantum-classical network compared against a classical network with the same number of trainable parameters, on a two-class 8x8 digit task.

Status: Phase 1 (data pipeline and classical baseline) is in place. The quantum model, experiments and demo are planned, see [ROADMAP.md](ROADMAP.md). No results are claimed yet.

## Run

```
python -m venv .venv && source .venv/bin/activate
pip install numpy scikit-learn torch pytest
pytest -q
```

## Layout

- `src/hqc/data.py`: loads the 8x8 digits bundled with scikit-learn, picks two classes, stratified split, scaling fit on train only
- `src/hqc/baseline.py`: classical net (64 -> 4 -> 2) and training loop
- `tests/`: unit tests
- `experiments/`, `results/`, `demo/`: filled in by later phases
