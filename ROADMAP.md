# Roadmap

Each phase ends with something that runs and is tested. Tick a box only when it works. Do not write any accuracy or comparison claim in the README until the experiment in Phase 3 has actually run.

## Phase 1: Data and classical baseline (done in scaffold)
- [x] 8x8 digits from scikit-learn (bundled, no download), two classes (3 vs 6), stratified split, scaler fit on train only
- [x] Classical net: 64 -> 4 -> 2 in PyTorch, seeded and reproducible
- [x] Parameter counting helper
- [x] 6 pytest tests (split, no leakage, reproducibility, param formula, baseline learns)
- [x] Record the baseline test accuracy over 3 seeds in `results/`

## Phase 2: Hybrid quantum model (done, no results recorded yet)
- [x] Add PennyLane (`default.qubit`) and the `qml.qnn.TorchLayer`
- [x] Model: classical compress 64 -> n_qubits, angle encoding, `StronglyEntanglingLayers`, classical head
- [x] Train it with the same optimiser, epochs and seeds as the baseline
- [x] Tests: output shape, parameter count, gradients flow to the quantum weights, same seed same result
- [x] Parameter-matched baseline: adjust the classical bottleneck so trainable parameters are equal (or report both counts)

## Phase 3: Experiments (done; classical matched or beat hybrid)
- [x] Sweep qubits (2, 4, 6), depth (1, 2, 3 layers) and encoding (angle vs amplitude)
- [x] 3 seeds per setting; log accuracy, training time, parameters
- [x] Plots into `results/` (accuracy vs depth, accuracy vs qubits, time cost)
- [x] Optional: one run with a noise model

## Phase 4: Demo and write-up (done except the Spaces deploy)
- [x] Gradio app: draw or pick a digit, show both models' predictions side by side
- [x] Deploy the demo on Render (Hugging Face Gradio Spaces need a paid plan)
- [x] README: method, results table from real runs, what worked and what didn't, limits
- [x] One-page write-up

## Honest limits to state
Small simulated dataset, 8x8 images, binary task, simulator not hardware. The quantum model may not beat the classical one; report that plainly.
