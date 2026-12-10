# Results (Phase 3)

Setup: digits 3 vs 6 (8x8, scikit-learn bundled), stratified 75/25 split (91 test images), Adam lr 0.05, 60 full-batch epochs, seeds 0, 1, 2 (the seed also changes the split). Qubits 2/4/6, layers 1/2/3, angle and amplitude encoding. Each hybrid run is paired with a classical net (64 -> bottleneck -> 2) whose parameter count is the closest available, on the same split and seed. Raw numbers: `runs.csv`. Full table: `summary.md`. Plots: `accuracy_vs_depth.png`, `accuracy_vs_qubits.png`, `time_vs_qubits.png`. Reproduce with `experiments/sweep.py` then `experiments/analyse.py`.

## What the data shows

- The classical baseline (64 -> 4 -> 2, 270 parameters) reached 100% test accuracy on all 3 seeds. Every parameter-matched classical net also reached 100%.
- The hybrid model reached between about 88% and 99% mean test accuracy depending on the setting. It never beat the matched classical net.
- Amplitude encoding with 4 or 6 qubits got closest (about 99%). Angle encoding with 4 or 6 qubits at 1 to 2 layers was weakest (about 88% to 95%) and noisiest across seeds. Accuracy improved with depth for angle encoding at 4 and 6 qubits (1 to 3 layers: 0.91 to 0.985 and 0.88 to 0.985).
- Training time per run grows with qubits and layers (about 0.3 s to 2.1 s for the hybrid, versus about 0.02 s to 0.03 s for the classical net), because the quantum circuit is simulated on a classical computer.

## Caveats (read before quoting any number)

- The task is easy. A tiny classical net already hits 100%, so there is no headroom for the hybrid model to show an advantage. This result says nothing about harder data or real quantum hardware.
- The test set has 91 images, so one mistake is about 1.1 percentage points. Three seeds is a small sample; the standard deviations in `summary.md` are rough.
- I used one training budget (60 epochs, lr 0.05) for every model and did not tune it. The hybrid loss was still falling at the end of some runs, so part of the gap may be under-training rather than a limit of the model.
- Parameter matching is approximate (see the parameter counts in `summary.md`). With amplitude encoding the compression layer has 2^n outputs, so the model is dominated by classical parameters and the matched classical net has a bottleneck of 16 to 63.
- Everything ran on a noiseless simulator. The optional noise-model run was not done.
