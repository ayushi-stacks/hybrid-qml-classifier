# Write-up: does a small hybrid quantum model help on 8x8 digits?

## Question
For a binary digit task (3 vs 6, 8x8 images from scikit-learn), does a hybrid quantum-classical network classify better than a classical network with about the same number of trainable parameters?

## Method
- Data: 364 images, stratified 75/25 split (273 train, 91 test), scaler fit on the training part only. The seed changes the split.
- Hybrid model: linear layer compresses the 64 pixels, then either angle encoding (one Y rotation per qubit, n values) or amplitude encoding (2^n values normalised into the state), then `StronglyEntanglingLayers`, then Pauli-Z expectation values read out and a linear head. Simulated with PennyLane `default.qubit`, trained by backpropagation through the simulator.
- Classical comparison: 64 -> bottleneck -> 2 with the bottleneck chosen so the parameter count is as close as possible to the hybrid model's.
- Same optimiser (Adam, lr 0.05), 60 full-batch epochs, same data and seed for each pair.
- Sweep: 2, 4, 6 qubits; 1, 2, 3 layers; angle and amplitude encoding; seeds 0, 1, 2. Raw runs in `runs.csv`, aggregate in `summary.md`.

## Result
The classical model reached 100% test accuracy in every pair. The hybrid model reached about 88% to 99% mean test accuracy and never beat it. Amplitude encoding with 4 or 6 qubits came closest (about 99%). With angle encoding, accuracy rose with depth at 4 and 6 qubits. The hybrid model took roughly 10 to 100 times longer per run, since the circuit is simulated.

## What this does and does not show
- It shows that on this task a small simulated hybrid model offered no accuracy benefit and a large time cost.
- It does not show anything about harder data, bigger models, real hardware or noise. The task is easy enough that a 270-parameter classical net is already perfect, so there was no room for an advantage.
- Limits: 91 test images (one error is about 1.1 points), 3 seeds, one untuned training budget (the hybrid may be under-trained), approximate parameter matching.

## What I would try next
Harder classes (for example 4 vs 9) or all ten digits, more epochs or a tuned learning rate for the hybrid model, more seeds, and one run with a noise model.
