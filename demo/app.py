"""Gradio demo: pick a test digit or draw one, see the hybrid and the classical model side by side.

Run from the repo root:  python demo/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from hqc.baseline import count_params  # noqa: E402
from hqc.predict import N_LAYERS, N_QUBITS, Models, predict_both, preprocess_drawing, train_models  # noqa: E402

MODELS: Models = train_models()
SPLIT = MODELS.split
A, B = SPLIT.classes


def digit_image(x_scaled: np.ndarray) -> Image.Image:
    raw = SPLIT.scaler.inverse_transform(x_scaled.reshape(1, 64)).reshape(8, 8)
    img = (np.clip(raw, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(img).resize((160, 160), Image.NEAREST)


def fmt(res: dict) -> tuple[dict, dict]:
    return (
        {f"digit {k}": v for k, v in res["hybrid"]["probs"].items()},
        {f"digit {k}": v for k, v in res["classical"]["probs"].items()},
    )


def pick(idx: int):
    idx = int(idx)
    x = SPLIT.x_test[idx : idx + 1]
    truth = MODELS.label(int(SPLIT.y_test[idx]))
    res = predict_both(MODELS, x)
    h, c = fmt(res)
    verdict = f"True digit: **{truth}**. Hybrid says **{res['hybrid']['prediction']}**, classical says **{res['classical']['prediction']}**."
    return digit_image(x), h, c, verdict


def draw(img):
    x = preprocess_drawing(img, SPLIT.scaler)
    if x is None:
        return None, None, "Draw a digit first."
    res = predict_both(MODELS, x)
    h, c = fmt(res)
    return h, c, (
        f"Hybrid says **{res['hybrid']['prediction']}**, classical says **{res['classical']['prediction']}**. "
        f"Both models only know {A} and {B}, so any drawing is forced into one of those two."
    )


with gr.Blocks(title="Hybrid quantum-classical digit classifier") as app:
    gr.Markdown(
        f"# Hybrid quantum-classical digit classifier\n"
        f"Task: tell **{A}** from **{B}** in 8x8 images. Left: a hybrid model ({N_QUBITS} qubits, {N_LAYERS} layers, "
        f"{count_params(MODELS.hybrid)} parameters, simulated). Right: a classical net of about the same size "
        f"({count_params(MODELS.classical)} parameters). Both trained here on one seed, 60 epochs. "
        f"Held-out accuracy: hybrid {MODELS.hybrid_test_acc:.1%}, classical {MODELS.classical_test_acc:.1%} "
        f"(91 test images, so differences of a point or two are noise). "
        f"In the full sweep the classical model matched or beat the hybrid everywhere; see results/RESULTS.md."
    )
    with gr.Tab("Pick a test digit"):
        idx = gr.Slider(0, len(SPLIT.y_test) - 1, value=0, step=1, label="Test image number")
        with gr.Row():
            image = gr.Image(label="Image (8x8, enlarged)", height=200, width=200)
            h1 = gr.Label(label="Hybrid (quantum)")
            c1 = gr.Label(label="Classical")
        v1 = gr.Markdown()
        idx.change(pick, idx, [image, h1, c1, v1])
        app.load(pick, idx, [image, h1, c1, v1])
    with gr.Tab("Draw a digit"):
        gr.Markdown(f"Draw a {A} or a {B}. First click the brush tool (top-left of the canvas), then draw big and centred. It is shrunk to 8x8, which loses a lot of detail, so expect mistakes.")
        pad = gr.Paint(
            label="Draw here",
            type="numpy",
            canvas_size=(400, 400),
            fixed_canvas=True,
            brush=gr.Brush(default_size=22, colors=["#000000"], color_mode="fixed"),
        )
        go = gr.Button("Classify")
        with gr.Row():
            h2 = gr.Label(label="Hybrid (quantum)")
            c2 = gr.Label(label="Classical")
        v2 = gr.Markdown()
        go.click(draw, pad, [h2, c2, v2])

if __name__ == "__main__":
    import os
    app.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)))
