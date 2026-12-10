# Demo

Gradio app: pick a held-out test digit or draw one, and see the hybrid model and a parameter-matched classical net side by side.

```
pip install -r demo/requirements.txt
python demo/app.py        # from the repo root; opens on http://127.0.0.1:7860
```

Both models are trained at startup (about a second or two, one seed, 60 epochs). The page shows their held-out accuracy and parameter counts.

In the draw tab, click the brush tool first, then draw big and centred. The drawing is cropped, padded to a square and shrunk to 8x8, which loses detail, and both models only know the two trained digits, so any drawing is forced into one of them.

Not deployed. To put it on Hugging Face Spaces: create a Gradio Space, copy `src/`, `demo/app.py` and `demo/requirements.txt` into it, and make `app.py` the entry point (the `sys.path` line at the top of `demo/app.py` expects `src/` one folder up, so adjust it to the Space layout).

Screenshots: `demo-pick.png`, `demo-draw.png`.
