# Fourier Text MLP

![text_learning_loop](https://github.com/user-attachments/assets/feb59c5b-1acf-4741-a6d2-cda2431006bd)

Animate a coordinate-based MLP with Fourier features as it learns to paint ASCII text into a heatmap.

Visualize the convergence !

## How It Works
- `run.py` loads the config, rasterizes the target string into a square mask, and flattens every pixel into coordinate/value pairs.
- A Fourier-feature MLP (sin/cos positional features + 6×512 GELU layers) is trained with AdamW to predict the mask.
- Periodic full-grid evaluations are color-mapped and stitched into an animated GIF so you can watch the implicit field sharpen over time.

## Configure It
Edit `config.py` (already checked in) before running:
- `TEXT_PROMPT`: the sentence you want rendered.
- `CANVAS_BASE`, `FONT_SIZE`, `PADDING`: control resolution and layout.
- `TRAINING_STEPS`, `CAPTURE_EVERY`, `FOURIER_BANDS`, etc.: tune convergence speed vs. visual detail.

## Run It
- Install the dependences (torch, etc) and use run.py
