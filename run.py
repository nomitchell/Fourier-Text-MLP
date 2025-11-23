from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import List, Tuple

import imageio
import numpy as np
import torch
from matplotlib import cm
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from utils import ensure_parent, seed_everything, render_text_mask, build_coordinate_dataset, render_frame
from models import CoordMLP

# config --------------

TEXT_PROMPT = "Hello GITHUB World" # enter the string you want here
OUTPUT_GIF = Path("generator_samples/text_learning.gif")

CANVAS_BASE = 350
FONT_SIZE = 40
PADDING = 30
MASK_SIGMA = 1.5

BATCH_SIZE = 8192
TRAINING_STEPS = 36
CAPTURE_EVERY = 10
LEARNING_RATE = 1e-2
HIDDEN_WIDTH = 512
HIDDEN_LAYERS = 6

USE_FOURIER_FEATURES = True
FOURIER_BANDS = 32
FOURIER_MAX_FREQ = 24.0
COORD_JITTER = 0.0025
LR_MIN_FACTOR = 0.05
PATIENCE = 8000
EVAL_CHUNK = 131072
FPS = 24

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------

# Training

def train_with_animation(model, dataset, grid_coords, grid_shape, target_mask, patience):
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=TRAINING_STEPS, eta_min=LEARNING_RATE * LR_MIN_FACTOR
    )

    label_mean = dataset.tensors[1].mean().item()
    pos_weight_value = max((1.0 - label_mean) / max(label_mean, 1e-4), 1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight_value, device=DEVICE))

    grid_coords = grid_coords.to(DEVICE, non_blocking=True)
    frames: List[np.ndarray] = []
    step = 0
    best_loss = float('inf')
    frames.append(
        render_frame(model, grid_coords, grid_shape, target_mask, step=0, total_steps=TRAINING_STEPS, eval_chunk=EVAL_CHUNK, device=DEVICE)
    )

    PAT = patience

    while step < TRAINING_STEPS:
        for batch_coords, batch_labels in dataloader:
            batch_coords = batch_coords.to(DEVICE)
            batch_labels = batch_labels.to(DEVICE)

            if COORD_JITTER > 0:
                jitter = torch.randn_like(batch_coords) * COORD_JITTER
                batch_coords = torch.clamp(batch_coords + jitter, -1.0, 1.0)

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_coords)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            scheduler.step()

            if step % CAPTURE_EVERY == 0 or step == TRAINING_STEPS:
                frames.append(
                    render_frame(
                        model,
                        grid_coords,
                        grid_shape,
                        target_mask,
                        step=step,
                        total_steps=TRAINING_STEPS,
                        eval_chunk=EVAL_CHUNK,
                        device=DEVICE
                    )
                )

            if loss.item() < best_loss:
                best_loss = loss.item()
                patience = PAT
            else:
                patience -= 1

            step += 1
            print(f"Step {step}/{TRAINING_STEPS}, Loss: {loss.item():.4f}, Best Loss: {best_loss:.4f}, Patience: {patience}")

            if step >= TRAINING_STEPS or patience <= 0:
                print(f"Training finished at step {step}, best loss: {best_loss:.4f}")
                break
        if patience <= 0:
            break

    return frames

# ---

def main():
    seed_everything(SEED)
    ensure_parent(OUTPUT_GIF)

    print(f"Rendering text mask for: \"{TEXT_PROMPT}\"")
    mask = render_text_mask(TEXT_PROMPT, base_size=CANVAS_BASE, font_size=FONT_SIZE, padding=PADDING, blur_sigma=MASK_SIGMA)

    print("Preparing coordinate dataset...")
    dataset, grid_coords, grid_shape = build_coordinate_dataset(mask)

    model = CoordMLP(
        hidden=HIDDEN_WIDTH,
        layers=HIDDEN_LAYERS,
        use_fourier=USE_FOURIER_FEATURES,
        fourier_bands=FOURIER_BANDS,
        max_freq=FOURIER_MAX_FREQ,
    ).to(DEVICE)

    print(f"Training on {DEVICE} for {TRAINING_STEPS} steps...")
    frames = train_with_animation(model, dataset, grid_coords, grid_shape, mask, PATIENCE)

    print(f"Saving GIF to {OUTPUT_GIF.as_posix()} at {FPS} FPS with {len(frames)} frames...")
    imageio.mimsave(OUTPUT_GIF, frames, fps=FPS)
    print("Done")


if __name__ == "__main__":
    main()

