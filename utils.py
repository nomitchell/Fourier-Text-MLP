from __future__ import annotations

import os
import random
from typing import List

import numpy as np
import torch
from matplotlib import cm
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.utils.data import TensorDataset

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_parent(path):
    path.parent.mkdir(parents=True, exist_ok=True)


def text_dimensions(font, text):
    if hasattr(font, "getbbox"):
        left, top, right, bottom = font.getbbox(text)
        return int(right - left), int(bottom - top)
    if hasattr(font, "getsize"):
        w, h = font.getsize(text)
        return int(w), int(h)
    mask = font.getmask(text)
    return mask.size


def times_font(font_size):
    candidates = [
        "C:/Windows/Fonts/times.ttf",
        "C:/Windows/Fonts/timesbd.ttf",
        "C:/Windows/Fonts/timesi.ttf",
        "C:/Windows/Fonts/timesbi.ttf",
        "/Library/Fonts/Times New Roman.ttf",
        "/System/Library/Fonts/Times.ttc",
        "Times New Roman.ttf",
        "times.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, font_size)
            except OSError:
                continue
    # if nothing else use default
    return ImageFont.load_default()

# ---

def render_text_mask(text, base_size, font_size, padding, blur_sigma):
    
    font = times_font(font_size)
    text_w, text_h = text_dimensions(font, text)
    canvas_size = max(base_size, text_w + padding * 2, text_h + padding * 2)

    canvas = Image.new("L", (canvas_size, canvas_size), color=0)
    draw = ImageDraw.Draw(canvas)
    text_xy = ((canvas_size - text_w) // 2, (canvas_size - text_h) // 2)
    draw.text(text_xy, text, fill=255, font=font)

    if blur_sigma > 0:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=blur_sigma))

    arr = np.array(canvas, dtype=np.float32) / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    return arr


def build_coordinate_dataset(mask):
    h, w = mask.shape
    xs = np.linspace(-1.0, 1.0, num=w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, num=h, dtype=np.float32)[::-1]
    grid_x, grid_y = np.meshgrid(xs, ys)

    coords = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2).astype(np.float32)
    labels = mask.reshape(-1, 1).astype(np.float32)

    coord_tensor = torch.from_numpy(coords)
    label_tensor = torch.from_numpy(labels)
    dataset = TensorDataset(coord_tensor, label_tensor)

    return dataset, coord_tensor, (h, w)

def render_frame(model, coords_device, grid_shape, target_mask, step, total_steps, device, eval_chunk):
    model.eval()
    preds: List[torch.Tensor] = []
    with torch.no_grad():
        for chunk in torch.split(coords_device, eval_chunk):
            preds.append(torch.sigmoid(model(chunk)).cpu())
    heat = torch.cat(preds, dim=0).numpy().reshape(grid_shape)
    heat = np.clip(heat, 0.0, 1.0)

    cmap = cm.get_cmap("turbo")
    color = (cmap(heat)[..., :3] * 255).astype(np.uint8)

    '''highlight = target_mask > 0.4
    color[highlight] = np.clip(color[highlight] * 0.5 + np.array([120, 120, 120]), 0, 255)'''

    frame = Image.fromarray(color, mode="RGB")
    return np.array(frame)