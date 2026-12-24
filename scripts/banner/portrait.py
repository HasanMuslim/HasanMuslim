#!/usr/bin/env python3
"""Turn a head-and-shoulders photo into dot coordinates for the banner.

    python scripts/banner/portrait.py --photo path/to/photo.jpg

Writes scripts/banner/data/portrait-{dark,light}.json. Only the dot positions
are stored; the photo itself never enters the repository.

The subject is cut out from a plain backdrop (colour distance from the border
median), its tones are stretched, and a Floyd-Steinberg dither on a coarse grid
decides where a dot goes. Dark theme draws light dots where the photo is
bright; light theme draws dark dots where it is dark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

BOX = 520          # portrait is drawn in a BOX x BOX square
STEP = 3.2         # grid pitch in px; smaller means more dots
SEED = 20231609


def subject_mask(rgb: np.ndarray, threshold: float) -> np.ndarray:
    h, w, _ = rgb.shape
    b = max(4, h // 40)
    # Top and side strips only: the bottom edge is usually shoulders.
    border = np.concatenate([
        rgb[:b].reshape(-1, 3),
        rgb[: h // 2, :b].reshape(-1, 3),
        rgb[: h // 2, -b:].reshape(-1, 3),
    ])
    bg = np.median(border, axis=0)
    dist = np.abs(rgb.astype(float) - bg).sum(axis=2)
    mask = dist > threshold
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, n = ndimage.label(mask)
    if n:
        sizes = ndimage.sum(mask, labels, range(1, n + 1))
        mask = labels == (int(np.argmax(sizes)) + 1)
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_closing(mask, iterations=3)
    return ndimage.binary_fill_holes(mask)


def floyd_steinberg(density: np.ndarray) -> np.ndarray:
    d = density.astype(float).copy()
    h, w = d.shape
    out = np.zeros_like(d, dtype=bool)
    for y in range(h):
        for x in range(w):
            old = d[y, x]
            new = 1.0 if old >= 0.5 else 0.0
            out[y, x] = new > 0
            err = old - new
            if x + 1 < w:
                d[y, x + 1] += err * 7 / 16
            if y + 1 < h:
                if x > 0:
                    d[y + 1, x - 1] += err * 3 / 16
                d[y + 1, x] += err * 5 / 16
                if x + 1 < w:
                    d[y + 1, x + 1] += err * 1 / 16
    return out


def build(photo: Path, threshold: float) -> dict[str, list[list[float]]]:
    img = Image.open(photo).convert("RGB")
    side = min(img.size)
    img = img.crop(((img.width - side) // 2, 0, (img.width + side) // 2, side))
    n = int(BOX / STEP)
    rgb = np.asarray(img.resize((460, 460), Image.LANCZOS))
    mask_full = subject_mask(rgb, threshold)

    small = img.resize((n, n), Image.LANCZOS).filter(ImageFilter.UnsharpMask(2, 140, 2))
    lum = np.asarray(small.convert("L"), dtype=float)
    mask = np.asarray(Image.fromarray(mask_full.astype(np.uint8) * 255).resize((n, n), Image.BILINEAR)) > 127
    edge = mask & ~ndimage.binary_erosion(mask)

    # Local detail (eyes, brows, mouth): gradient of the blurred luminance.
    soft = ndimage.gaussian_filter(lum, 0.8)
    grad = np.hypot(ndimage.sobel(soft, 0), ndimage.sobel(soft, 1))
    grad = np.clip(grad / max(np.percentile(grad[mask], 97), 1.0), 0, 1) * mask

    inside = lum[mask]
    lo, hi = np.percentile(inside, 3), np.percentile(inside, 99.5)
    t = np.clip((lum - lo) / max(hi - lo, 1.0), 0, 1)

    rng = np.random.default_rng(SEED)
    out = {}
    for theme, tone in (("dark", t ** 1.7), ("light", (1 - t) ** 1.4)):
        density = np.where(mask, 0.05 + 0.85 * tone + 0.35 * grad, 0.0)
        density[edge] = np.maximum(density[edge], 0.85)
        dots = floyd_steinberg(density)
        ys, xs = np.nonzero(dots)
        jitter = rng.uniform(-0.35, 0.35, size=(len(xs), 2)) * STEP
        pts = np.stack([xs * STEP + STEP / 2, ys * STEP + STEP / 2], axis=1) + jitter
        out[theme] = np.round(pts, 1).tolist()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--photo", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=36.0,
                    help="colour distance from the backdrop that counts as subject")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    for theme, pts in build(args.photo, args.threshold).items():
        path = DATA / f"portrait-{theme}.json"
        path.write_text(json.dumps({"box": BOX, "points": pts}, separators=(",", ":")), encoding="utf-8")
        print(f"{path.relative_to(HERE.parents[1])}: {len(pts)} dots")


if __name__ == "__main__":
    main()
