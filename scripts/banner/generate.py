#!/usr/bin/env python3
"""Render the animated profile banner (dark and light).

    python scripts/banner/generate.py

Reads the dot portrait from scripts/banner/data/portrait-{theme}.json (make it
with portrait.py) and writes assets/banner-{theme}.svg.

Left: the dot portrait. A subset of its dots ("travellers") leaves the face,
forms a glyph, holds, and flies home, once per glyph in GLYPHS. Right: a
terminal window that prints the ROWS below. Pure SVG + SMIL, so GitHub
animates it inside an <img>. Edit ROWS / GLYPHS / THEMES and re-run.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
ASSETS = ROOT / "assets"
FONTS = Path("C:/Windows/Fonts")

W, H = 1180, 610
PX, PY, PBOX = 34, 52, 520          # portrait square on the canvas
TERM_X, TERM_Y, TERM_W, TERM_H = 588, 40, 560, 530

TRAVELLERS = 900
INTRO = 2.6                          # seconds for dots to gather into the face
HOLD_FACE, MORPH, HOLD_GLYPH = 1.6, 1.0, 1.6
SEED = 145207487

PROMPT = "hasan@github:~$"
COMMAND = "./profile.sh --live"

ROWS = [
    ("Subject", "Hasan Recep Müslim"),
    ("Role", "Jr. AI & Data Engineer"),
    ("Work", "Software Engineer Intern @ MotiveX Intelligence"),
    ("Prev", "Toyota Motor Mfg. Türkiye · Aksigorta"),
    ("Origin", "Manisa, Türkiye"),
    ("Education", "Software Eng. · Manisa Celal Bayar Univ."),
    ("Focus", "AI & ML · NLP & LLM · Robotics"),
    ("Core.Lang", "Dart · TypeScript · Python · JavaScript · Java"),
    ("Core.ML", "scikit-learn · Pandas · XGBoost · LSTM"),
    ("Core.Backend", "Flask · Node.js · Express · gRPC"),
    ("Core.Mobile", "Flutter · Kotlin · Firebase"),
    ("Core.Data", "MongoDB · PostgreSQL · Docker"),
    ("Grid.Mail", "hasanmuslim29@gmail.com"),
    ("Grid.LinkedIn", "/in/hasan-recep-müslim-416444290"),
    ("Grid.GitHub", "HasanMuslim"),
    ("Grid.Instagram", "@hasanmuslim_"),
]

# (font file, text, size). Each glyph is rasterised once and sampled into dots.
# font "draw" means a shape drawn by draw_shape() instead of a font glyph.
GLYPHS = [
    ("draw", "neural-net", 0),
    ("consolab.ttf", "</>", 230),
    ("seguiemj.ttf", "\U0001F916", 300),   # robot
    ("segoeuib.ttf", "AI", 290),
]

THEMES = {
    "dark": {
        "bg": "#0A0F1C", "panel": "#0E1526", "bar": "#121B30", "line": "#22314A",
        "muted": "#7C8BA3", "text": "#DCE6F4", "key": "#7DD3FC",
        "portrait": "#7DD3FC", "traveller": "#A5F3FC", "accent": "#34D399",
        "grid": "#16213A",
    },
    "light": {
        "bg": "#F6F8FA", "panel": "#FFFFFF", "bar": "#EEF3F8", "line": "#CFDAE5",
        "muted": "#5B6B80", "text": "#132033", "key": "#0E7490",
        "portrait": "#0E7490", "traveller": "#0891B2", "accent": "#059669",
        "grid": "#E3EAF2",
    },
}

MONO = "'JetBrains Mono','SFMono-Regular',Consolas,'Liberation Mono',Menlo,monospace"


# --------------------------------------------------------------------------- #
# Points
# --------------------------------------------------------------------------- #
def load_portrait(theme: str) -> np.ndarray:
    data = json.loads((DATA / f"portrait-{theme}.json").read_text(encoding="utf-8"))
    scale = PBOX / data["box"]
    return np.asarray(data["points"], dtype=float) * scale + [PX, PY]


def _spread(pool: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Pick n points from pool, each as far as possible from those already picked."""
    if n <= 0 or len(pool) == 0:
        return np.empty((0, 2))
    pool = pool[rng.choice(len(pool), size=min(len(pool), n * 10), replace=False)]
    keep = [0]
    d = np.linalg.norm(pool - pool[0], axis=1)
    for _ in range(n - 1):
        i = int(np.argmax(d))
        keep.append(i)
        d = np.minimum(d, np.linalg.norm(pool - pool[i], axis=1))
    return pool[keep]


def shape_points(name: str, n: int) -> np.ndarray:
    """Shapes no font has, placed dot by dot. neural-net: a fully connected 3-4-2 network."""
    if name != "neural-net":
        raise ValueError(f"unknown shape {name}")
    layers, gap, r = [3, 4, 2], 96, 26
    xs = [0, 150, 300]
    nodes = [[(x, (i - (k - 1) / 2) * gap) for i in range(k)] for x, k in zip(xs, layers)]
    edges = [(p, q) for a, b in zip(nodes, nodes[1:]) for p in a for q in b]
    flat = [p for layer in nodes for p in layer]
    ring_n, core_n = 26, 5
    pts = []
    for x, y in flat:
        a = np.linspace(0, 2 * np.pi, ring_n, endpoint=False)
        pts += list(zip(x + r * np.cos(a), y + r * np.sin(a)))
        b = np.linspace(0, 2 * np.pi, core_n - 1, endpoint=False)
        pts += [(x, y)] + list(zip(x + 6 * np.cos(b), y + 6 * np.sin(b)))
    per_edge = max(2, (n - len(pts)) // len(edges))
    for (x1, y1), (x2, y2) in edges:
        length = np.hypot(x2 - x1, y2 - y1)
        t = np.linspace((r + 6) / length, 1 - (r + 6) / length, per_edge)
        pts += list(zip(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
    pts = np.asarray(pts, dtype=float)
    if len(pts) < n:  # park the remainder on node centres
        centres = np.asarray(flat, dtype=float)
        pts = np.concatenate([pts, centres[np.arange(n - len(pts)) % len(centres)]])
    return pts[:n]


def glyph_points(font: str, text: str, size: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n dots from a glyph: most on its lines and inner detail, the rest as fill."""
    canvas = 420
    img = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    if font == "draw":
        return _fit(shape_points(text, n))
    f = ImageFont.truetype(str(FONTS / font), size)
    draw.text((canvas / 2, canvas / 2), text, font=f, anchor="mm",
              fill=(255, 255, 255, 255), embedded_color=True)
    rgba = np.asarray(img).astype(float)
    solid = rgba[:, :, 3] > 90
    lum = rgba[:, :, :3].mean(axis=2) * solid
    grad = np.hypot(ndimage.sobel(lum, 0), ndimage.sobel(lum, 1))
    outline = solid & ~ndimage.binary_erosion(solid, iterations=2)
    detail = (grad > np.percentile(grad[solid], 80)) & solid
    lines = outline | detail
    fill = solid & ~ndimage.binary_dilation(lines, iterations=3)

    def coords(m: np.ndarray) -> np.ndarray:
        ys, xs = np.nonzero(m)
        return np.stack([xs, ys], axis=1).astype(float)

    n_lines = int(n * 0.68)
    pts = np.concatenate([_spread(coords(lines), n_lines, rng),
                          _spread(coords(fill), n - n_lines, rng)])
    if len(pts) < n:  # tiny glyphs: repeat dots rather than leave travellers idle
        pts = np.concatenate([pts, pts[rng.choice(len(pts), n - len(pts))]])
    return _fit(pts)


def _fit(pts: np.ndarray) -> np.ndarray:
    """Scale and centre a point set onto the face area of the portrait square."""
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    s = 330 / max(hi - lo)
    centre = np.array([PX + PBOX / 2, PY + PBOX * 0.46])
    return (pts - (lo + hi) / 2) * s + centre


def match(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Reorder dst so dot i of src travels to dst[i] with minimal total distance."""
    _, cols = linear_sum_assignment(cdist(src, dst))
    return dst[cols]


# --------------------------------------------------------------------------- #
# SVG helpers
# --------------------------------------------------------------------------- #
def f1(v: float) -> str:
    s = f"{v:.1f}"
    return s[:-2] if s.endswith(".0") else s


def dots_path(points: np.ndarray) -> str:
    # One zero-length segment per dot; round caps turn each into a circle.
    return "".join(f"M{f1(x)} {f1(y)}h0" for x, y in points)


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def mono_w(text: str, size: float) -> float:
    return len(text) * size * 0.6


def spline_keys(n: int) -> str:
    return ";".join(["0.45 0 0.25 1"] * n)


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def render(theme: str, portrait: np.ndarray, glyphs: list[np.ndarray], rng: np.random.Generator) -> str:
    c = THEMES[theme]
    idx = rng.choice(len(portrait), size=TRAVELLERS, replace=False)
    home = portrait[idx]
    rest = np.delete(portrait, idx, axis=0)
    shapes = [match(home, g) for g in glyphs]

    # Loop timeline: face hold, morph out, glyph hold, morph back - per glyph.
    seg = HOLD_FACE + MORPH + HOLD_GLYPH + MORPH
    loop = seg * len(shapes)
    times, frames, face_op = [0.0], [home], [1.0]
    t = 0.0
    for g in shapes:
        for dt, frame, op in ((HOLD_FACE, home, 1.0), (MORPH, g, 0.16),
                              (HOLD_GLYPH, g, 0.16), (MORPH, home, 1.0)):
            t += dt
            times.append(t)
            frames.append(frame)
            face_op.append(op)
    key_times = ";".join(f"{x / loop:.4f}" for x in times)
    n_seg = len(times) - 1

    scatter = np.column_stack([rng.uniform(PX - 20, PX + PBOX + 20, TRAVELLERS),
                               rng.uniform(PY - 30, PY + PBOX + 10, TRAVELLERS)])
    d_home = dots_path(home)

    line = f"{PROMPT} {COMMAND}"
    typing = ";".join(f1(mono_w(line[:i], 13) + 1) for i in range(len(PROMPT), len(line) + 1))

    out = []
    a = out.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
      f'role="img" aria-label="Hasan Recep Müslim - profile.sh --live">')
    a("<title>Hasan Recep Müslim - profile.sh --live</title>")
    a("<defs>"
      f'<pattern id="g" width="26" height="26" patternUnits="userSpaceOnUse">'
      f'<path d="M26 0H0V26" fill="none" stroke="{c["grid"]}" stroke-width="1"/></pattern>'
      f'<radialGradient id="glow" cx="0.5" cy="0.45" r="0.6">'
      f'<stop offset="0" stop-color="{c["portrait"]}" stop-opacity="0.13"/>'
      f'<stop offset="1" stop-color="{c["portrait"]}" stop-opacity="0"/></radialGradient>'
      f'<clipPath id="type"><rect x="{TERM_X + 22}" y="0" width="0" height="{H}">'
      f'<animate attributeName="width" values="{typing}" calcMode="discrete" begin="0.3s" dur="1.3s" fill="freeze"/>'
      "</rect></clipPath>"
      "</defs>")
    a(f'<rect width="{W}" height="{H}" rx="14" fill="{c["bg"]}"/>')
    a(f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="13" fill="url(#g)" opacity="0.55"/>')
    a(f'<rect x="{PX}" y="{PY - 12}" width="{PBOX}" height="{PBOX + 12}" fill="url(#glow)"/>')

    # Portrait: static body + travellers.
    a(f'<g fill="none" stroke-linecap="round">')
    a(f'<path d="{dots_path(rest)}" stroke="{c["portrait"]}" stroke-width="2.3" opacity="0">'
      f'<animate attributeName="opacity" from="0" to="1" begin="0.4s" dur="{INTRO - 0.4}s" fill="freeze"/>'
      f'<animate attributeName="opacity" values="{";".join(str(v) for v in face_op)}" keyTimes="{key_times}" '
      f'calcMode="spline" keySplines="{spline_keys(n_seg)}" begin="{INTRO}s" dur="{loop:.1f}s" repeatCount="indefinite"/>'
      "</path>")
    a(f'<path d="{dots_path(scatter)}" stroke="{c["traveller"]}" stroke-width="2.6">'
      f'<animate attributeName="d" values="{dots_path(scatter)};{d_home}" keyTimes="0;1" calcMode="spline" '
      f'keySplines="0.3 0 0.2 1" dur="{INTRO}s" fill="freeze"/>'
      f'<animate attributeName="d" values="{";".join(dots_path(f) for f in frames)}" keyTimes="{key_times}" '
      f'calcMode="spline" keySplines="{spline_keys(n_seg)}" begin="{INTRO}s" dur="{loop:.1f}s" repeatCount="indefinite"/>'
      "</path></g>")
    a(f'<text x="{PX + 4}" y="{H - 16}" font-family="{MONO}" font-size="11" fill="{c["muted"]}">'
      f'render: portrait.dots  n={len(portrait)}  travellers={TRAVELLERS}</text>')

    # Terminal window.
    x0, y0 = TERM_X, TERM_Y
    a(f'<rect x="{x0}" y="{y0}" width="{TERM_W}" height="{TERM_H}" rx="12" fill="{c["panel"]}" stroke="{c["line"]}"/>')
    a(f'<path d="M{x0} {y0 + 12}a12 12 0 0 1 12-12h{TERM_W - 24}a12 12 0 0 1 12 12v22h-{TERM_W}z" fill="{c["bar"]}"/>')
    a(f'<line x1="{x0}" y1="{y0 + 34}" x2="{x0 + TERM_W}" y2="{y0 + 34}" stroke="{c["line"]}"/>')
    for i, col in enumerate(("#FF5F57", "#FEBC2E", "#28C840")):
        a(f'<circle cx="{x0 + 20 + i * 18}" cy="{y0 + 17}" r="5.5" fill="{col}"/>')
    a(f'<text x="{x0 + TERM_W / 2}" y="{y0 + 21}" text-anchor="middle" font-family="{MONO}" font-size="12" '
      f'fill="{c["muted"]}">hasan@github: ~/profile</text>')

    fs = 13
    lx = x0 + 22
    y = y0 + 64
    a(f'<g font-family="{MONO}" font-size="{fs}">')
    a(f'<g clip-path="url(#type)"><text x="{lx}" y="{y}"><tspan fill="{c["accent"]}">{esc(PROMPT)}</tspan>'
      f'<tspan fill="{c["text"]}"> {esc(COMMAND)}</tspan></text></g>')
    y += 28
    key_col = lx + 132
    for i, (k, v) in enumerate(ROWS):
        begin = 1.7 + i * 0.13
        kw = mono_w(k, fs)
        lead_from, lead_to = lx + kw + 8, key_col - 8
        a(f'<g opacity="0"><animate attributeName="opacity" from="0" to="1" begin="{begin:.2f}s" dur="0.25s" fill="freeze"/>'
          f'<text x="{lx}" y="{y}" fill="{c["key"]}">{esc(k)}</text>')
        if lead_to > lead_from:
            a(f'<line x1="{lead_from:.1f}" y1="{y - 4}" x2="{lead_to:.1f}" y2="{y - 4}" stroke="{c["muted"]}" '
              f'stroke-width="1.4" stroke-dasharray="1.4 4.6" stroke-linecap="round" opacity="0.7"/>')
        a(f'<text x="{key_col}" y="{y}" fill="{c["text"]}">{esc(v)}</text></g>')
        y += 23.4

    # Status line and blinking cursor.
    done = 1.7 + len(ROWS) * 0.13 + 0.3
    y += 10
    a(f'<g opacity="0"><animate attributeName="opacity" from="0" to="1" begin="{done:.2f}s" dur="0.3s" fill="freeze"/>'
      f'<line x1="{lx}" y1="{y - 18}" x2="{x0 + TERM_W - 22}" y2="{y - 18}" stroke="{c["line"]}"/>'
      f'<circle cx="{lx + 5}" cy="{y - 4.5}" r="4.5" fill="{c["accent"]}">'
      '<animate attributeName="opacity" values="1;0.25;1" dur="2.4s" repeatCount="indefinite"/></circle>'
      f'<text x="{lx + 18}" y="{y}" fill="{c["muted"]}">status: online · open to collaboration</text>'
      f'<text x="{lx}" y="{y + 30}" fill="{c["accent"]}">{esc(PROMPT)}</text>'
      f'<rect x="{lx + mono_w(PROMPT, fs) + 9}" y="{y + 18}" width="8.5" height="16" fill="{c["text"]}">'
      '<animate attributeName="opacity" values="1;1;0;0" keyTimes="0;0.5;0.5;1" dur="1.05s" repeatCount="indefinite"/>'
      "</rect></g>")
    a("</g></svg>")
    return "".join(out)


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    for theme in THEMES:
        rng = np.random.default_rng(SEED)
        portrait = load_portrait(theme)
        glyphs = [glyph_points(f, t, s, TRAVELLERS, rng) for f, t, s in GLYPHS]
        svg = render(theme, portrait, glyphs, rng)
        path = ASSETS / f"banner-{theme}.svg"
        path.write_text(svg, encoding="utf-8")
        print(f"{path.relative_to(ROOT)}: {len(svg) / 1024:.0f} KiB, {len(portrait)} dots")


if __name__ == "__main__":
    main()
