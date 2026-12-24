#!/usr/bin/env python3
"""Draw a radar (spider) chart from a small JSON file. Stdlib only.

    python scripts/radar.py --data assets/skills.json -o assets/radar [--values]

JSON shape: {"title": "...", "axes": [{"label": "...", "value": 0-100}, ...]}
Writes <out>-dark.svg and <out>-light.svg.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

THEMES = {
    "dark": {"bg": "#0d1117", "border": "#30363d", "ring": "#21262d", "spoke": "#30363d",
             "fill": "#22d3ee", "stroke": "#7dd3fc", "text": "#c9d1d9", "muted": "#8b949e",
             "title": "#7dd3fc"},
    "light": {"bg": "#ffffff", "border": "#d0d7de", "ring": "#eaeef2", "spoke": "#d0d7de",
              "fill": "#0891b2", "stroke": "#0e7490", "text": "#24292f", "muted": "#57606a",
              "title": "#0e7490"},
}

SANS = "ui-sans-serif,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def point(cx: float, cy: float, r: float, i: int, n: int) -> tuple[float, float]:
    a = -math.pi / 2 + 2 * math.pi * i / n
    return cx + r * math.cos(a), cy + r * math.sin(a)


def render(title: str, axes: list[dict], theme: str, show_values: bool, w: int = 480, h: int = 420) -> str:
    c = THEMES[theme]
    n = len(axes)
    cx, cy, r = w / 2, h / 2 + 16, h * 0.29
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="{esc(title)}" font-family="{SANS}">',
        f"<title>{esc(title)}</title>",
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{c["bg"]}" stroke="{c["border"]}"/>',
        f'<text x="{w / 2}" y="32" text-anchor="middle" font-size="15" font-weight="700" fill="{c["title"]}">{esc(title)}</text>',
    ]
    for k in range(1, 5):
        ring = " ".join(f"{x:.1f},{y:.1f}" for x, y in (point(cx, cy, r * k / 4, i, n) for i in range(n)))
        parts.append(f'<polygon points="{ring}" fill="none" stroke="{c["ring"]}" stroke-width="1"/>')
    for i in range(n):
        x, y = point(cx, cy, r, i, n)
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="{c["spoke"]}"/>')

    vals = [max(0, min(100, float(a["value"]))) / 100 for a in axes]
    shape = [point(cx, cy, r * v, i, n) for i, v in enumerate(vals)]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in shape)
    parts.append(f'<polygon points="{pts}" fill="{c["fill"]}" fill-opacity="0.22" stroke="{c["stroke"]}" '
                 'stroke-width="2" stroke-linejoin="round"/>')
    for x, y in shape:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{c["stroke"]}"/>')

    for i, a in enumerate(axes):
        x, y = point(cx, cy, r + 22, i, n)
        anchor = "middle" if abs(x - cx) < 8 else ("start" if x > cx else "end")
        dy = -4 if y < cy - r * 0.8 else (12 if y > cy + r * 0.8 else 4)
        parts.append(f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" font-size="12" '
                     f'fill="{c["text"]}">{esc(a["label"])}')
        if show_values:
            parts.append(f'<tspan fill="{c["muted"]}" font-size="11"> {int(a["value"])}</tspan>')
        parts.append("</text>")
    parts.append("</svg>")
    return "".join(parts)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Render a radar chart from JSON.")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("-o", "--out", required=True, help="output prefix, e.g. assets/radar")
    ap.add_argument("--values", action="store_true", help="print each value next to its label")
    args = ap.parse_args(argv)
    spec = json.loads(args.data.read_text(encoding="utf-8"))
    if len(spec["axes"]) < 3:
        raise SystemExit("a radar needs at least 3 axes")
    for theme in THEMES:
        path = Path(f"{args.out}-{theme}.svg")
        path.write_text(render(spec.get("title", ""), spec["axes"], theme, args.values), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
