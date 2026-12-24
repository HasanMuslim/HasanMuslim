#!/usr/bin/env python3
"""Render a GitHub stats card and featured-repo cards as SVG files. Stdlib only.

    GITHUB_TOKEN=... python scripts/cards.py --user HasanMuslim --projects assets/projects.json --out assets

Writes <out>/card-stats-{dark,light}.svg, <out>/card-languages-{dark,light}.svg and, for each repo in projects.json,
<out>/card-<repo>-{dark,light}.svg. The files live in this repo, so the README
never depends on a shared public stats service being up.

Without a token the contribution and streak tiles are left out (they need the
GraphQL API); the rest still renders.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.github.com"
UA = "profile-cards"

THEMES = {
    "dark": {"bg": "#0d1117", "border": "#30363d", "title": "#7dd3fc", "text": "#c9d1d9",
             "muted": "#8b949e", "value": "#e6edf3", "rule": "#21262d"},
    "light": {"bg": "#ffffff", "border": "#d0d7de", "title": "#0e7490", "text": "#24292f",
              "muted": "#57606a", "value": "#1f2328", "rule": "#eaeef2"},
}
LANG_COLORS = {
    "Python": "#3572A5", "Java": "#b07219", "Kotlin": "#A97BFF", "Jupyter Notebook": "#DA5B0B",
    "JavaScript": "#f1e05a", "TypeScript": "#3178c6", "CSS": "#663399", "HTML": "#e34c26",
    "Vue": "#41b883", "Dart": "#00B4AB", "C#": "#178600", "C": "#555555", "C++": "#f34b7d", "Shell": "#89e051",
}
SANS = "ui-sans-serif,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"

# 16x16 octicons (star, repo-forked)
STAR = ("M8 .25a.75.75 0 0 1 .673.418l1.882 3.815 4.21.612a.75.75 0 0 1 .416 1.279l-3.046 2.97.719 "
        "4.192a.751.751 0 0 1-1.088.791L8 12.347l-3.766 1.98a.75.75 0 0 1-1.088-.79l.72-4.194L.818 "
        "6.374a.75.75 0 0 1 .416-1.28l4.21-.611L7.327.668A.75.75 0 0 1 8 .25Z")
FORK = ("M5 5.372v.878c0 .414.336.75.75.75h4.5a.75.75 0 0 0 .75-.75v-.878a2.25 2.25 0 1 1 1.5 0v.878a2.25 "
        "2.25 0 0 1-2.25 2.25h-1.5v2.128a2.251 2.251 0 1 1-1.5 0V8.5h-1.5A2.25 2.25 0 0 1 3.5 "
        "6.25v-.878a2.25 2.25 0 1 1 1.5 0ZM5 3.25a.75.75 0 1 0-1.5 0 .75.75 0 0 0 1.5 0Zm6.75.75a.75.75 0 "
        "1 0 0-1.5.75.75 0 0 0 0 1.5Zm-3 8.75a.75.75 0 1 0-1.5 0 .75.75 0 0 0 1.5 0Z")


# --------------------------------------------------------------------------- #
# GitHub API
# --------------------------------------------------------------------------- #
def _request(url: str, token: str | None, body: dict | None = None):
    headers = {"User-Agent": UA, "Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def owned_repos(user: str, token: str | None) -> list[dict]:
    repos, page = [], 1
    while True:
        batch = _request(f"{API}/users/{user}/repos?type=owner&per_page=100&page={page}", token)
        repos += batch
        if len(batch) < 100:
            return repos
        page += 1


def contributions(user: str, token: str) -> tuple[int, int, int]:
    """(contributions in the last year, current streak, longest streak)."""
    query = """query($login:String!){user(login:$login){contributionsCollection{
      contributionCalendar{totalContributions weeks{contributionDays{date contributionCount}}}}}}"""
    res = _request(f"{API}/graphql", token, {"query": query, "variables": {"login": user}})
    if "errors" in res:
        raise RuntimeError(res["errors"][0].get("message", "graphql error"))
    cal = res["data"]["user"]["contributionsCollection"]["contributionCalendar"]
    days = [d for w in cal["weeks"] for d in w["contributionDays"]]
    days.sort(key=lambda d: d["date"])
    longest = run = 0
    for d in days:
        run = run + 1 if d["contributionCount"] else 0
        longest = max(longest, run)
    today = dt.date.today().isoformat()
    tail = [d for d in days if d["date"] <= today]
    if tail and tail[-1]["contributionCount"] == 0:  # today not counted yet
        tail = tail[:-1]
    current = 0
    for d in reversed(tail):
        if not d["contributionCount"]:
            break
        current += 1
    return cal["totalContributions"], current, longest


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def esc(s: str) -> str:
    return html.escape(s, quote=True)


def text_w(s: str, size: float) -> float:
    return len(s) * size * 0.5


def wrap(text: str, size: float, width: float, max_lines: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        cand = f"{cur} {word}".strip()
        if text_w(cand, size) <= width:
            cur = cand
            continue
        lines.append(cur)
        cur = word
        if len(lines) == max_lines:
            break
    if len(lines) < max_lines and cur:
        lines.append(cur)
    if len(lines) == max_lines and " ".join(lines) != " ".join(text.split()):
        lines[-1] = lines[-1].rstrip(".,;") + "…"
    return lines


def frame(w: int, h: int, c: dict, label: str, body: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-label="{esc(label)}" font-family="{SANS}"><title>{esc(label)}</title>'
            f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{c["bg"]}" '
            f'stroke="{c["border"]}"/>{body}</svg>')


def render_stats(user: str, tiles: list[tuple[str, str]], theme: str) -> str:
    c = THEMES[theme]
    w = 480
    rows = (len(tiles) + 2) // 3
    h = 62 + rows * 46 + 14
    body = [f'<text x="22" y="36" font-size="15" font-weight="700" fill="{c["title"]}">{esc(user)}</text>',
            f'<text x="{w - 22}" y="36" font-size="11" text-anchor="end" fill="{c["muted"]}">on GitHub</text>',
            f'<line x1="22" y1="48" x2="{w - 22}" y2="48" stroke="{c["rule"]}"/>']
    for i, (value, label) in enumerate(tiles):
        x = 22 + (i % 3) * 148
        y = 76 + (i // 3) * 46
        body.append(f'<text x="{x}" y="{y}" font-size="22" font-weight="700" fill="{c["value"]}">{esc(value)}</text>'
                    f'<text x="{x}" y="{y + 17}" font-size="10.5" fill="{c["muted"]}">{esc(label)}</text>')
    return frame(w, h, c, f"{user} GitHub statistics", "".join(body))


def render_repo(title: str, desc: str, lang: str | None, stars: int, forks: int, theme: str) -> str:
    c = THEMES[theme]
    w, h = 400, 150
    body = [f'<svg x="20" y="20" width="16" height="16" viewBox="0 0 16 16"><path fill="{c["muted"]}" '
            'd="M2 2.5A2.5 2.5 0 0 1 4.5 0h8.75a.75.75 0 0 1 .75.75v12.5a.75.75 0 0 1-.75.75h-2.5a.75.75 0 0 1 '
            '0-1.5h1.75v-2h-8a1 1 0 0 0-.714 1.7.75.75 0 1 1-1.072 1.05A2.495 2.495 0 0 1 2 11.5Zm10.5-1h-8a1 1 0 '
            '0 0-1 1v6.708A2.486 2.486 0 0 1 4.5 9h8ZM5 12.25a.25.25 0 0 1 .25-.25h3.5a.25.25 0 0 1 .25.25v3.25a.25.25 '
            '0 0 1-.4.2l-1.45-1.087a.249.249 0 0 0-.3 0L5.4 15.7a.25.25 0 0 1-.4-.2Z"/></svg>',
            f'<text x="44" y="33" font-size="15" font-weight="700" fill="{c["title"]}">{esc(title)}</text>']
    for i, line in enumerate(wrap(desc, 12, w - 40, 3)):
        body.append(f'<text x="20" y="{62 + i * 18}" font-size="12" fill="{c["text"]}">{esc(line)}</text>')
    x = 20
    if lang:
        body.append(f'<circle cx="{x + 6}" cy="{h - 22}" r="6" fill="{LANG_COLORS.get(lang, c["muted"])}"/>'
                    f'<text x="{x + 18}" y="{h - 18}" font-size="12" fill="{c["muted"]}">{esc(lang)}</text>')
        x += 30 + text_w(lang, 12)
    for icon, n in ((STAR, stars), (FORK, forks)):
        body.append(f'<svg x="{x:.0f}" y="{h - 30}" width="14" height="14" viewBox="0 0 16 16">'
                    f'<path fill="{c["muted"]}" d="{icon}"/></svg>'
                    f'<text x="{x + 19:.0f}" y="{h - 18}" font-size="12" fill="{c["muted"]}">{n}</text>')
        x += 50
    return frame(w, h, c, f"{title} repository", "".join(body))


def render_languages(shares: list[tuple[str, float]], subtitle: str, theme: str) -> str:
    """Donut on the left, ranked bars on the right. shares: (language, fraction) summing to 1."""
    import math
    c = THEMES[theme]
    w, h = 480, 74 + max(len(shares), 5) * 26 + 6
    body = [f'<text x="22" y="36" font-size="15" font-weight="700" fill="{c["title"]}">Most used languages</text>',
            f'<text x="{w - 22}" y="36" font-size="11" text-anchor="end" fill="{c["muted"]}">{esc(subtitle)}</text>',
            f'<line x1="22" y1="48" x2="{w - 22}" y2="48" stroke="{c["rule"]}"/>']
    # Donut: one arc per language, small gaps between them.
    cx, cy, r, sw = 92, 48 + (h - 48) / 2, 54, 18
    circ = 2 * math.pi * r
    body.append(f'<circle cx="{cx}" cy="{cy:.1f}" r="{r}" fill="none" stroke="{c["rule"]}" stroke-width="{sw}"/>')
    offset = 0.0
    for lang, frac in shares:
        seg = max(circ * frac - 2.2, 0.6)
        body.append(f'<circle cx="{cx}" cy="{cy:.1f}" r="{r}" fill="none" stroke="{lang_color(lang, c)}" '
                    f'stroke-width="{sw}" stroke-dasharray="{seg:.2f} {circ:.2f}" stroke-dashoffset="{-offset:.2f}" '
                    f'transform="rotate(-90 {cx} {cy:.1f})"/>')
        offset += circ * frac
    top = shares[0]
    body.append(f'<text x="{cx}" y="{cy - 2:.1f}" text-anchor="middle" font-size="17" font-weight="700" '
                f'fill="{c["value"]}">{top[1] * 100:.0f}%</text>'
                f'<text x="{cx}" y="{cy + 14:.1f}" text-anchor="middle" font-size="10.5" fill="{c["muted"]}">'
                f'{esc(top[0])}</text>')
    # Ranked list with bars scaled to the largest share.
    x0, bar_w = 186, 190
    big = shares[0][1] or 1
    for i, (lang, frac) in enumerate(shares):
        y = 74 + i * 26
        col = lang_color(lang, c)
        body.append(f'<circle cx="{x0 + 4}" cy="{y - 4}" r="4.5" fill="{col}"/>'
                    f'<text x="{x0 + 14}" y="{y}" font-size="12" fill="{c["text"]}">{esc(lang)}</text>'
                    f'<text x="{w - 22}" y="{y}" font-size="12" text-anchor="end" fill="{c["muted"]}">'
                    f'{frac * 100:.1f}%</text>'
                    f'<rect x="{x0 + 14}" y="{y + 5}" width="{bar_w + 58}" height="4" rx="2" fill="{c["rule"]}"/>'
                    f'<rect x="{x0 + 14}" y="{y + 5}" width="{max((bar_w + 58) * frac / big, 3):.1f}" height="4" '
                    f'rx="2" fill="{col}"/>')
    return frame(w, int(h), c, "Most used languages", "".join(body))


def lang_color(lang: str, c: dict) -> str:
    return LANG_COLORS.get(lang, c["muted"])


def top_shares(pairs: list[tuple[str, float]], limit: int = 7) -> list[tuple[str, float]]:
    ranked = sorted(pairs, key=lambda kv: -kv[1])
    head, tail = ranked[:limit], ranked[limit:]
    if tail:
        head.append(("Other", sum(v for _, v in tail)))
    total = sum(v for _, v in head) or 1.0
    return [(k, v / total) for k, v in head]


def language_shares(repos: list[dict], token: str | None, limit: int = 7) -> tuple[list[tuple[str, float]], int]:
    """Each non-fork repo counts once, split by its own language bytes, so one huge
    notebook cannot drown out every other project."""
    totals: dict[str, float] = {}
    counted = 0
    for r in repos:
        if r["fork"]:
            continue
        langs = _request(r["languages_url"], token)
        size = sum(langs.values())
        if not size:
            continue
        counted += 1
        for lang, b in langs.items():
            totals[lang] = totals.get(lang, 0.0) + b / size
    return top_shares(list(totals.items()), limit), counted


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render GitHub stats and repo cards.")
    ap.add_argument("--user", required=True)
    ap.add_argument("--projects", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN") or None
    args.out.mkdir(parents=True, exist_ok=True)

    profile = _request(f"{API}/users/{args.user}", token)
    repos = owned_repos(args.user, token)
    by_name = {r["name"]: r for r in repos}
    stars = sum(r["stargazers_count"] for r in repos if not r["fork"])
    tiles = [(f"{stars:,}", "Total stars"), (str(profile["public_repos"]), "Public repos"),
             (f'{profile["followers"]:,}', "Followers")]
    full = False
    if token:
        try:
            total, current, longest = contributions(args.user, token)
            tiles += [(f"{total:,}", "Contributions (1y)"), (f"{current} d", "Current streak"),
                      (f"{longest} d", "Longest streak")]
            full = True
        except (urllib.error.URLError, RuntimeError, KeyError, TypeError) as exc:
            print(f"warning: contribution stats skipped: {exc}", file=sys.stderr)
    # Never replace a complete card with a partial one (e.g. a token without GraphQL access).
    keep_stats = not full and (args.out / "card-stats-dark.svg").exists()
    lang_file = args.out / "languages.json"
    if lang_file.exists():  # written by scripts/languages.py, covers private and org repos too
        data = json.loads(lang_file.read_text(encoding="utf-8"))
        shares = top_shares([(s["language"], s["share"]) for s in data["shares"]])
        subtitle = f'{data["contributions"]} commits/PRs · {data["repos"]} repos'
    else:  # fallback: public repos only
        shares, counted = language_shares(repos, token)
        subtitle = f"across {counted} public repos"
    for theme in THEMES:
        if not keep_stats:
            (args.out / f"card-stats-{theme}.svg").write_text(render_stats(args.user, tiles, theme), encoding="utf-8")
        if shares:
            (args.out / f"card-languages-{theme}.svg").write_text(
                render_languages(shares, subtitle, theme), encoding="utf-8")

    spec = json.loads(args.projects.read_text(encoding="utf-8"))
    for p in spec["projects"]:
        repo = by_name.get(p["repo"])
        if repo is None:
            print(f"warning: {p['repo']} not found or not public, card skipped", file=sys.stderr)
            continue
        desc = p.get("description") or repo.get("description") or ""
        for theme in THEMES:
            svg = render_repo(p.get("title") or repo["name"], desc, repo.get("language"),
                              repo["stargazers_count"], repo["forks_count"], theme)
            (args.out / f"card-{p['repo']}-{theme}.svg").write_text(svg, encoding="utf-8")
    print(f"wrote stats card ({len(tiles)} tiles) and {len(spec['projects'])} repo cards to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
