"""Inline SVG charts in the dashboard's industrial palette (concrete, black, safety yellow)."""
from __future__ import annotations

import math
from html import escape

INK = "#141414"
MUTED = "#6b6b66"
GRID = "#d9d8d2"
YELLOW = "#f2c200"
RED = "#d64541"
SITE_COLORS = {"WH-NORTH": "#141414", "WH-SOUTH": "#f2c200", "WH-EAST": "#2f7dbf"}
STAGE_COLORS = {"pick": "#141414", "pack": "#f2c200", "dock": "#2f7dbf"}
MONO = "font-family=\"'JetBrains Mono', Consolas, 'Courier New', monospace\""


def nice_max(v: float) -> float:
    if v <= 0:
        return 1.0
    exp = 10 ** math.floor(math.log10(v))
    return next(s * exp for s in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if v <= s * exp)


def _fmt(v: float, kind: str) -> str:
    if kind == "pct":
        return f"{v:.0%}"
    if kind == "h":
        return f"{v:.1f}h"
    return f"{v:,.0f}"


def _axes(out, left, top, w, h, y_min, y_max, kind, ticks=4):
    for k in range(ticks + 1):
        v = y_min + (y_max - y_min) * k / ticks
        y = top + h - h * (v - y_min) / (y_max - y_min)
        out.append(f'<line x1="{left}" x2="{left + w}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="{MUTED}">'
                   f'{_fmt(v, kind)}</text>')


def lines(x_labels: list[str], series: dict[str, list[float]], kind: str = "pct", y_min: float = 0.0,
          y_max: float | None = None, width: int = 720, height: int = 240, colors: dict | None = None,
          title: str = "") -> str:
    left, right, top, bottom = 52, 96, 10, 26
    w, h = width - left - right, height - top - bottom
    vals = [v for s in series.values() for v in s if v == v]
    y_max = y_max or nice_max(max(vals))
    n = len(x_labels)
    sx = lambda i: left + w * i / max(n - 1, 1)
    sy = lambda v: top + h - h * (v - y_min) / (y_max - y_min)
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}" {MONO}>']
    _axes(out, left, top, w, h, y_min, y_max, kind)
    step = max(1, n // 8)
    for i in range(0, n, step):
        out.append(f'<text x="{sx(i):.1f}" y="{height - 6}" text-anchor="middle" font-size="10" '
                   f'fill="{MUTED}">{escape(x_labels[i])}</text>')
    ends = []
    for j, (name, values) in enumerate(series.items()):
        color = (colors or SITE_COLORS).get(name, [INK, YELLOW, "#2f7dbf", RED][j % 4])
        pts = " ".join(f"{sx(i):.1f},{sy(max(v, y_min)):.1f}" for i, v in enumerate(values) if v == v)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
        ends.append([sy(max(values[-1], y_min)) + 4, color, f"{name} {_fmt(values[-1], kind)}"])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 13)
    for y, color, text in ends:
        out.append(f'<text x="{left + w + 6}" y="{y:.1f}" font-size="11" fill="{color}" '
                   f'font-weight="700">{escape(text)}</text>')
    out.append("</svg>")
    return "".join(out)


def grouped_bars(groups: list[str], series: dict[str, list[float]], kind: str = "h", width: int = 720,
                 height: int = 230, colors: dict | None = None, title: str = "") -> str:
    left, right, top, bottom = 52, 10, 22, 26
    w, h = width - left - right, height - top - bottom
    y_max = nice_max(max(v for s in series.values() for v in s) * 1.1)
    gw = w / len(groups)
    bw = gw * 0.7 / len(series)
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}" {MONO}>']
    _axes(out, left, top, w, h, 0, y_max, kind)
    for k, name in enumerate(series):
        color = (colors or STAGE_COLORS).get(name, YELLOW)
        out.append(f'<rect x="{left + k * 110}" y="2" width="10" height="10" fill="{color}"/>'
                   f'<text x="{left + k * 110 + 14}" y="11" font-size="11" fill="{INK}">{escape(name)}</text>')
    for i, g in enumerate(groups):
        x0 = left + i * gw + gw * 0.15
        for k, (name, values) in enumerate(series.items()):
            v = values[i]
            bh = h * v / y_max
            color = (colors or STAGE_COLORS).get(name, YELLOW)
            out.append(f'<rect x="{x0 + k * bw:.1f}" y="{top + h - bh:.1f}" width="{bw - 2:.1f}" '
                       f'height="{bh:.1f}" fill="{color}" stroke="{INK}" stroke-width=".6">'
                       f'<title>{escape(g)} {escape(name)}: {_fmt(v, kind)}</title></rect>')
        out.append(f'<text x="{left + (i + .5) * gw:.1f}" y="{height - 6}" text-anchor="middle" '
                   f'font-size="11" fill="{INK}" font-weight="700">{escape(g)}</text>')
    out.append("</svg>")
    return "".join(out)


def stacked_share(rows: list[str], parts: dict[str, list[float]], width: int = 720, bar_h: int = 30,
                  colors: dict | None = None, title: str = "") -> str:
    """One 100% bar per row (shares must sum to 1 per row)."""
    left, right = 90, 10
    w = width - left - right
    height = bar_h * len(rows) + 30
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}" {MONO}>']
    for k, name in enumerate(parts):
        color = (colors or STAGE_COLORS).get(name, YELLOW)
        out.append(f'<rect x="{left + k * 110}" y="{height - 14}" width="10" height="10" fill="{color}"/>'
                   f'<text x="{left + k * 110 + 14}" y="{height - 5}" font-size="11" fill="{INK}">{escape(name)}</text>')
    for i, r in enumerate(rows):
        y = i * bar_h
        out.append(f'<text x="{left - 8}" y="{y + bar_h * .6:.1f}" text-anchor="end" font-size="11" '
                   f'fill="{INK}" font-weight="700">{escape(r)}</text>')
        x = left
        for name, values in parts.items():
            v = values[i]
            color = (colors or STAGE_COLORS).get(name, YELLOW)
            out.append(f'<rect x="{x:.1f}" y="{y + 4}" width="{w * v:.1f}" height="{bar_h - 10}" fill="{color}" '
                       f'stroke="{INK}" stroke-width=".6"><title>{escape(r)} {escape(name)}: {v:.0%}</title></rect>')
            if v >= 0.08:
                text = "#fff" if color in (INK, "#2f7dbf") else INK
                out.append(f'<text x="{x + w * v / 2:.1f}" y="{y + bar_h * .6:.1f}" text-anchor="middle" '
                           f'font-size="11" fill="{text}">{v:.0%}</text>')
            x += w * v
    out.append("</svg>")
    return "".join(out)


def forecast_band(hist_dates: list[str], hist: list[float], fc_dates: list[str], fc: list[float],
                  upper: list[float], width: int = 720, height: int = 220, title: str = "") -> str:
    left, right, top, bottom = 56, 10, 10, 26
    w, h = width - left - right, height - top - bottom
    labels = hist_dates + fc_dates
    n = len(labels)
    y_max = nice_max(max(hist + upper) * 1.05)
    sx = lambda i: left + w * i / max(n - 1, 1)
    sy = lambda v: top + h - h * v / y_max
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}" {MONO}>']
    k0 = len(hist)
    out.append(f'<rect x="{sx(k0 - 0.5):.1f}" y="{top}" width="{left + w - sx(k0 - 0.5):.1f}" height="{h}" '
               f'fill="url(#hazard)" opacity=".18"/>')
    _axes(out, left, top, w, h, 0, y_max, "n")
    for i in range(0, n, 7):
        out.append(f'<text x="{sx(i):.1f}" y="{height - 6}" text-anchor="middle" font-size="10" '
                   f'fill="{MUTED}">{escape(labels[i])}</text>')
    band = [f"{sx(k0 + i):.1f},{sy(v):.1f}" for i, v in enumerate(upper)]
    base = [f"{sx(k0 + i):.1f},{sy(v):.1f}" for i, v in reversed(list(enumerate(fc)))]
    out.append(f'<polygon points="{" ".join(band + base)}" fill="{YELLOW}" opacity=".45"/>')
    out.append(f'<polyline points="{" ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(hist))}" '
               f'fill="none" stroke="{INK}" stroke-width="1.6"/>')
    out.append(f'<polyline points="{" ".join(f"{sx(k0 + i):.1f},{sy(v):.1f}" for i, v in enumerate(fc))}" '
               f'fill="none" stroke="{INK}" stroke-width="2.2" stroke-dasharray="5 3"/>')
    out.append("</svg>")
    return "".join(out)


def hbars(labels: list[str], values: list[float], kind: str = "pct", highlight: str | None = None,
          width: int = 520, bar_h: int = 26, title: str = "") -> str:
    left = 170
    v_max = nice_max(max(values) * 1.1)
    height = bar_h * len(labels) + 6
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}" {MONO}>']
    for i, (label, v) in enumerate(zip(labels, values)):
        y = i * bar_h
        bw = (width - left - 70) * v / v_max
        color = YELLOW if label == highlight else INK
        out.append(f'<text x="{left - 8}" y="{y + 17}" text-anchor="end" font-size="11" fill="{INK}">{escape(label)}</text>')
        out.append(f'<rect x="{left}" y="{y + 5}" width="{bw:.1f}" height="{bar_h - 10}" fill="{color}" stroke="{INK}" stroke-width=".6"/>')
        out.append(f'<text x="{left + bw + 6:.1f}" y="{y + 17}" font-size="11" fill="{INK}">{_fmt(v, kind)}</text>')
    out.append("</svg>")
    return "".join(out)
