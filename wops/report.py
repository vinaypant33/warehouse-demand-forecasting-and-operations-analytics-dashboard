"""One static HTML dashboard with CSS-only tabs: no JavaScript, no external files."""
from __future__ import annotations

import math
from datetime import date
from html import escape

import pandas as pd

from . import svg
from .config import SITES

CSS = """
:root { --ink:#141414; --concrete:#f4f4f0; --panel:#ffffff; --line:#d9d8d2; --yellow:#f2c200; --muted:#6b6b66; --red:#d64541; --green:#2e8b57; }
* { box-sizing: border-box; }
body { margin:0; background: var(--concrete); color: var(--ink); font: 14px/1.5 'Segoe UI', system-ui, sans-serif; }
.mono, h1, h2, .kpi b, th, .tabs label { font-family: 'JetBrains Mono', Consolas, 'Courier New', monospace; }
.hazard { height: 10px; background: repeating-linear-gradient(-45deg, var(--yellow) 0 14px, var(--ink) 14px 28px); }
header { padding: 22px 32px 16px; background: var(--ink); color: #fff; display: flex; justify-content: space-between; align-items: end; flex-wrap: wrap; gap: 12px; }
header h1 { margin: 0; font-size: 22px; letter-spacing: .04em; text-transform: uppercase; }
header h1 span { color: var(--yellow); }
header p { margin: 4px 0 0; color: #bdbdb6; font-size: 13px; }
.wrap { padding: 20px 32px 48px; max-width: 1180px; margin: 0 auto; }
.tabs > input { display: none; }
.tabs > label { display: inline-block; padding: 10px 18px; border: 2px solid var(--ink); border-bottom: none; margin-right: 4px; background: var(--panel); cursor: pointer; text-transform: uppercase; font-size: 12px; letter-spacing: .06em; }
.tabs > input:checked + label { background: var(--yellow); }
.tab { display: none; border-top: 2px solid var(--ink); padding-top: 18px; }
#t1:checked ~ .p1, #t2:checked ~ .p2, #t3:checked ~ .p3, #t4:checked ~ .p4 { display: block; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
.kpi { background: var(--panel); border: 2px solid var(--ink); padding: 12px 14px; }
.kpi small { display: block; color: var(--muted); text-transform: uppercase; font-size: 11px; letter-spacing: .06em; }
.kpi b { font-size: 26px; }
.kpi.alert { border-color: var(--red); box-shadow: 4px 4px 0 var(--red); }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.card { background: var(--panel); border: 2px solid var(--ink); padding: 14px 16px; margin-bottom: 14px; }
.card h2 { margin: 0 0 4px; font-size: 13px; text-transform: uppercase; letter-spacing: .06em; }
.card p.sub { margin: 0 0 10px; color: var(--muted); font-size: 12px; }
svg { width: 100%; height: auto; display: block; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 13px; }
th { text-align: left; font-size: 11px; text-transform: uppercase; border-bottom: 2px solid var(--ink); padding: 6px 8px; }
td { padding: 6px 8px; border-bottom: 1px solid var(--line); }
td.n, th.n { text-align: right; }
.tag { display: inline-block; padding: 1px 8px; background: var(--ink); color: var(--yellow); font-size: 11px; font-family: Consolas, monospace; text-transform: uppercase; }
.bad { color: var(--red); font-weight: 600; } .good { color: var(--green); font-weight: 600; }
ul.notes li { margin-bottom: 6px; }
footer { color: var(--muted); font-size: 12px; margin-top: 24px; }
"""

PATTERN = ('<svg width="0" height="0" style="position:absolute"><defs><pattern id="hazard" width="12" height="12" '
           'patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="12" fill="#f2c200"/>'
           '</pattern></defs></svg>')


def table(df: pd.DataFrame, formats: dict | None = None) -> str:
    formats = formats or {}
    num = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    head = "".join(f'<th class="{"n" if c in num else ""}">{escape(str(c).replace("_", " "))}</th>' for c in df.columns)
    body = "".join("<tr>" + "".join(
        f'<td class="{"n" if c in num else ""}">{escape(formats[c].format(v) if c in formats else str(v))}</td>'
        for c, v in zip(df.columns, rec)) + "</tr>" for rec in df.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def card(title: str, sub: str, body: str) -> str:
    return f'<div class="card"><h2>{escape(title)}</h2><p class="sub">{escape(sub)}</p>{body}</div>'


def _overview(r: dict) -> str:
    s = r["summary"]
    total_orders = s["orders"].sum()
    on_time = (s["on_time_pct"] * s["orders"]).sum() / total_orders
    worst = s.sort_values("on_time_pct").iloc[0]
    kpis = [
        ("orders shipped", f"{total_orders:,.0f}", False),
        ("on-time dispatch", f"{on_time:.1%}", on_time < 0.95),
        ("worst site", f"{worst['site']} {worst['on_time_pct']:.0%}", worst["on_time_pct"] < 0.95),
        ("peak backlog (lines)", f"{s['peak_backlog'].max():,.0f}", False),
    ]
    tiles = '<div class="kpis">' + "".join(
        f'<div class="kpi{" alert" if alert else ""}"><small>{escape(k)}</small><b>{escape(v)}</b></div>'
        for k, v, alert in kpis) + "</div>"
    w = r["weekly"]
    weeks = sorted(w["week"].unique())[:-1]  # last week is partial
    series = {site: list(w[(w["site"] == site) & w["week"].isin(weeks)]["on_time_pct"]) for site in s["site"]}
    lowest = min(min(v) for v in series.values())
    chart = svg.lines([pd.Timestamp(x).strftime("%d %b") for x in weeks], series, "pct",
                      y_min=max(0.0, math.floor(lowest * 10) / 10), y_max=1.0, title="Weekly on-time dispatch")
    tbl = table(s.rename(columns={"cycle_h_median": "median_cycle_h"}),
                {"orders": "{:,.0f}", "lines": "{:,.0f}", "on_time_pct": "{:.1%}", "median_cycle_h": "{:.1f}",
                 "pick_util": "{:.0%}", "pack_util": "{:.0%}", "lines_per_labour_hour": "{:.1f}",
                 "peak_backlog": "{:,.0f}"})
    wd = r["weekday"].pivot(index="site", columns="weekday", values="on_time_pct")
    wd = wd[["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]].reset_index()
    return (tiles + card("On-time dispatch by week", "Share of orders out on the SLA truck, by week of arrival.", chart)
            + card("Site scorecard", f"{r['first_day']:%d %b %Y} to {r['last_day']:%d %b %Y}.", tbl)
            + card("On-time by arrival weekday", "", table(wd, {c: "{:.1%}" for c in wd.columns if c != "site"})))


def _bottlenecks(r: dict) -> str:
    sd = r["stage_delays"]
    sites = list(dict.fromkeys(sd["site"]))
    bars = svg.grouped_bars(sites, {st: list(sd[sd["stage"] == st].set_index("site").loc[sites, "mean_excess_h"])
                                    for st in ("pick", "pack", "dock")}, "h", title="Excess wait by stage")
    lc = r["late_causes"].set_index("site").loc[sites]
    stack = svg.stacked_share(sites, {st: list(lc[f"{st}_share"]) for st in ("pick", "pack", "dock")},
                              title="Late orders by cause")
    findings = "".join(
        f"<li><b>{escape(site)}</b>: <span class='tag'>{escape(stage)}</span> causes "
        f"{lc.loc[site, f'{stage}_share']:.0%} of {lc.loc[site, 'late_orders']:,.0f} late orders.</li>"
        for site, stage in r["bottleneck"].items())
    pr = r["pressure"]
    return (card("Primary bottleneck per site", "The stage with the largest excess wait for each late order.",
                 f"<ul class='notes'>{findings}</ul>" + stack)
            + card("Queueing beyond the structural minimum", "Mean excess hours per order: time spent waiting "
                   "beyond shift start, one hour of work, and the next scheduled truck.", bars)
            + card("Days at the limit", "Days a stage ran at 95% or more of staffed capacity, and on-time "
                   "on those days against the rest.",
                   table(pr, {"on_time_when_pressured": "{:.1%}", "on_time_otherwise": "{:.1%}"})))


def _forecast(r: dict) -> str:
    board = r["leaderboard"]
    bars = svg.hbars(list(board["model"]), list(board["wape"]), "pct", highlight=r["best_model"],
                     title="Backtest WAPE")
    cov = r["coverage"]
    charts = []
    ser = r["series"].groupby(["site", "date"])["lines"].sum().reset_index()
    for site in [s.name for s in SITES]:
        hist = ser[ser["site"] == site].tail(56)
        fc = r["site_next"][r["site_next"]["site"] == site]
        charts.append(card(f"{site}: next 14 days", "Last 8 weeks of lines (solid), forecast (dashed), "
                           "P90 band (yellow).",
                           svg.forecast_band([d.strftime("%d %b") for d in hist["date"]], list(hist["lines"]),
                                             [d.strftime("%d %b") for d in fc["date"]], list(fc["forecast"]),
                                             list(fc["p90"]), title=f"{site} forecast")))
    return (card("Model backtest", f"{len(r['backtest']['origin'].unique())} weekly origins, 1-14 days ahead, "
                 "12 site-category series. WAPE on daily lines; lower is better.",
                 bars + table(board, {c: "{:.3f}" for c in board.columns if c != "model"}))
            + card("P90 forecast", "", f"<p>Actual demand stayed at or under the P90 forecast on "
                   f"<b>{cov['coverage']:.0%}</b> of {cov['rows']:,} backtest series-days (target 90%).</p>")
            + "".join(charts))


def _capacity(r: dict) -> str:
    wi = r["what_if"]
    tot = wi["totals"].set_index("plan")
    base, alt = tot.loc["trailing_28d_rule"], tot.loc["forecast_p90_plan"]
    by_site = wi["by_site"].pivot(index="site", columns="plan", values="on_time_pct")
    bars = svg.grouped_bars(list(by_site.index), {
        "trailing 28d rule": list(by_site["trailing_28d_rule"]),
        "forecast P90 plan": list(by_site["forecast_p90_plan"])}, "pct",
        colors={"trailing 28d rule": "#9a9a94", "forecast P90 plan": svg.YELLOW}, title="What-if on-time")
    summary = (f"<p>Replaying {wi['first_day']:%d %b} to {wi['last_day']:%d %b} on the same orders: on-time "
               f"<span class='bad'>{base['on_time_pct']:.1%}</span> with the current rule, "
               f"<span class='good'>{alt['on_time_pct']:.1%}</span> when headcount follows the P90 forecast, for "
               f"{alt['labour_hours'] / base['labour_hours'] - 1:+.0%} labour hours "
               f"({alt['labour_hours'] - base['labour_hours']:+,.0f} h).</p>")
    plan = r["next_plan"].copy()
    plan["date"] = plan["date"].dt.strftime("%a %d %b")
    trucks = r["next_trucks"]
    truck_note = ("<p>No day in the next two weeks exceeds truck capacity.</p>" if trucks.empty else
                  "<p class='bad'>Forecast volume exceeds truck capacity on: " + ", ".join(
                      f"{t.site} {t.date:%d %b}" for t in trucks.itertuples()) + ".</p>")
    return (card("What-if: staff to the forecast", "Simulator replay of the backtest weeks with headcount set "
                 "from each week's P90 forecast at 85% planned utilisation.", summary + bars
                 + table(wi["by_site"], {"on_time_pct": "{:.1%}", "labour_hours": "{:,.0f}",
                                         "peak_backlog": "{:,.0f}", "orders": "{:,.0f}"}))
            + card("Labour plan: next 14 days", "Pickers and packers per staffed hour (06:00-22:00) from the "
                   "P90 forecast.", truck_note + table(plan[["site", "date", "forecast", "p90", "pickers", "packers",
                                                             "labour_hours"]],
                                                       {"forecast": "{:,.0f}", "p90": "{:,.0f}",
                                                        "labour_hours": "{:,.0f}"})))


def render(r: dict) -> str:
    tabs = [("Overview", _overview(r)), ("Bottlenecks", _bottlenecks(r)), ("Forecast", _forecast(r)),
            ("Capacity plan", _capacity(r))]
    head = "".join(f'<input type="radio" name="tab" id="t{i}"{" checked" if i == 1 else ""}>'
                   f'<label for="t{i}">{escape(name)}</label>' for i, (name, _) in enumerate(tabs, 1))
    panels = "".join(f'<section class="tab p{i}">{body}</section>' for i, (_, body) in enumerate(tabs, 1))
    return ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>Warehouse operations</title><style>{CSS}</style></head><body>{PATTERN}"
            "<div class='hazard'></div><header><div><h1>Warehouse <span>ops</span> dashboard</h1>"
            f"<p>{len(SITES)} sites · {r['first_day']:%d %b %Y} to {r['last_day']:%d %b %Y} · generated "
            f"{date.today():%d %b %Y}</p></div><div class='mono'>best model: {escape(r['best_model'])}</div></header>"
            f"<div class='wrap'><div class='tabs'>{head}{panels}</div>"
            "<footer>Synthetic data from wops/simulate.py. Static file: inline CSS and SVG only.</footer>"
            "</div></body></html>")
