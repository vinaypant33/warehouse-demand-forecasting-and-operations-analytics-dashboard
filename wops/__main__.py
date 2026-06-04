"""Command line: python -m wops {run,simulate}."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="wops", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="simulate, analyse, forecast and write the dashboard")
    r.add_argument("--out", default="out")
    r.add_argument("--seed", type=int, default=8)
    r.add_argument("--days", type=int, default=366)
    r.add_argument("--weeks", type=int, default=8, help="weekly backtest origins")

    s = sub.add_parser("simulate", help="write the simulated batches and hourly flow to CSV")
    s.add_argument("--out", default="out")
    s.add_argument("--seed", type=int, default=8)
    s.add_argument("--days", type=int, default=366)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.cmd == "simulate":
        from .simulate import simulate
        sim = simulate(seed=args.seed, days=args.days)
        sim.batches.to_csv(out / "batches.csv", index=False)
        sim.hourly.to_csv(out / "hourly.csv", index=False)
        print(f"wrote {len(sim.batches):,} batches and {len(sim.hourly):,} site-hours to {out}/")
        return 0

    from .pipeline import run
    from .report import render

    result = run(seed=args.seed, days=args.days, backtest_weeks=args.weeks)
    (out / "dashboard.html").write_text(render(result), encoding="utf-8")
    result["daily"].to_csv(out / "daily_kpis.csv", index=False)
    result["leaderboard"].to_csv(out / "forecast_leaderboard.csv", index=False)
    result["next"].to_csv(out / "forecast_next_14d.csv", index=False)
    result["next_plan"].to_csv(out / "labour_plan_next_14d.csv", index=False)
    result["what_if"]["by_site"].to_csv(out / "what_if.csv", index=False)

    tot = result["what_if"]["totals"].set_index("plan")
    print(f"bottlenecks: {result['bottleneck']}")
    print(f"best model {result['best_model']}: WAPE {result['leaderboard'].loc[0, 'wape']:.3f}; "
          f"P90 coverage {result['coverage']['coverage']:.0%}")
    print(f"what-if on-time: {tot.loc['trailing_28d_rule', 'on_time_pct']:.1%} -> "
          f"{tot.loc['forecast_p90_plan', 'on_time_pct']:.1%}")
    print(f"wrote {out / 'dashboard.html'} and CSVs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
