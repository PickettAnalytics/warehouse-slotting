"""Pipeline entry point: python -m slotting <step>."""

from __future__ import annotations

import argparse
import json


def cmd_data(_args) -> None:
    from slotting import data

    path = data.download()
    print(f"downloaded and verified {path}")


def cmd_prepare(_args) -> None:
    from slotting import data

    lines, log = data.prepare()
    print(json.dumps(log, indent=2))
    per_order = lines.groupby("invoice").size()
    print("lines per order:")
    print(per_order.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.99]).round(1).to_string())
    print("date range:", lines["invoice_date"].min(), "->", lines["invoice_date"].max())


def cmd_simulate(_args) -> None:
    import time
    from pathlib import Path

    import pandas as pd

    from slotting import data, evaluate

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    lines = data.load_lines()
    train, test = evaluate.split(lines)
    layout = evaluate.build_layout(lines)
    unseen = ~test["sku"].isin(train["sku"].unique())
    context = {
        "train_orders": int(train["invoice"].nunique()),
        "test_orders": int(test["invoice"].nunique()),
        "test_lines": len(test),
        "test_lines_unseen_sku_share": round(float(unseen.mean()), 4),
        "layout": {"aisles": layout.n_aisles, "bays_per_side": layout.bays_per_side,
                   "levels": layout.levels, "slots": layout.n_slots,
                   "aisle_length_m": layout.length},
    }
    print(json.dumps(context, indent=2))
    (out / "context.json").write_text(json.dumps(context, indent=2))

    t = time.time()
    grid = evaluate.scenario_grid(lines)
    grid.to_parquet(out / "grid.parquet", index=False)
    summary = evaluate.summarise(grid)
    summary.to_parquet(out / "summary.parquet", index=False)
    print(f"grid done in {time.time() - t:.0f}s")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[["policy", "batching", "routing", "m_per_line", "m_per_line_min",
                       "m_per_line_max", "lpmh", "walk_share", "travel_vs_baseline",
                       "lpmh_vs_baseline"]].round(3).to_string(index=False))

    t = time.time()
    monthly, moves = evaluate.cadence(lines)
    monthly.to_parquet(out / "cadence_monthly.parquet", index=False)
    moves.to_parquet(out / "cadence_moves.parquet", index=False)
    print(f"cadence done in {time.time() - t:.0f}s")
    print(monthly.pivot(index="month", columns="plan", values="m_per_line").round(2).to_string())
    print(moves.groupby("plan")["skus_moved"].mean().round(0).to_string())


def cmd_export(_args) -> None:
    from slotting import export

    path = export.write()
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
    print(json.dumps(json.loads(path.read_text())["summary"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="slotting")
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("data", help="download and verify the raw dataset").set_defaults(fn=cmd_data)
    sub.add_parser("prepare", help="clean raw lines into pick lines").set_defaults(fn=cmd_prepare)
    sub.add_parser("simulate", help="run every scenario on held-out orders").set_defaults(
        fn=cmd_simulate
    )
    sub.add_parser("export", help="write outputs/results.json for the page").set_defaults(
        fn=cmd_export
    )
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
