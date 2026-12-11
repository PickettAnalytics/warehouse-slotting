"""Write outputs/results.json: everything the project page shows, and nothing else.

Every number quoted in the page text comes from the `summary` block, so the page and the
simulation cannot drift apart.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from slotting import data, evaluate, policies, routing

OUT = Path("outputs")
SAMPLE_ORDERS = 25
SAMPLE_SEED = 2011
BASE = ("random", "discrete", "s_shape")


def _r(x, nd=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def _row(summary: pd.DataFrame, policy: str, batching: str, routing_name: str) -> pd.Series:
    m = summary[(summary.policy == policy) & (summary.batching == batching)
                & (summary.routing == routing_name)]
    return m.iloc[0]


def levers(summary: pd.DataFrame) -> list[dict]:
    """One change at a time from the baseline, then all together (velocity, not affinity,
    since co-location adds little). Effort labels are for the page's ranking."""
    spec = [
        ("baseline", "Random slots, one order per trip, S-shape route", BASE, "—"),
        ("routing", "Better route (largest-gap)", ("random", "discrete", "largest_gap"),
         "Low: picker training or a WMS setting"),
        ("slotting", "Velocity slotting", ("velocity", "discrete", "s_shape"),
         "Medium: a one-off stock move, then upkeep"),
        ("batching", "Batch 4 orders per trip", ("random", "seed", "s_shape"),
         "Medium: multi-tote carts and a batching rule"),
        ("combined", "All three together", ("velocity", "seed", "largest_gap"), "All of the above"),
    ]
    out = []
    for key, label, (p, b, r), effort in spec:
        row = _row(summary, p, b, r)
        out.append({
            "key": key, "label": label, "policy": p, "batching": b, "routing": r,
            "effort": effort,
            "m_per_line": _r(row.m_per_line), "lpmh": _r(row.lpmh, 1),
            "travel_vs_baseline": _r(row.travel_vs_baseline, 4),
            "lpmh_vs_baseline": _r(row.lpmh_vs_baseline, 4),
        })
    return out


def samples(lines: pd.DataFrame, layout, a: evaluate.Assumptions) -> dict:
    """25 random held-out orders, slotted by each policy, routed both ways (discrete)."""
    train, test = evaluate.split(lines)
    rng = np.random.default_rng(SAMPLE_SEED)
    orders = rng.choice(np.sort(test["invoice"].unique()), size=SAMPLE_ORDERS, replace=False)
    sub = test[test["invoice"].isin(orders)]
    out = {"orders": [], "scenarios": {}}
    sizes = sub.groupby("invoice").size()
    out["orders"] = [{"id": str(o), "lines": int(sizes[o])} for o in orders]

    for policy in policies.POLICIES:
        prng = np.random.default_rng(0)  # seed 0 for policies with a random component
        asg = policies.assign(policy, train, layout, prng)
        asg = policies.place_new(asg, test["sku"].unique(), layout, prng)
        loc = evaluate.locate(sub, asg, layout)
        picks = [
            [[_r(x, 1), _r(y, 2)] for x, y in zip(
                layout.aisle_x(g["aisle"].to_numpy()), g["y"].to_numpy(), strict=True)]
            for _, g in (loc.set_index("invoice").loc[orders].reset_index()
                         .groupby("invoice", sort=False))
        ]
        for r in routing.ROUTINGS:
            paths, total = [], 0.0
            for o in orders:
                g = loc[loc["invoice"] == o]
                pts = routing.path(g["aisle"].to_numpy(), g["y"].to_numpy(), layout, r)
                total += routing.path_length(pts)
                paths.append([[_r(x, 1), _r(y, 2)] for x, y in pts])
            out["scenarios"][f"{policy}|{r}"] = {
                "picks": picks, "paths": paths, "total_m": _r(total, 1),
            }
    return out


def heatmaps(lines: pd.DataFrame, layout) -> dict:
    """Held-out picks per bay position (both faces and all levels summed), per policy."""
    train, test = evaluate.split(lines)
    out = {}
    for policy in policies.POLICIES:
        prng = np.random.default_rng(0)
        asg = policies.assign(policy, train, layout, prng)
        asg = policies.place_new(asg, test["sku"].unique(), layout, prng)
        loc = evaluate.locate(test, asg, layout)
        bay = ((loc["y"] / layout.bay_width) - 0.5).round().astype(int)
        grid = np.zeros((layout.n_aisles, layout.bays_per_side), dtype=int)
        np.add.at(grid, (loc["aisle"].to_numpy(), bay.to_numpy()), 1)
        out[policy] = grid.tolist()
    return out


def build() -> dict:
    lines = data.load_lines()
    a = evaluate.Assumptions()
    layout = evaluate.build_layout(lines)
    summary = pd.read_parquet(OUT / "summary.parquet")
    monthly = pd.read_parquet(OUT / "cadence_monthly.parquet")
    moves = pd.read_parquet(OUT / "cadence_moves.parquet")
    context = json.loads((OUT / "context.json").read_text())
    clean_log = json.loads(data.CLEAN_LOG.read_text())

    lv = levers(summary)
    by = {x["key"]: x for x in lv}
    base = _row(summary, *BASE)

    # Re-slot plans: line-weighted mean travel per line over the held-out months.
    w = monthly.assign(t=monthly.m_per_line * monthly.lines).groupby("plan")
    plan_m = (w["t"].sum() / w["lines"].sum())
    plan_moves = moves.groupby("plan")["skus_moved"].mean()
    once, full, part = plan_m["once"], plan_m["monthly"], plan_m["monthly_partial"]
    plans = []
    for p, label in [("once", "Slot once, never refresh"), ("quarterly", "Full re-slot quarterly"),
                     ("monthly", "Full re-slot monthly"),
                     ("monthly_partial", "Monthly, move only SKUs 2+ levels out of place")]:
        plans.append({"plan": p, "label": label, "m_per_line": _r(plan_m[p], 2),
                      "skus_moved_per_refresh": None if p == "once" else int(round(plan_moves[p]))})

    def vel(r):
        return _row(summary, "velocity", "discrete", r)

    def aff(r):
        return _row(summary, "affinity", "discrete", r)

    rnd = summary[summary.policy == "random"]
    seed_spread = ((rnd.m_per_line_max - rnd.m_per_line_min) / 2 / rnd.m_per_line).max()
    rnd_lg = _row(summary, "random", "discrete", "largest_gap")

    summary_block = {
        "baseline_m_per_line": _r(base.m_per_line, 2),
        "baseline_walk_share": _r(base.walk_share, 3),
        "baseline_lpmh": _r(base.lpmh, 1),
        "routing_only": by["routing"]["travel_vs_baseline"],
        "slotting_only_s_shape": by["slotting"]["travel_vs_baseline"],
        "slotting_largest_gap_vs_random_largest_gap":
            _r(vel("largest_gap").m_per_line / rnd_lg.m_per_line - 1, 4),
        "velocity_largest_gap_vs_baseline": _r(vel("largest_gap").travel_vs_baseline, 4),
        "batching_only": by["batching"]["travel_vs_baseline"],
        "combined": by["combined"]["travel_vs_baseline"],
        "combined_lpmh_gain": by["combined"]["lpmh_vs_baseline"],
        "affinity_extra_points_s_shape":
            _r(aff("s_shape").travel_vs_baseline - vel("s_shape").travel_vs_baseline, 4),
        "affinity_extra_points_largest_gap":
            _r(aff("largest_gap").travel_vs_baseline - vel("largest_gap").travel_vs_baseline, 4),
        "random_seed_spread": _r(seed_spread, 4),
        "unseen_sku_line_share": context["test_lines_unseen_sku_share"],
        "reslot_once_m": _r(once, 2),
        "reslot_monthly_m": _r(full, 2),
        "reslot_partial_m": _r(part, 2),
        "reslot_partial_benefit_share": _r((once - part) / (once - full), 3),
        "reslot_partial_moves": int(round(plan_moves["monthly_partial"])),
        "reslot_full_moves": int(round(plan_moves["monthly"])),
        "reslot_partial_move_share": _r(plan_moves["monthly_partial"] / plan_moves["monthly"], 3),
    }

    grid = [
        {"policy": r.policy, "batching": r.batching, "routing": r.routing,
         "m_per_line": _r(r.m_per_line), "lpmh": _r(r.lpmh, 1),
         "travel_vs_baseline": _r(r.travel_vs_baseline, 4),
         "lpmh_vs_baseline": _r(r.lpmh_vs_baseline, 4), "seeds": int(r.seeds)}
        for r in summary.itertuples()
    ]
    cadence = {
        "months": sorted(monthly["month"].unique().tolist()),
        "series": {p: [_r(v, 2) for v in g.sort_values("month")["m_per_line"]]
                   for p, g in monthly.groupby("plan")},
        "plans": plans,
    }
    return {
        "summary": summary_block,
        "levers": lv,
        "grid": grid,
        "cadence": cadence,
        "samples": samples(lines, layout, a),
        "heatmaps": heatmaps(lines, layout),
        "layout": {**context["layout"], "aisle_pitch_m": layout.aisle_pitch,
                   "bay_width_m": layout.bay_width, "depot_x_m": layout.depot_x},
        "data": {**{k: v for k, v in context.items() if k != "layout"},
                 "split": str(evaluate.SPLIT.date()), "cleaning": clean_log},
        "assumptions": evaluate.assumptions_dict(a),
        "source": {
            "dataset": "Online Retail II",
            "citation": "Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning "
                        "Repository. https://doi.org/10.24432/C5CG6D",
            "license": "CC BY 4.0",
        },
    }


def write() -> Path:
    res = build()
    path = OUT / "results.json"
    path.write_text(json.dumps(res, separators=(",", ":")))
    return path
