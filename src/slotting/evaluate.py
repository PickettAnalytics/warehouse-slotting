"""Evaluate slotting x routing x batching on held-out orders.

Slotting decisions use only orders before SPLIT; travel is measured on orders from SPLIT on.
SKUs that first appear after the split go into free slots at random (policies.place_new).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from slotting import batching, policies, routing
from slotting.layout import Layout

SPLIT = pd.Timestamp("2010-12-01")


@dataclass(frozen=True)
class Assumptions:
    """Labour-time assumptions used only to turn travel into lines per man-hour (LPMH).

    Travel distances do not depend on them.
    """

    walk_speed_mps: float = 1.0  # walking with a cart
    sec_per_line: float = 12.0  # locate, pick, scan, place in tote
    sec_per_trip: float = 60.0  # get the pick list and cart, drop off at the depot
    batch_size: int = 4  # orders per trip when batching (one tote per order)
    max_lines: int = 100  # pick lines a cart can hold
    random_seeds: int = 10  # repeats for policies with a random component


def split(lines: pd.DataFrame, at: pd.Timestamp = SPLIT) -> tuple[pd.DataFrame, pd.DataFrame]:
    return lines[lines["invoice_date"] < at], lines[lines["invoice_date"] >= at]


def build_layout(lines: pd.DataFrame) -> Layout:
    """Size the building for every SKU the business ever carried in the data, plus 10%.

    Using the full SKU count only fixes the building's size; no demand information from
    the evaluation period reaches any slotting decision.
    """
    return Layout.sized_for(lines["sku"].nunique())


def locate(lines: pd.DataFrame, assignment: pd.Series, layout: Layout) -> pd.DataFrame:
    slot = lines["sku"].map(assignment)
    if slot.isna().any():
        raise ValueError("some SKUs have no slot")
    s = layout.slots.loc[slot.to_numpy().astype(int)]
    out = lines[["invoice", "sku", "invoice_date"]].copy()
    out["aisle"] = s["aisle"].to_numpy()
    out["y"] = s["y"].to_numpy()
    return out


def score(
    located: pd.DataFrame, trip: pd.Series, routing_name: str, layout: Layout, a: Assumptions
) -> dict:
    stops = pd.DataFrame({"trip": trip.to_numpy(), "aisle": located["aisle"].to_numpy(),
                          "y": located["y"].to_numpy()})
    d = routing.distances(stops, layout, routing_name)
    n_lines, n_trips = len(located), len(d)
    n_orders = located["invoice"].nunique()
    travel = float(d.sum())
    hours = (travel / a.walk_speed_mps + n_lines * a.sec_per_line + n_trips * a.sec_per_trip) / 3600
    return {
        "travel_km": travel / 1000,
        "lines": n_lines,
        "orders": n_orders,
        "trips": n_trips,
        "m_per_line": travel / n_lines,
        "m_per_order": travel / n_orders,
        "walk_share": (travel / a.walk_speed_mps) / (hours * 3600),
        "lpmh": n_lines / hours,
    }


def scenario_grid(lines: pd.DataFrame, a: Assumptions = Assumptions()) -> pd.DataFrame:
    """Every policy x batching x routing on the evaluation period, one row per seed."""
    train, test = split(lines)
    layout = build_layout(lines)
    rows = []
    for policy in policies.POLICIES:
        seeds = range(a.random_seeds) if policy in ("random", "abc") else [0]
        for seed in seeds:
            rng = np.random.default_rng(seed)
            asg = policies.assign(policy, train, layout, rng)
            asg = policies.place_new(asg, test["sku"].unique(), layout, rng)
            loc = locate(test, asg, layout)
            for b in batching.BATCHINGS:
                trip = batching.trips(loc, b, k=a.batch_size, max_lines=a.max_lines)
                for r in routing.ROUTINGS:
                    rows.append({"policy": policy, "seed": seed, "batching": b, "routing": r,
                                 **score(loc, trip, r, layout, a)})
    return pd.DataFrame(rows)


def summarise(grid: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds, plus the spread, and change vs the random baseline."""
    keys = ["policy", "batching", "routing"]
    agg = grid.groupby(keys).agg(
        m_per_line=("m_per_line", "mean"),
        m_per_line_min=("m_per_line", "min"),
        m_per_line_max=("m_per_line", "max"),
        m_per_order=("m_per_order", "mean"),
        travel_km=("travel_km", "mean"),
        trips=("trips", "mean"),
        lpmh=("lpmh", "mean"),
        walk_share=("walk_share", "mean"),
        seeds=("seed", "nunique"),
    ).reset_index()
    base = agg[(agg.policy == "random") & (agg.batching == "discrete") & (agg.routing == "s_shape")]
    b = base.iloc[0]
    agg["travel_vs_baseline"] = agg["m_per_line"] / b["m_per_line"] - 1
    agg["lpmh_vs_baseline"] = agg["lpmh"] / b["lpmh"] - 1
    return agg


def reslot_partial(
    current: pd.Series,
    hist: pd.DataFrame,
    layout: Layout,
    n_levels: int = 10,
    tolerance: int = 2,
) -> pd.Series:
    """Velocity re-slot that moves only SKUs at least `tolerance` priority levels from
    where velocity says they belong. Everything else stays put.

    Priority levels split the closest-first slot sequence into `n_levels` equal bands.
    SKUs with no orders in the window count as slowest. Movers fill the slots left free
    by the stayers, fastest mover into the closest free slot.
    """
    seq = policies.slot_sequence(layout)
    level = np.empty(layout.n_slots, dtype=int)
    level[seq] = np.arange(layout.n_slots) * n_levels // layout.n_slots

    h = policies.hits(hist)
    skus = current.index.union(h.index)
    h = h.reindex(skus, fill_value=0).sort_index().sort_values(ascending=False, kind="stable")
    ideal_level = pd.Series(level[seq[: len(h)]], index=h.index)

    cur = current.reindex(h.index)
    has_slot = cur.notna()
    cur_level = pd.Series(-10 * n_levels, index=h.index)
    cur_level[has_slot] = level[cur[has_slot].astype(int).to_numpy()]
    mover = ~has_slot | ((ideal_level - cur_level).abs() >= tolerance)

    stay = cur[~mover].astype(int)
    taken = np.zeros(layout.n_slots, dtype=bool)
    taken[stay.to_numpy()] = True
    free = seq[~taken[seq]]
    movers = h.index[mover]  # already fastest first
    moved = pd.Series(free[: len(movers)], index=movers)
    return pd.concat([stay, moved]).rename("slot")


def cadence(
    lines: pd.DataFrame,
    policy: str = "velocity",
    routing_name: str = "largest_gap",
    a: Assumptions = Assumptions(),
    window_months: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How the benefit holds up month by month when slotting is refreshed once, every
    quarter or every month, each time from the trailing `window_months` of orders.

    Returns (monthly travel per line, SKU moves per refresh). Discrete picking throughout.
    """
    _train, test = split(lines)
    layout = build_layout(lines)
    months = pd.period_range(test["invoice_date"].min(), test["invoice_date"].max(), freq="M")
    plans = {
        "once": {months[0]},
        "quarterly": set(months[::3]),
        "monthly": set(months),
        "monthly_partial": set(months),  # only SKUs >= 2 priority levels out of place move
    }

    rows, moves = [], []
    for plan, refresh_at in plans.items():
        asg = None
        for m in months:
            start = m.to_timestamp()
            if m in refresh_at:
                window_start = start - pd.DateOffset(months=window_months)
                hist = lines[(lines["invoice_date"] < start)
                             & (lines["invoice_date"] >= window_start)]
                if plan == "monthly_partial" and asg is not None:
                    new = reslot_partial(asg, hist, layout)
                else:
                    new = policies.assign(policy, hist, layout, np.random.default_rng(0))
                if asg is not None:
                    common = new.index.intersection(asg.index)
                    moved = int((new.loc[common] != asg.loc[common]).sum())
                    moves.append({"plan": plan, "month": str(m), "skus_moved": moved,
                                  "skus_slotted": len(new)})
                asg = new
            month_lines = test[test["invoice_date"].dt.to_period("M") == m]
            asg = policies.place_new(asg, month_lines["sku"].unique(), layout,
                                     np.random.default_rng(m.ordinal))
            loc = locate(month_lines, asg, layout)
            trip = batching.trips(loc, "discrete")
            rows.append({"plan": plan, "month": str(m),
                         **score(loc, trip, routing_name, layout, a)})

    # Random baseline for the same months (mean of a few seeds, slotted once).
    train, _ = split(lines)
    for seed in range(min(a.random_seeds, 5)):
        rng = np.random.default_rng(seed)
        asg = policies.assign("random", train, layout, rng)
        asg = policies.place_new(asg, test["sku"].unique(), layout, rng)
        loc = locate(test, asg, layout)
        loc["month"] = loc["invoice_date"].dt.to_period("M").astype(str)
        for m, grp in loc.groupby("month"):
            trip = batching.trips(grp, "discrete")
            rows.append({"plan": "random", "seed": seed, "month": m,
                         **score(grp, trip, routing_name, layout, a)})
    monthly = (pd.DataFrame(rows).groupby(["plan", "month"], as_index=False)
               [["m_per_line", "lpmh", "lines"]].mean())
    return monthly, pd.DataFrame(moves)


def assumptions_dict(a: Assumptions = Assumptions()) -> dict:
    return asdict(a)
