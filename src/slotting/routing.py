"""Picker routing in a single-block warehouse: S-shape and largest-gap.

Both heuristics are the standard ones from the order-picking literature (Hall 1993;
de Koster, Le-Duc & Roodbergen 2007). Distances are computed in closed form for every trip
at once; the path builders return the same routes as waypoints for drawing spaghetti
diagrams, and tests check the two agree.

A "trip" is one picker tour from the depot and back: one order under discrete picking, or
several orders under batch picking.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pandas as pd

from slotting.layout import Layout

ROUTINGS = ("s_shape", "largest_gap")


def _per_aisle(stops: pd.DataFrame) -> pd.DataFrame:
    """Collapse stops (columns trip, aisle, y) to one row per (trip, aisle)."""
    g = stops.groupby(["trip", "aisle"], sort=True)["y"]
    return g.agg(ymin="min", ymax="max").reset_index()


def _horizontal(per_trip: pd.DataFrame, layout: Layout) -> pd.Series:
    """Cross-aisle travel: depot -> leftmost aisle -> rightmost aisle -> depot."""
    xmin = layout.aisle_x(per_trip["amin"])
    xmax = layout.aisle_x(per_trip["amax"])
    xd = layout.depot_x
    return pd.Series(np.abs(xd - xmin) + (xmax - xmin) + np.abs(xmax - xd), per_trip.index)


def s_shape(stops: pd.DataFrame, layout: Layout) -> pd.Series:
    """S-shape (traversal): every aisle with a pick is walked end to end, left to right.

    With an odd number of aisles the last one is entered from the front and left the same
    way after its farthest pick.
    """
    pa = _per_aisle(stops)
    L = layout.length
    per_trip = pa.groupby("trip").agg(
        m=("aisle", "size"), amin=("aisle", "min"), amax=("aisle", "max")
    )
    last_ymax = pa.groupby("trip")["ymax"].last()  # aisles are sorted, so last = rightmost
    odd = per_trip["m"] % 2 == 1
    vertical = np.where(odd, (per_trip["m"] - 1) * L + 2 * last_ymax, per_trip["m"] * L)
    return _horizontal(per_trip, layout) + vertical


def _largest_gaps(stops: pd.DataFrame, layout: Layout) -> pd.DataFrame:
    """Per (trip, aisle): the largest gap among front gap, back gap and gaps between picks."""
    L = layout.length
    s = stops[["trip", "aisle", "y"]].drop_duplicates().sort_values(["trip", "aisle", "y"])
    s["between"] = s.groupby(["trip", "aisle"])["y"].diff()
    pa = s.groupby(["trip", "aisle"], sort=True).agg(
        ymin=("y", "min"), ymax=("y", "max"), between=("between", "max")
    )
    pa["between"] = pa["between"].fillna(0.0)
    pa["gap"] = np.maximum.reduce([pa["ymin"].to_numpy(), (L - pa["ymax"]).to_numpy(),
                                   pa["between"].to_numpy()])
    return pa.reset_index()


def largest_gap(stops: pd.DataFrame, layout: Layout) -> pd.Series:
    """Largest-gap: walk the first and last aisles end to end; enter every other aisle from
    the back and/or front, never crossing its largest gap. A single-aisle trip is a return.
    """
    L = layout.length
    pa = _largest_gaps(stops, layout)
    per_trip = pa.groupby("trip").agg(
        m=("aisle", "size"), amin=("aisle", "min"), amax=("aisle", "max")
    )
    pa = pa.join(per_trip[["amin", "amax"]], on="trip")
    middle = (pa["aisle"] != pa["amin"]) & (pa["aisle"] != pa["amax"])
    middle_cost = (2 * L - 2 * pa["gap"]).where(middle, 0.0).groupby(pa["trip"]).sum()
    single_ymax = pa.groupby("trip")["ymax"].max()
    vertical = np.where(per_trip["m"] == 1, 2 * single_ymax, 2 * L + middle_cost)
    return _horizontal(per_trip, layout) + vertical


def distances(stops: pd.DataFrame, layout: Layout, routing: str) -> pd.Series:
    if routing == "s_shape":
        return s_shape(stops, layout)
    if routing == "largest_gap":
        return largest_gap(stops, layout)
    raise ValueError(f"unknown routing {routing!r}")


# ── Paths for drawing ────────────────────────────────────────────────────────────────────

Point = tuple[float, float]


def _aisle_ys(aisles, ys) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    for a, y in zip(aisles, ys, strict=True):
        out.setdefault(int(a), []).append(float(y))
    return {a: sorted(set(v)) for a, v in sorted(out.items())}


def s_shape_path(aisles, ys, layout: Layout) -> list[Point]:
    L, xd = layout.length, layout.depot_x
    by_aisle = _aisle_ys(aisles, ys)
    pts: list[Point] = [(xd, 0.0)]
    order = list(by_aisle)
    at_front = True
    for i, a in enumerate(order):
        x = float(layout.aisle_x(a))
        last = i == len(order) - 1
        if last and at_front:
            ymax = by_aisle[a][-1]
            pts += [(x, 0.0), (x, ymax), (x, 0.0)]
        elif at_front:
            pts += [(x, 0.0), (x, L)]
            at_front = False
        else:
            pts += [(x, L), (x, 0.0)]
            at_front = True
    pts.append((xd, 0.0))
    return pts


def largest_gap_path(aisles, ys, layout: Layout) -> list[Point]:
    L, xd = layout.length, layout.depot_x
    by_aisle = _aisle_ys(aisles, ys)
    order = list(by_aisle)
    pts: list[Point] = [(xd, 0.0)]
    if len(order) == 1:
        x = float(layout.aisle_x(order[0]))
        return pts + [(x, 0.0), (x, by_aisle[order[0]][-1]), (x, 0.0), (xd, 0.0)]

    def split(ys_: list[float]) -> tuple[float | None, float | None]:
        """Return (deepest y reached from the front, shallowest y reached from the back)."""
        cands = [(ys_[0], None, ys_[0]), (L - ys_[-1], ys_[-1], None)]
        for lo, hi in zip(ys_, ys_[1:], strict=False):
            cands.append((hi - lo, lo, hi))
        # Prefer the same option the distance formula does: max gap, first one on ties.
        gap, front_to, back_to = max(cands, key=lambda c: c[0])
        if gap == ys_[0]:
            return None, ys_[0]
        if gap == L - ys_[-1]:
            return ys_[-1], None
        return front_to, back_to

    first, last, middle = order[0], order[-1], order[1:-1]
    x0 = float(layout.aisle_x(first))
    pts += [(x0, 0.0), (x0, L)]
    front_parts = []
    for a in middle:
        x = float(layout.aisle_x(a))
        front_to, back_to = split(by_aisle[a])
        if back_to is not None:
            pts += [(x, L), (x, back_to), (x, L)]
        if front_to is not None:
            front_parts.append((x, front_to))
    xl = float(layout.aisle_x(last))
    pts += [(xl, L), (xl, 0.0)]
    for x, front_to in reversed(front_parts):
        pts += [(x, 0.0), (x, front_to), (x, 0.0)]
    pts.append((xd, 0.0))
    return pts


def path(aisles, ys, layout: Layout, routing: str) -> list[Point]:
    if routing == "s_shape":
        return s_shape_path(aisles, ys, layout)
    if routing == "largest_gap":
        return largest_gap_path(aisles, ys, layout)
    raise ValueError(f"unknown routing {routing!r}")


def path_length(pts: list[Point]) -> float:
    """Rectilinear length; every path segment is horizontal or vertical."""
    segments = zip(pts, pts[1:], strict=False)
    return float(sum(abs(x2 - x1) + abs(y2 - y1) for (x1, y1), (x2, y2) in segments))


# ── Exact optimum for tiny trips (tests only) ────────────────────────────────────────────


def _shortest(p: Point, q: Point, L: float) -> float:
    (x1, y1), (x2, y2) = p, q
    if x1 == x2:
        return abs(y1 - y2)
    return abs(x1 - x2) + min(y1 + y2, 2 * L - y1 - y2)


def optimal_distance(aisles, ys, layout: Layout) -> float:
    """Brute-force shortest tour through every pick. Exponential: use for <= 7 stops."""
    L = layout.length
    depot = (layout.depot_x, 0.0)
    stops = sorted({(float(layout.aisle_x(a)), float(y)) for a, y in zip(aisles, ys, strict=True)})
    best = float("inf")
    for perm in permutations(stops):
        route = [depot, *perm, depot]
        d = sum(_shortest(p, q, L) for p, q in zip(route, route[1:], strict=False))
        best = min(best, d)
    return best
