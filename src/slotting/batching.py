"""Group orders into picker trips.

    discrete  one order per trip
    fcfs      first come, first served: consecutive orders of the same day, k at a time
    seed      seed batching: start from the oldest waiting order of the day, then add the
              orders that open the fewest new aisles (Ho & Tseng 2006 style)

Batches never cross days and never exceed `max_lines` pick lines; an order at or above
the cap is always picked alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BATCHINGS = ("discrete", "fcfs", "seed")


def _orders(lines: pd.DataFrame) -> pd.DataFrame:
    """One row per order: time, day, line count, set of aisles; in time order."""
    o = lines.groupby("invoice").agg(
        t=("invoice_date", "min"), n=("sku", "size"), aisles=("aisle", lambda a: frozenset(a))
    )
    o["day"] = o["t"].dt.normalize()
    return o.sort_values(["t"], kind="stable")


def discrete(lines: pd.DataFrame, **_) -> pd.Series:
    codes, _uniq = pd.factorize(lines["invoice"])
    return pd.Series(codes, index=lines.index, name="trip")


def fcfs(lines: pd.DataFrame, k: int = 4, max_lines: int = 100) -> pd.Series:
    o = _orders(lines)
    trip_of: dict[str, int] = {}
    trip = -1
    for _day, grp in o.groupby("day", sort=True):
        count = lines_in = 0
        for inv, n in zip(grp.index, grp["n"], strict=True):
            if count == 0 or count >= k or lines_in + n > max_lines:
                trip += 1
                count = lines_in = 0
            trip_of[inv] = trip
            count += 1
            lines_in += n
    return lines["invoice"].map(trip_of).rename("trip")


def seed(lines: pd.DataFrame, k: int = 4, max_lines: int = 100) -> pd.Series:
    o = _orders(lines)
    trip_of: dict[str, int] = {}
    trip = -1
    for _day, grp in o.groupby("day", sort=True):
        waiting = list(grp.index)
        n = grp["n"].to_dict()
        aisles = grp["aisles"].to_dict()
        while waiting:
            trip += 1
            s = waiting.pop(0)
            trip_of[s] = trip
            used, size, count = set(aisles[s]), n[s], 1
            while count < k and waiting:
                best, best_new = None, None
                for cand in waiting:  # earliest wins ties
                    if size + n[cand] > max_lines:
                        continue
                    new = len(aisles[cand] - used)
                    if best_new is None or new < best_new:
                        best, best_new = cand, new
                        if new == 0:
                            break
                if best is None:
                    break
                waiting.remove(best)
                trip_of[best] = trip
                used |= aisles[best]
                size += n[best]
                count += 1
    return lines["invoice"].map(trip_of).rename("trip")


def trips(lines: pd.DataFrame, batching: str, **kw) -> pd.Series:
    fn = {"discrete": discrete, "fcfs": fcfs, "seed": seed}.get(batching)
    if fn is None:
        raise ValueError(f"unknown batching {batching!r}")
    return fn(lines, **kw).astype(np.int64)
