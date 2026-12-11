"""Slotting policies: which SKU goes in which slot.

Every policy sees only the history it is given (the training window), returns a mapping
SKU -> slot with each slot used at most once, and leaves the remaining slots free for
SKUs that first appear later.

    random    the baseline: SKUs scattered with no regard to demand
    velocity  rank SKUs by hits (order lines) and fill the slots closest to the depot first
    abc       A/B/C classes by cumulative hits; each class gets the next-closest block of
              slots, and SKUs are random within their class's block
    affinity  velocity, then within each velocity band put SKUs that are ordered together
              in the same aisle segment (zone)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from slotting.layout import Layout

POLICIES = ("random", "velocity", "abc", "affinity")


def hits(lines: pd.DataFrame) -> pd.Series:
    """Order lines per SKU, fastest first (ties broken by SKU code for determinism)."""
    h = lines.groupby("sku")["invoice"].nunique()
    return h.sort_index().sort_values(ascending=False, kind="stable")


def slot_sequence(layout: Layout) -> np.ndarray:
    """Slots from closest to farthest from the depot."""
    s = layout.slots
    return s.sort_values(["cost", "aisle", "bay", "side", "level"]).index.to_numpy()


def zone_sequence(layout: Layout, zone_bays: int) -> tuple[np.ndarray, np.ndarray]:
    """Slots grouped into aisle segments of `zone_bays` bays (both faces, all levels),
    zones ordered by mean cost, slots within a zone by cost.

    Returns (slot ids, zone id of each slot), both in that order.
    """
    s = layout.slots.copy()
    s["zone"] = s["aisle"] * 10_000 + s["bay"] // zone_bays
    zone_cost = s.groupby("zone")["cost"].mean().rename("zone_cost")
    s = s.join(zone_cost, on="zone")
    s = s.sort_values(["zone_cost", "zone", "cost", "side", "level"])
    return s.index.to_numpy(), s["zone"].to_numpy()


def assign_random(skus: pd.Index, layout: Layout, rng: np.random.Generator) -> pd.Series:
    slots = rng.permutation(layout.n_slots)[: len(skus)]
    return pd.Series(slots, index=skus, name="slot")


def assign_velocity(h: pd.Series, layout: Layout) -> pd.Series:
    return pd.Series(slot_sequence(layout)[: len(h)], index=h.index, name="slot")


def assign_abc(
    h: pd.Series, layout: Layout, rng: np.random.Generator, cuts=(0.80, 0.95)
) -> pd.Series:
    share = h.cumsum() / h.sum()
    # A SKU belongs to the first class whose cumulative cut it falls within.
    cls = np.searchsorted(np.asarray(cuts), share.to_numpy(), side="left")
    seq = slot_sequence(layout)
    out, start = [], 0
    for c in np.unique(cls):
        members = h.index[cls == c]
        block = seq[start : start + len(members)]
        out.append(pd.Series(rng.permutation(block), index=members))
        start += len(members)
    return pd.concat(out).rename("slot")


def cooccurrence(lines: pd.DataFrame, skus: pd.Index) -> sp.csr_matrix:
    """Number of orders containing both SKUs, for every pair in `skus` (diagonal = hits)."""
    pos = pd.Series(np.arange(len(skus)), index=skus)
    sub = lines[lines["sku"].isin(skus)][["invoice", "sku"]].drop_duplicates()
    rows = pd.factorize(sub["invoice"])[0]
    cols = pos.loc[sub["sku"]].to_numpy()
    x = sp.csr_matrix(
        (np.ones(len(sub), dtype=np.float32), (rows, cols)), shape=(rows.max() + 1, len(skus))
    )
    return (x.T @ x).tocsr()


def assign_affinity(
    h: pd.Series,
    lines: pd.DataFrame,
    layout: Layout,
    zone_bays: int = 4,
    band_zones: int = 10,
) -> pd.Series:
    """Velocity bands of `band_zones` zones; inside a band, greedy clusters of co-ordered SKUs.

    A cluster starts from the fastest unplaced SKU in the band and repeatedly adds the band
    SKU ordered together with the cluster most often (relative to how often it is ordered at
    all), until the zone is full. Clusters fill the band's zones closest-first. SKUs with no
    co-orders fall back to velocity order.
    """
    seq, _zones = zone_sequence(layout, zone_bays)
    cap = zone_bays * 2 * layout.levels
    band_size = cap * band_zones

    out: dict[str, int] = {}
    skus = h.index
    for b0 in range(0, len(skus), band_size):
        band = skus[b0 : b0 + band_size]
        band_hits = h.loc[band].to_numpy(dtype=float)
        co = cooccurrence(lines, band).toarray()
        np.fill_diagonal(co, 0.0)
        placed = np.zeros(len(band), dtype=bool)
        clusters: list[list[int]] = []
        while not placed.all():
            seed = int(np.flatnonzero(~placed)[0])  # band is in velocity order
            cluster = [seed]
            placed[seed] = True
            score = co[seed].copy()
            while len(cluster) < cap and not placed.all():
                cond = np.where(placed, -1.0, score / np.maximum(band_hits, 1.0))
                j = int(np.argmax(cond))
                if cond[j] <= 0:  # nothing left that is ordered with this cluster
                    j = int(np.flatnonzero(~placed)[0])
                cluster.append(j)
                placed[j] = True
                score += co[j]
            clusters.append(cluster)

        # The band's share of the zone-major slot sequence (closest zones first); clusters
        # take slots in order, so each cluster lands in one zone or two neighbouring ones.
        slot_iter = iter(seq[b0 : b0 + band_size])
        for cluster in clusters:
            for j in sorted(cluster, key=lambda k: -band_hits[k]):
                out[band[j]] = int(next(slot_iter))
    return pd.Series(out, name="slot").loc[skus]


def assign(
    policy: str,
    train_lines: pd.DataFrame,
    layout: Layout,
    rng: np.random.Generator,
) -> pd.Series:
    h = hits(train_lines)
    if len(h) > layout.n_slots:
        raise ValueError(f"{len(h)} SKUs do not fit in {layout.n_slots} slots")
    if policy == "random":
        return assign_random(h.index, layout, rng)
    if policy == "velocity":
        return assign_velocity(h, layout)
    if policy == "abc":
        return assign_abc(h, layout, rng)
    if policy == "affinity":
        return assign_affinity(h, train_lines, layout)
    raise ValueError(f"unknown policy {policy!r}")


def place_new(
    assignment: pd.Series, new_skus, layout: Layout, rng: np.random.Generator
) -> pd.Series:
    """SKUs first seen after slotting go into free slots at random, as a WMS would put a
    new item wherever there is room until the next re-slot."""
    new_skus = pd.Index(new_skus).difference(assignment.index)
    if len(new_skus) == 0:
        return assignment
    free = np.setdiff1d(np.arange(layout.n_slots), assignment.to_numpy())
    if len(new_skus) > len(free):
        raise ValueError("not enough free slots for new SKUs")
    extra = pd.Series(rng.permutation(free)[: len(new_skus)], index=new_skus, name="slot")
    return pd.concat([assignment, extra])
