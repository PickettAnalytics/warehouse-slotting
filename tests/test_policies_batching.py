import numpy as np
import pandas as pd
import pytest

from slotting import batching, data, evaluate, policies
from slotting.layout import Layout


def synthetic_lines(n_orders=400, n_skus=150, seed=0):
    """Orders with skewed SKU popularity and a few co-ordered families."""
    rng = np.random.default_rng(seed)
    pop = 1 / np.arange(1, n_skus + 1) ** 0.9
    pop /= pop.sum()
    rows = []
    start = pd.Timestamp("2010-01-04 08:00")
    for o in range(n_orders):
        k = int(rng.integers(1, 12))
        skus = set(rng.choice(n_skus, size=k, p=pop))
        if rng.random() < 0.3:  # family: SKUs 40-44 bought together
            skus |= {40, 41, 42, 43, 44}
        t = start + pd.Timedelta(hours=int(o // 20) * 24 + o % 20 / 2)
        rows += [(f"{o:06d}", f"{s:05d}", t) for s in skus]
    return pd.DataFrame(rows, columns=["invoice", "sku", "invoice_date"])


LINES = synthetic_lines()
LAY = Layout.sized_for(LINES["sku"].nunique(), n_aisles=6, levels=2)


@pytest.mark.parametrize("policy", policies.POLICIES)
def test_every_sku_gets_its_own_slot(policy):
    asg = policies.assign(policy, LINES, LAY, np.random.default_rng(0))
    assert set(asg.index) == set(LINES["sku"].unique())
    assert asg.is_unique
    assert asg.between(0, LAY.n_slots - 1).all()


@pytest.mark.parametrize("policy", policies.POLICIES)
def test_policies_are_deterministic(policy):
    a = policies.assign(policy, LINES, LAY, np.random.default_rng(7))
    b = policies.assign(policy, LINES, LAY, np.random.default_rng(7))
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index())


def test_velocity_puts_fastest_sku_nearest_depot():
    asg = policies.assign("velocity", LINES, LAY, np.random.default_rng(0))
    fastest = policies.hits(LINES).index[0]
    assert LAY.slots.loc[asg[fastest], "cost"] == LAY.slots["cost"].min()


def test_affinity_keeps_family_together():
    asg = policies.assign("affinity", LINES, LAY, np.random.default_rng(0))
    fam = LAY.slots.loc[asg[[f"{s:05d}" for s in range(40, 45)]]]
    assert fam["aisle"].nunique() <= 2


def test_place_new_uses_free_slots_only():
    train = LINES[LINES["sku"] != "00149"]
    asg = policies.assign("velocity", train, LAY, np.random.default_rng(0))
    full = policies.place_new(asg, ["00149"], LAY, np.random.default_rng(0))
    assert full.is_unique and "00149" in full.index


def located():
    asg = policies.assign("velocity", LINES, LAY, np.random.default_rng(0))
    return evaluate.locate(LINES, asg, LAY)


@pytest.mark.parametrize("name", batching.BATCHINGS)
def test_batches_respect_limits(name):
    loc = located()
    trip = batching.trips(loc, name, k=4, max_lines=30)
    per_trip = loc.assign(trip=trip).groupby("trip")
    orders = per_trip["invoice"].nunique()
    assert orders.max() <= (1 if name == "discrete" else 4)
    # Every order lands in exactly one trip, and trips never span days.
    assert loc.assign(trip=trip).groupby("invoice")["trip"].nunique().max() == 1
    assert per_trip["invoice_date"].agg(lambda t: t.dt.normalize().nunique()).max() == 1
    lines_per_trip = per_trip.size()
    multi = orders > 1
    assert (lines_per_trip[multi] <= 30).all()


def test_seed_batching_beats_fcfs_on_aisles():
    loc = located()
    def aisles(name):
        t = batching.trips(loc, name, k=4, max_lines=100)
        return loc.assign(trip=t).groupby("trip")["aisle"].nunique().sum()
    assert aisles("seed") <= aisles("fcfs")


def test_clean_rules():
    raw = pd.DataFrame({
        "invoice": ["1", "1", "C2", "3", "4", "5", "5"],
        "sku": ["85123a", "POST", "85123A", "22423", "DCGS0058", "22423", "22423"],
        "quantity": [6, 1, -6, 0, 2, 3, 4],
        "price": [2.5, 18.0, 2.5, 1.0, 0.8, 1.0, 1.0],
        "invoice_date": pd.to_datetime(["2010-01-01"] * 7),
        "customer_id": ["a"] * 7,
        "country": ["UK"] * 7,
    })
    lines, log = data.clean(raw)
    assert log["dropped_cancellations"] == 1
    assert log["dropped_non_positive_quantity"] == 1
    assert log["dropped_non_product_code"] == 1
    # Lower-case suffix is normalised; duplicate SKU lines in one invoice are merged.
    assert set(zip(lines.invoice, lines.sku)) == {("1", "85123A"), ("4", "DCGS0058"),
                                                  ("5", "22423")}
    assert lines.loc[lines.invoice == "5", "quantity"].item() == 7


def test_partial_reslot_moves_only_misplaced_skus():
    first, later = LINES.iloc[: len(LINES) // 2], LINES.iloc[len(LINES) // 2 :]
    cur = policies.assign("random", first, LAY, np.random.default_rng(0))
    new = evaluate.reslot_partial(cur, later, LAY, n_levels=10, tolerance=2)
    assert new.is_unique
    assert set(cur.index) <= set(new.index)
    moved = (new.loc[cur.index] != cur).sum()
    assert 0 < moved < len(cur)
    # Re-slotting an already velocity-slotted warehouse on the same history moves nothing.
    vel = policies.assign("velocity", later, LAY, np.random.default_rng(0))
    again = evaluate.reslot_partial(vel, later, LAY)
    assert (again.loc[vel.index] == vel).all()
