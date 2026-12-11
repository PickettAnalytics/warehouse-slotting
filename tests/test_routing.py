import numpy as np
import pandas as pd
import pytest

from slotting import routing
from slotting.layout import Layout

# Tiny layout: 4 aisles 3 m apart, aisle length L = 10 m, depot in line with aisle 0.
LAY = Layout(n_aisles=4, bays_per_side=10, levels=1, bay_width=1.0, aisle_pitch=3.0)
L = LAY.length


def stops(*picks):
    """picks: (trip, aisle, y) tuples."""
    return pd.DataFrame(picks, columns=["trip", "aisle", "y"])


def test_layout_geometry():
    assert L == 10
    assert LAY.n_slots == 4 * 2 * 10 * 1 == len(LAY.slots)
    s = LAY.slots
    assert s["y"].min() == 0.5 and s["y"].max() == 9.5
    assert s["x"].max() == 9.0


def test_sized_for_has_room():
    lay = Layout.sized_for(4800)
    assert lay.n_slots >= 4800 * 1.1


@pytest.mark.parametrize("routing_name", routing.ROUTINGS)
def test_single_aisle_is_a_return_trip(routing_name):
    # Aisle 1 (x=3), deepest pick at y=4: 3 out + 4 in + 4 back + 3 home.
    d = routing.distances(stops((0, 1, 2.0), (0, 1, 4.0)), LAY, routing_name)
    assert d.loc[0] == pytest.approx(14.0)


def test_s_shape_hand_computed():
    # Aisles 0, 2, 3 (odd count): traverse 0 and 2 fully (20), return into 3 to y=6 (12),
    # horizontal out to x=9 and back (18).
    d = routing.s_shape(stops((0, 0, 1.0), (0, 2, 5.0), (0, 3, 6.0)), LAY)
    assert d.loc[0] == pytest.approx(20 + 12 + 18)


def test_largest_gap_hand_computed():
    # Aisles 0, 1, 3. First and last full (20). Middle aisle 1 picks at y=2 and y=9:
    # gaps front 2, between 7, back 1 -> largest 7 -> cost 2*2 + 2*1 = 6. Horizontal 18.
    d = routing.largest_gap(stops((0, 0, 5.0), (0, 1, 2.0), (0, 1, 9.0), (0, 3, 5.0)), LAY)
    assert d.loc[0] == pytest.approx(20 + 6 + 18)


def test_trips_are_independent():
    s = stops((0, 1, 4.0), (1, 1, 4.0), (1, 3, 9.0))
    both = routing.s_shape(s, LAY)
    alone = routing.s_shape(s[s.trip == 1], LAY)
    assert both.loc[1] == pytest.approx(alone.loc[1])
    assert both.loc[0] == pytest.approx(14.0)


def random_trip(rng, n):
    return rng.integers(0, LAY.n_aisles, n), rng.integers(0, 10, n) + 0.5


@pytest.mark.parametrize("routing_name", routing.ROUTINGS)
def test_path_matches_closed_form(routing_name):
    rng = np.random.default_rng(0)
    for _ in range(300):
        a, y = random_trip(rng, int(rng.integers(1, 15)))
        d = routing.distances(stops(*[(0, ai, yi) for ai, yi in zip(a, y)]), LAY, routing_name)
        pts = routing.path(a, y, LAY, routing_name)
        assert routing.path_length(pts) == pytest.approx(d.loc[0])


@pytest.mark.parametrize("routing_name", routing.ROUTINGS)
def test_path_visits_every_pick(routing_name):
    rng = np.random.default_rng(1)
    for _ in range(100):
        a, y = random_trip(rng, int(rng.integers(1, 10)))
        pts = routing.path(a, y, LAY, routing_name)
        for ai, yi in zip(a, y):
            x = float(LAY.aisle_x(ai))
            covered = any(
                x1 == x2 == x and min(y1, y2) <= yi <= max(y1, y2)
                for (x1, y1), (x2, y2) in zip(pts, pts[1:])
            )
            assert covered, (ai, yi, pts)


@pytest.mark.parametrize("routing_name", routing.ROUTINGS)
def test_heuristics_never_beat_optimal(routing_name):
    rng = np.random.default_rng(2)
    for _ in range(150):
        a, y = random_trip(rng, int(rng.integers(1, 7)))
        d = routing.distances(stops(*[(0, ai, yi) for ai, yi in zip(a, y)]), LAY, routing_name)
        assert d.loc[0] >= routing.optimal_distance(a, y, LAY) - 1e-9


def test_largest_gap_no_worse_than_s_shape_for_sparse_trips():
    # Not a theorem in general, but holds on average for few picks per aisle.
    rng = np.random.default_rng(3)
    rows = []
    for t in range(500):
        a, y = random_trip(rng, 3)
        rows += [(t, ai, yi) for ai, yi in zip(a, y)]
    s = stops(*rows)
    assert routing.largest_gap(s, LAY).mean() <= routing.s_shape(s, LAY).mean()
