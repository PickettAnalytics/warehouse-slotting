"""A parametric single-block picker-to-parts warehouse.

    back cross-aisle   y = L
    |  |  |  |  |  |
    |  |  |  |  |  |   parallel pick aisles, racks on both sides, `levels` shelves per bay
    |  |  |  |  |  |
    front cross-aisle  y = 0      depot (pick-up / drop-off) on the front cross-aisle

Pickers walk the aisle centreline and pick from both faces and every shelf level at a bay
without extra travel, so a slot's travel position is (aisle x, bay y). Vertical reach and
the "golden zone" are not modelled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Layout:
    n_aisles: int = 20
    bays_per_side: int = 33
    levels: int = 4
    bay_width: float = 1.0  # metres along the aisle per bay
    aisle_pitch: float = 3.0  # metres between aisle centrelines (rack + aisle + rack)
    depot_x: float = 0.0  # depot on the front cross-aisle, in line with the first aisle
    slots: pd.DataFrame = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        aisle, side, bay, level = np.meshgrid(
            np.arange(self.n_aisles),
            np.arange(2),
            np.arange(self.bays_per_side),
            np.arange(self.levels),
            indexing="ij",
        )
        df = pd.DataFrame(
            {
                "aisle": aisle.ravel(),
                "side": side.ravel(),
                "bay": bay.ravel(),
                "level": level.ravel(),
            }
        )
        df["x"] = df["aisle"] * self.aisle_pitch
        df["y"] = (df["bay"] + 0.5) * self.bay_width
        # Walking distance from the depot via the front cross-aisle: the natural
        # "closeness" ranking used to put fast movers near the depot.
        df["cost"] = (df["x"] - self.depot_x).abs() + df["y"]
        df.index.name = "slot"
        object.__setattr__(self, "slots", df)

    @property
    def length(self) -> float:
        """Aisle length L: distance between the front and back cross-aisles."""
        return self.bays_per_side * self.bay_width

    @property
    def n_slots(self) -> int:
        return self.n_aisles * 2 * self.bays_per_side * self.levels

    def aisle_x(self, aisle):
        return np.asarray(aisle) * self.aisle_pitch

    @classmethod
    def sized_for(cls, n_skus: int, spare: float = 0.10, **kwargs) -> Layout:
        """Smallest layout with the default aisle count holding n_skus plus spare slots."""
        n_aisles = kwargs.pop("n_aisles", cls.n_aisles)
        levels = kwargs.pop("levels", cls.levels)
        need = math.ceil(n_skus * (1 + spare))
        bays = math.ceil(need / (n_aisles * 2 * levels))
        return cls(n_aisles=n_aisles, bays_per_side=bays, levels=levels, **kwargs)
