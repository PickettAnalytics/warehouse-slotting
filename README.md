# Warehouse slotting & pick paths

Order pickers in a manual warehouse spend more of their time walking than doing anything else. This project replays almost 40,000 real orders through a simulated warehouse to answer three practical questions:

1. Which changes cut walking most: **routing**, **batching** or **slotting**?
2. What does each take to put in place?
3. How do you keep the gains once demand shifts?

Write-up with an interactive floor plan: **[pickettanalytics.com/Warehouse-Slotting](https://pickettanalytics.com/Warehouse-Slotting/)**

## Results

Every slotting decision uses the first year of orders (Dec 2009 – Nov 2010). Every result is measured on the following year (19,773 orders, 517,287 pick lines), so nothing is fitted after the fact.

The starting point is random slots, one order per trip and an S-shape route: **17.4 m of walking per line picked**, with walking at 55% of picker time.

| Change (one at a time) | Walking per line | What it takes |
|---|---|---|
| Better route (largest gap) | −16% | Picker training or a WMS setting |
| Slot by velocity | −20% | A one-off stock move, then upkeep |
| Batch 4 orders per trip | −51% | Multi-tote carts and a batching rule |
| All three together | −63% | All of the above |

- **Co-location barely helps.** Putting products that are ordered together side by side adds only about 2 points on top of velocity slotting.
- **Slotting goes stale.** 19% of second-year lines are products that didn't exist in the first year.
- **A partial re-slot is the efficient fix.** A monthly re-slot that moves only products two or more of ten priority levels out of place keeps 69% of the benefit of a full monthly re-slot. It moves about 280 products a month instead of about 3,800.

| Re-slotting plan | Walking per line | Products moved per re-slot |
|---|---|---|
| Slot once | 11.2 m | – |
| Full re-slot monthly | 9.7 m | ~3,800 |
| Monthly, move only products 2+ levels out of place | 10.1 m | ~280 |

All results use largest-gap routing, discrete picking and velocity slotting, on second-year orders.

## Method

| Module | What it does |
|---|---|
| `src/slotting/data.py` | Downloads the dataset, checks its SHA-256 against `data/SHA256SUMS`, and cleans it into one row per (order, product) |
| `src/slotting/layout.py` | Builds a single-block warehouse: parallel aisles, front and back cross-aisles, and a drop-off point at the front of the first aisle |
| `src/slotting/policies.py` | Slotting policies: random, velocity, ABC classes, and velocity + co-location; also places new products in free slots |
| `src/slotting/routing.py` | S-shape and largest-gap routes, as closed-form distances for every trip at once plus waypoint paths for drawing |
| `src/slotting/batching.py` | Discrete picking, first-come-first-served batching, and seed batching (add the orders that open the fewest new aisles) |
| `src/slotting/evaluate.py` | Time split, scenario grid, the partial re-slot rule, and the re-slot cadence analysis |
| `src/slotting/export.py` | Writes `outputs/results.json`, the only input the web page reads |

### Assumptions

| Assumption | Value | Affects |
|---|---|---|
| Layout | 20 aisles × 33 m, 3 m apart, 4 levels, 5,280 locations (all products + 10%) | Everything |
| Location size | All equal, one product each | Everything |
| Shelf height | Every level counts the same | Everything |
| Pickers | One at a time; no congestion | Everything |
| Batching | Up to 4 orders and 100 lines per trip, never across days | Batching results |
| Walking speed / time per line / time per trip | 1.0 m/s / 12 s / 60 s | Lines-per-man-hour estimates only |

Product size, shelf height and slot design are left for a follow-up.

### Tests

`tests/` runs on small synthetic order sets; nothing is downloaded. It checks:
- routing distances worked out by hand on tiny layouts
- that each drawn path matches its closed-form distance and passes every pick
- that no heuristic beats the brute-force optimal tour
- that every policy gives each product exactly one slot
- deterministic seeds
- batching limits
- the cleaning rules
- the partial re-slot rule

## Reproduce

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"        # Windows: .venv\Scripts\pip
make all PYTHON=.venv/bin/python          # data -> prepare -> simulate -> export, a few minutes
make pytest lint PYTHON=.venv/bin/python
```

Without `make`, run `python -m slotting data|prepare|simulate|export` with `src` on `PYTHONPATH`.

`scripts/check_page.py` checks every number tagged in the web page against `results.json`.

### Cleaning

The raw data has 1,067,371 lines. Lines that appear in both of the workbook's yearly sheets (1–9 Dec 2010) are kept once, leaving 1,044,848. From those:

| Removed | Lines |
|---|---|
| Cancellations (invoice starts with `C`) | 19,165 |
| Zero or negative quantity | 3,393 |
| Zero price | 2,636 |
| Codes that aren't shelf items (postage, fees, adjustments, vouchers) | 4,585 |
| Repeat lines for the same product in one order (merged) | 23,035 |

The result is 992,034 pick lines, 39,516 orders and 4,723 products.

## Data

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The raw file is downloaded by `make data` and is not redistributed here.

## Licence

Code: MIT (see `LICENSE`).
