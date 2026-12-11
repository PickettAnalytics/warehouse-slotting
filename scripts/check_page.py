"""Check that every tagged number on the project page matches results.json.

Usage: python scripts/check_page.py <page index.html> <results.json>

Numbers in the page text are tagged <span data-k="key" data-f="format">text</span>. The key
is looked up in results["summary"], then results["data"], then results["data"]["cleaning"].
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

TAG = re.compile(r'<span data-k="([^"]+)" data-f="([^"]+)">([^<]*)</span>')


def half_up(x: float, nd: int = 0) -> float:
    f = 10**nd
    return math.floor(abs(x) * f + 0.5) / f * (1 if x >= 0 else -1)


FORMATS = {
    "pct": lambda x: f"{int(half_up(abs(x) * 100))}%",
    "pts": lambda x: f"{int(half_up(abs(x) * 100))}",
    "m1": lambda x: f"{half_up(x, 1):.1f} m",
    "int": lambda x: f"{int(x):,}",
    "round10": lambda x: f"{int(half_up(x, -1)):,}",
    "round100": lambda x: f"{int(half_up(x, -2)):,}",
}


def lookup(res: dict, key: str):
    for scope in (res["summary"], res["data"], res["data"]["cleaning"]):
        if key in scope:
            return scope[key]
    raise KeyError(key)


def main(page: str, results: str) -> int:
    html = Path(page).read_text(encoding="utf-8")
    res = json.loads(Path(results).read_text(encoding="utf-8"))
    tags = TAG.findall(html)
    bad = 0
    for key, fmt, text in tags:
        want = FORMATS[fmt](lookup(res, key))
        if text != want:
            bad += 1
            print(f"MISMATCH {key} ({fmt}): page says {text!r}, results say {want!r}")
    print(f"{len(tags)} tagged numbers checked, {bad} mismatches")
    return 1 if bad or not tags else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
