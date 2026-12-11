"""Download, verify and clean the UCI Online Retail II dataset.

Source: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D  (CC BY 4.0)

The raw zip is never edited or committed. Its SHA-256 is tracked in data/SHA256SUMS so a
re-download that differs from the one the results were built on fails loudly.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
DATA_DIR = Path("data")
RAW_ZIP = DATA_DIR / "raw" / "online_retail_ii.zip"
SUMS = DATA_DIR / "SHA256SUMS"
RAW_PARQUET = DATA_DIR / "processed" / "raw_lines.parquet"
ORDER_LINES = DATA_DIR / "processed" / "order_lines.parquet"
CLEAN_LOG = DATA_DIR / "processed" / "clean_log.json"

# A product StockCode is five digits, optionally followed by a short letter suffix
# (colour or size variants such as 85123A, 15056BL), or a DCGS... party-bag code.
# Everything else is a fee, postage, adjustment, voucher or test code (POST, DOT, M, C2,
# BANK CHARGES, AMAZONFEE, ADJUST, gift_0001_10, TEST001, ...), none of which is picked
# from a shelf.
PRODUCT_CODE = re.compile(r"^(\d{5}[A-Z]{0,3}|DCGS[0-9A-Z]+)$")

# The file's headers differ from the names on the UCI page; accept either.
COLUMNS = {
    "Invoice": "invoice",
    "InvoiceNo": "invoice",
    "StockCode": "sku",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "UnitPrice": "price",
    "Customer ID": "customer_id",
    "CustomerID": "customer_id",
    "Country": "country",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(force: bool = False) -> Path:
    """Fetch the zip (no account needed) and check it against data/SHA256SUMS.

    The first download records its hash; every later one must match it.
    """
    RAW_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if force or not RAW_ZIP.exists():
        resp = requests.get(URL, timeout=300)
        resp.raise_for_status()
        RAW_ZIP.write_bytes(resp.content)

    digest = sha256(RAW_ZIP)
    name = RAW_ZIP.name
    recorded = {}
    if SUMS.exists():
        for line in SUMS.read_text().splitlines():
            if line.strip():
                h, n = line.split(maxsplit=1)
                recorded[n.strip()] = h
    if name in recorded:
        if recorded[name] != digest:
            raise RuntimeError(
                f"{name} hash {digest} does not match recorded {recorded[name]}. "
                "The source file changed; re-check results before updating data/SHA256SUMS."
            )
    else:
        with SUMS.open("a") as f:
            f.write(f"{digest}  {name}\n")
    return RAW_ZIP


def read_raw(zip_path: Path = RAW_ZIP) -> pd.DataFrame:
    """Read both yearly sheets of the workbook into one frame with standard column names.

    The two sheets overlap at the year boundary, so an invoice found in both is taken
    from the first sheet only.
    """
    with zipfile.ZipFile(zip_path) as z:
        xlsx = next(n for n in z.namelist() if n.lower().endswith(".xlsx"))
        sheets = pd.read_excel(io.BytesIO(z.read(xlsx)), sheet_name=None, dtype=str)

    frames, seen = [], set()
    for sheet_name, df in sheets.items():
        df = df.rename(columns=COLUMNS)
        df["sheet"] = sheet_name
        df = df[~df["invoice"].isin(seen)]
        seen.update(df["invoice"].unique())
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw["quantity"] = pd.to_numeric(raw["quantity"], errors="coerce")
    raw["price"] = pd.to_numeric(raw["price"], errors="coerce")
    raw["invoice_date"] = pd.to_datetime(raw["invoice_date"], errors="coerce")
    return raw


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Turn invoice lines into pick lines: one row per (order, SKU).

    Returns the pick lines and a log of how many raw lines each rule removed, so the
    write-up can state exactly what was dropped.
    """
    log = {"raw_lines": len(raw)}
    df = raw.copy()
    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["sku"] = df["sku"].astype(str).str.strip().str.upper()

    rules = [
        ("cancellations", df["invoice"].str.upper().str.startswith("C")),
        ("non_positive_quantity", ~(df["quantity"] > 0)),
        ("non_positive_price", ~(df["price"] > 0)),
        ("non_product_code", ~df["sku"].str.match(PRODUCT_CODE)),
        ("missing_date", df["invoice_date"].isna()),
    ]
    keep = pd.Series(True, index=df.index)
    for name, mask in rules:
        # Count only lines not already removed by an earlier rule.
        log[f"dropped_{name}"] = int((mask & keep).sum())
        keep &= ~mask
    df = df[keep]

    lines = (
        df.groupby(["invoice", "sku"], as_index=False)
        .agg(
            quantity=("quantity", "sum"),
            invoice_date=("invoice_date", "min"),
            customer_id=("customer_id", "first"),
            country=("country", "first"),
        )
    )
    # An order ships at one time: use the invoice's earliest timestamp for every line.
    lines["invoice_date"] = lines.groupby("invoice")["invoice_date"].transform("min")
    lines["quantity"] = lines["quantity"].astype("int64")
    log["duplicate_lines_merged"] = int(len(df) - len(lines))
    log["pick_lines"] = len(lines)
    log["orders"] = int(lines["invoice"].nunique())
    log["skus"] = int(lines["sku"].nunique())
    return lines.sort_values(["invoice_date", "invoice", "sku"]).reset_index(drop=True), log


def prepare() -> tuple[pd.DataFrame, dict]:
    """Download if needed, cache the raw sheets as parquet, write cleaned pick lines."""
    download()
    if RAW_PARQUET.exists():
        raw = pd.read_parquet(RAW_PARQUET)
    else:
        raw = read_raw()
        RAW_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(RAW_PARQUET, index=False)
    lines, log = clean(raw)
    lines.to_parquet(ORDER_LINES, index=False)
    CLEAN_LOG.write_text(json.dumps(log, indent=2))
    return lines, log


def load_lines() -> pd.DataFrame:
    return pd.read_parquet(ORDER_LINES)
