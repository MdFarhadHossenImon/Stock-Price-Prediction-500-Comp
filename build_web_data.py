"""Splits the full dataset into one small CSV per stock for the web version.

Run it once before hosting index.html:  python build_web_data.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "web_data"


def main():
    stocks = pd.read_csv(
        ROOT / "new dataset stock" / "sp500_stocks.csv",
        usecols=["date", "close", "symbol"],
    ).dropna()
    stocks["close"] = stocks["close"].round(4)

    OUTPUT_DIR.mkdir(exist_ok=True)
    symbols = []
    for symbol, prices in stocks.sort_values("date").groupby("symbol"):
        prices[["date", "close"]].to_csv(OUTPUT_DIR / f"{symbol}.csv", index=False)
        symbols.append(symbol)
    (OUTPUT_DIR / "symbols.txt").write_text("\n".join(symbols))
    print(f"Wrote {len(symbols)} stocks to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
