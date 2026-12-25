"""Loads market data from the full CSV, or from small per-stock files on the web."""

import os
import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import streamlit as st

RUNNING_IN_BROWSER = sys.platform == "emscripten"

DATASET_DIR = Path(__file__).resolve().parent / "new dataset stock"
STOCKS_PATH = DATASET_DIR / "sp500_stocks.csv"
COMPANIES_PATH = DATASET_DIR / "sp500_companies.csv"


@st.cache_data
def load_company_names():
    companies = pd.read_csv(COMPANIES_PATH)
    return dict(zip(companies["symbol"], companies["company"]))


def load_symbols():
    if RUNNING_IN_BROWSER:
        return _download("symbols.txt").split()
    return sorted(_load_all_stocks()["symbol"].dropna().unique())


def load_prices(symbol):
    """Returns the date and close columns for one stock, oldest first."""
    if RUNNING_IN_BROWSER:
        prices = pd.read_csv(
            StringIO(_download(f"{symbol}.csv")), parse_dates=["date"]
        )
    else:
        stocks = _load_all_stocks()
        prices = stocks.loc[stocks["symbol"] == symbol, ["date", "close"]]
    return prices.dropna().sort_values("date").reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner="Loading 25 years of market data...")
def _load_all_stocks():
    return pd.read_csv(
        STOCKS_PATH,
        parse_dates=["date"],
        usecols=["date", "close", "symbol"],
    )


@st.cache_data(show_spinner="Loading 25 years of market data...")
def _download(filename):
    from pyodide.http import open_url

    return open_url(os.environ["WEB_DATA_URL"] + filename).read()
