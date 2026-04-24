"""
data/fetch.py
-------------
Downloads and caches price data for all portfolio assets.
Uses yfinance; falls back to cached CSV if offline.
"""

import os
import yaml
import numpy as np
import pandas as pd
import yfinance as yf

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "portfolio.yaml")
CACHE_DIR   = os.path.join(os.path.dirname(__file__), "cache")


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def fetch_prices(tickers: list[str],
                 start: str,
                 end: str,
                 use_cache: bool = True) -> pd.DataFrame:
    """
    Download adjusted close prices for given tickers.
    Returns a DataFrame indexed by date with one column per ticker.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, "prices.csv")

    if use_cache and os.path.exists(cache_file):
        prices = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        # Return cached if all tickers present
        if all(t in prices.columns for t in tickers):
            return prices[tickers]

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw

    prices.dropna(how="all", inplace=True)
    prices.to_csv(cache_file)
    return prices[tickers]


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Log returns."""
    return np.log(prices / prices.shift(1)).dropna()


def get_portfolio_returns(weights: list[float],
                          returns: pd.DataFrame) -> pd.Series:
    """Weighted portfolio log returns."""
    w = pd.Series(weights, index=returns.columns)
    return returns.dot(w)


def load_all():
    """
    Convenience: load config, fetch prices, compute returns.
    Returns (config, prices, returns, port_returns).
    """
    cfg     = load_config()
    tickers = cfg["portfolio"]["tickers"]
    weights = cfg["portfolio"]["weights"]
    start   = cfg["data"]["start_date"]
    end     = cfg["data"]["end_date"]

    prices      = fetch_prices(tickers, start, end)
    returns     = compute_returns(prices)
    port_returns = get_portfolio_returns(weights, returns)

    return cfg, prices, returns, port_returns


if __name__ == "__main__":
    cfg, prices, returns, port_ret = load_all()
    print(f"Loaded {len(prices)} days of data for {list(prices.columns)}")
    print(f"Portfolio annualised return: {port_ret.mean()*252:.2%}")
    print(f"Portfolio annualised vol:    {port_ret.std()*252**0.5:.2%}")