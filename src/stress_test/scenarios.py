"""
src/stress_test/scenarios.py
-----------------------------
Historical and hypothetical stress testing.

Two approaches
--------------
1. Historical Scenario: replay actual crisis period returns
2. Hypothetical Scenario: apply user-defined asset shocks
"""

import numpy as np
import pandas as pd


# ─────────────────────────────────────────
# 1. Historical Scenario
# ─────────────────────────────────────────

def historical_scenario(returns: pd.DataFrame,
                         weights: pd.Series,
                         start: str,
                         end: str,
                         scenario_name: str,
                         portfolio_value: float = 1_000_000) -> dict:
    """
    Replay portfolio returns during a historical stress period.

    Parameters
    ----------
    returns         : daily log returns DataFrame (assets x dates)
    weights         : portfolio weights Series
    start / end     : stress window (str, 'YYYY-MM-DD')
    scenario_name   : label for display
    portfolio_value : initial NAV

    Returns
    -------
    dict with:
      period_return : cumulative portfolio return over scenario
      period_pnl    : dollar P&L
      max_drawdown  : max peak-to-trough drawdown in window
      worst_day     : single worst day loss
      asset_returns : per-asset cumulative returns in window
    """
    mask    = (returns.index >= start) & (returns.index <= end)
    sub     = returns.loc[mask]

    if sub.empty:
        return {"error": f"No data found between {start} and {end}"}

    # Portfolio returns in window
    port_ret = sub.dot(weights)

    # Cumulative return
    cum_ret  = (1 + port_ret).cumprod()
    total_ret = cum_ret.iloc[-1] - 1

    # Max drawdown in window
    roll_max  = cum_ret.cummax()
    drawdown  = (cum_ret - roll_max) / roll_max
    max_dd    = drawdown.min()

    # Per-asset cumulative return
    asset_cum = (1 + sub).cumprod().iloc[-1] - 1

    return {
        "scenario"       : scenario_name,
        "start"          : start,
        "end"            : end,
        "n_days"         : len(sub),
        "period_return"  : round(float(total_ret), 4),
        "period_pnl_usd" : round(float(total_ret * portfolio_value), 2),
        "max_drawdown"   : round(float(max_dd), 4),
        "worst_day"      : round(float(port_ret.min()), 4),
        "best_day"       : round(float(port_ret.max()), 4),
        "asset_returns"  : asset_cum.round(4).to_dict(),
        "daily_port_ret" : port_ret,           # for plotting
        "cumulative_ret" : cum_ret - 1,        # for plotting
    }


def run_historical_scenarios(returns: pd.DataFrame,
                              weights: pd.Series,
                              scenarios: list[dict],
                              portfolio_value: float = 1_000_000) -> list[dict]:
    """
    Run multiple historical scenarios from config.

    scenarios: list of dicts with keys: name, start, end
    """
    results = []
    for s in scenarios:
        r = historical_scenario(
            returns, weights,
            start=s["start"], end=s["end"],
            scenario_name=s["name"],
            portfolio_value=portfolio_value,
        )
        results.append(r)
    return results


# ─────────────────────────────────────────
# 2. Hypothetical Scenario
# ─────────────────────────────────────────

def hypothetical_scenario(weights: pd.Series,
                           shocks: dict,
                           scenario_name: str,
                           portfolio_value: float = 1_000_000) -> dict:
    """
    Apply instantaneous % shocks to each asset.

    Parameters
    ----------
    weights         : portfolio weights (must include all shock tickers)
    shocks          : {ticker: shock_pct}  e.g. {'SPY': -0.30, 'TLT': -0.10}
    scenario_name   : label
    portfolio_value : initial NAV

    Returns
    -------
    dict with portfolio P&L and per-asset P&L
    """
    asset_pnl = {}
    port_pnl  = 0.0

    for ticker, shock in shocks.items():
        if ticker not in weights.index:
            continue
        w          = weights[ticker]
        asset_loss = shock * w * portfolio_value
        asset_pnl[ticker] = {
            "weight"   : round(w, 4),
            "shock_pct": round(shock, 4),
            "pnl_usd"  : round(asset_loss, 2),
        }
        port_pnl += asset_loss

    port_return = port_pnl / portfolio_value

    return {
        "scenario"        : scenario_name,
        "portfolio_pnl"   : round(port_pnl, 2),
        "portfolio_return": round(port_return, 4),
        "asset_breakdown" : asset_pnl,
    }


def run_hypothetical_scenarios(weights: pd.Series,
                                scenarios: list[dict],
                                portfolio_value: float = 1_000_000) -> list[dict]:
    """
    Run multiple hypothetical scenarios from config.

    scenarios: list of dicts with keys: name, shocks
    """
    results = []
    for s in scenarios:
        r = hypothetical_scenario(
            weights,
            shocks=s["shocks"],
            scenario_name=s["name"],
            portfolio_value=portfolio_value,
        )
        results.append(r)
    return results


# ─────────────────────────────────────────
# 3. Scenario Comparison Summary
# ─────────────────────────────────────────

def scenario_summary_table(historical_results: list[dict],
                            hypothetical_results: list[dict]) -> pd.DataFrame:
    """
    Combine all scenario results into a single comparison DataFrame.
    """
    rows = []

    for r in historical_results:
        if "error" in r:
            continue
        rows.append({
            "Type"           : "Historical",
            "Scenario"       : r["scenario"],
            "Period Return"  : f"{r['period_return']:.1%}",
            "P&L (USD)"      : f"${r['period_pnl_usd']:,.0f}",
            "Max Drawdown"   : f"{r['max_drawdown']:.1%}",
            "Worst Day"      : f"{r['worst_day']:.2%}",
        })

    for r in hypothetical_results:
        rows.append({
            "Type"           : "Hypothetical",
            "Scenario"       : r["scenario"],
            "Period Return"  : f"{r['portfolio_return']:.1%}",
            "P&L (USD)"      : f"${r['portfolio_pnl']:,.0f}",
            "Max Drawdown"   : "N/A",
            "Worst Day"      : "N/A",
        })

    return pd.DataFrame(rows)