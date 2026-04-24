"""
src/market_risk/var_engine.py
------------------------------
Three VaR methods + Expected Shortfall.

Methods
-------
- Historical Simulation
- Parametric (normal + EWMA covariance)
- Monte Carlo (GBM)
"""

import numpy as np
import pandas as pd
from scipy import stats


# ─────────────────────────────────────────
# 1. Historical Simulation VaR & ES
# ─────────────────────────────────────────

def historical_var(returns: pd.Series,
                   confidence: float = 0.99,
                   window: int = 252) -> pd.Series:
    """
    Rolling Historical Simulation VaR.
    Returns a Series of daily VaR estimates (positive = loss).
    """
    return (
        returns
        .rolling(window)
        .quantile(1 - confidence)
        .abs()
    )


def historical_es(returns: pd.Series,
                  confidence: float = 0.99,
                  window: int = 252) -> pd.Series:
    """
    Rolling Expected Shortfall (CVaR) via historical simulation.
    ES = mean of losses beyond the VaR threshold.
    """
    def _es(x):
        cutoff = np.quantile(x, 1 - confidence)
        tail   = x[x <= cutoff]
        return -tail.mean() if len(tail) > 0 else np.nan

    return returns.rolling(window).apply(_es, raw=True)


# ─────────────────────────────────────────
# 2. Parametric VaR (EWMA vol)
# ─────────────────────────────────────────

def ewma_volatility(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """
    RiskMetrics EWMA variance estimate.
    lam = 0.94 is the standard daily decay factor.
    """
    var = returns.var()
    ewma_var = []
    for r in returns:
        var = lam * var + (1 - lam) * r ** 2
        ewma_var.append(var)
    return pd.Series(np.sqrt(ewma_var), index=returns.index)


def parametric_var(returns: pd.Series,
                   confidence: float = 0.99,
                   lam: float = 0.94) -> pd.Series:
    """
    Parametric VaR assuming normally distributed returns.
    Uses EWMA volatility for time-varying risk.
    """
    vol = ewma_volatility(returns, lam)
    z   = stats.norm.ppf(1 - confidence)
    return (vol * abs(z)).rename("parametric_var")


def parametric_es(returns: pd.Series,
                  confidence: float = 0.99,
                  lam: float = 0.94) -> pd.Series:
    """
    Parametric ES: E[L | L > VaR] under normality.
    ES = vol * phi(z) / (1 - confidence)
    """
    vol  = ewma_volatility(returns, lam)
    z    = stats.norm.ppf(confidence)
    es   = vol * stats.norm.pdf(z) / (1 - confidence)
    return es.rename("parametric_es")


# ─────────────────────────────────────────
# 3. Monte Carlo VaR
# ─────────────────────────────────────────

def monte_carlo_var(returns: pd.Series,
                    confidence: float = 0.99,
                    n_sims: int = 10_000,
                    horizon: int = 1,
                    window: int = 252) -> pd.Series:
    """
    Monte Carlo VaR using rolling mean/vol estimated from recent data.
    Simulates GBM paths over `horizon` days.
    Returns rolling MC VaR series.
    """
    mu  = returns.rolling(window).mean()
    vol = returns.rolling(window).std()

    mc_var = []
    for i in range(len(returns)):
        m = mu.iloc[i]
        s = vol.iloc[i]
        if np.isnan(m) or np.isnan(s):
            mc_var.append(np.nan)
            continue
        # GBM: simulate log-return over horizon
        shocks   = np.random.normal(m * horizon, s * np.sqrt(horizon), n_sims)
        mc_var.append(abs(np.percentile(shocks, (1 - confidence) * 100)))

    return pd.Series(mc_var, index=returns.index, name="mc_var")


# ─────────────────────────────────────────
# 4. Summary snapshot (for dashboard)
# ─────────────────────────────────────────

def var_summary(returns: pd.Series,
                confidence: float = 0.99,
                window: int = 252,
                lam: float = 0.94,
                portfolio_value: float = 1_000_000) -> dict:
    """
    Returns latest point-in-time VaR & ES estimates
    in both % and dollar terms.
    """
    hist_var  = historical_var(returns, confidence, window).iloc[-1]
    hist_es   = historical_es(returns, confidence, window).iloc[-1]
    para_var  = parametric_var(returns, confidence, lam).iloc[-1]
    para_es   = parametric_es(returns, confidence, lam).iloc[-1]

    return {
        "confidence": confidence,
        "historical_var_pct"  : hist_var,
        "historical_var_usd"  : hist_var  * portfolio_value,
        "historical_es_pct"   : hist_es,
        "historical_es_usd"   : hist_es   * portfolio_value,
        "parametric_var_pct"  : para_var,
        "parametric_var_usd"  : para_var  * portfolio_value,
        "parametric_es_pct"   : para_es,
        "parametric_es_usd"   : para_es   * portfolio_value,
    }