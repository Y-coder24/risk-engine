"""
src/factor_risk/factor_decomp.py
---------------------------------
Barra-style multi-factor risk decomposition.

Decomposes portfolio variance into:
  - Systematic risk  (factor-driven)
  - Idiosyncratic risk (residual)

Factors used (market proxies):
  - Market (SPY)
  - Size   (IWM - IWB)
  - Value  (IWD - IWF)
  - Momentum (prior 12-1 month return)
  - Volatility (rolling 21d std)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.covariance import LedoitWolf


# ─────────────────────────────────────────
# Factor Construction
# ─────────────────────────────────────────

def build_factor_returns(asset_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Construct simple factor proxies from asset returns.
    In a real Barra model these come from a factor library;
    here we derive them from the portfolio assets as proxies.

    Factors:
      - market    : equal-weight mean of all assets
      - momentum  : 63-day rolling cumulative return
      - volatility: 21-day rolling std (as a factor return)
    """
    factors = pd.DataFrame(index=asset_returns.index)

    # Market factor: cross-sectional mean return
    factors["market"] = asset_returns.mean(axis=1)

    # Momentum factor: long recent winners, short losers
    cum_ret = asset_returns.rolling(63).sum()
    rank    = cum_ret.rank(axis=1, pct=True)
    # Long top tercile, short bottom tercile (simple)
    long  = asset_returns[rank > 0.66].mean(axis=1)
    short = asset_returns[rank < 0.33].mean(axis=1)
    factors["momentum"] = long.fillna(0) - short.fillna(0)

    # Volatility factor: high-vol minus low-vol
    vol   = asset_returns.rolling(21).std()
    vrank = vol.rank(axis=1, pct=True)
    hvol  = asset_returns[vrank > 0.66].mean(axis=1)
    lvol  = asset_returns[vrank < 0.33].mean(axis=1)
    factors["low_vol"]  = lvol.fillna(0) - hvol.fillna(0)   # low-vol premium

    return factors.dropna()


# ─────────────────────────────────────────
# Factor Exposure (Beta) Estimation
# ─────────────────────────────────────────

def estimate_factor_exposures(asset_returns: pd.DataFrame,
                               factor_returns: pd.DataFrame,
                               window: int = 252) -> dict:
    """
    OLS regression of each asset return on factor returns.
    Returns betas and residuals for the most recent window.
    """
    aligned    = asset_returns.join(factor_returns, how="inner").dropna()
    asset_cols = asset_returns.columns.tolist()
    factor_cols = factor_returns.columns.tolist()

    recent = aligned.tail(window)
    X = recent[factor_cols].values
    betas = {}
    residuals = {}

    for col in asset_cols:
        y = recent[col].values
        reg = LinearRegression(fit_intercept=True).fit(X, y)
        betas[col]     = dict(zip(factor_cols, reg.coef_))
        residuals[col] = pd.Series(
            y - reg.predict(X), index=recent.index
        )

    return {
        "betas"    : pd.DataFrame(betas).T,       # assets x factors
        "residuals": pd.DataFrame(residuals),      # dates x assets
    }


# ─────────────────────────────────────────
# Risk Decomposition
# ─────────────────────────────────────────

def decompose_portfolio_risk(weights: pd.Series,
                              betas: pd.DataFrame,
                              factor_returns: pd.DataFrame,
                              residuals: pd.DataFrame,
                              window: int = 252) -> dict:
    """
    Decompose portfolio variance:
      Total Var = Systematic Var + Idiosyncratic Var

    Systematic Var  = w' B F B' w
    Idiosyncratic   = w' diag(sigma_e^2) w

    where:
      B = asset factor betas  (n_assets x n_factors)
      F = factor covariance   (n_factors x n_factors)
      sigma_e^2 = residual variances
    """
    w = weights.values
    B = betas.values                # (n_assets x n_factors)

    # Factor covariance (Ledoit-Wolf shrinkage)
    recent_factors = factor_returns.tail(window)
    lw  = LedoitWolf().fit(recent_factors.values)
    F   = lw.covariance_              # (n_factors x n_factors)

    # Idiosyncratic variances (annualised)
    resid_var = residuals.tail(window).var().values * 252

    # Systematic variance
    BFBt       = B @ F @ B.T * 252   # annualised
    port_sys   = float(w @ BFBt @ w)

    # Idiosyncratic variance
    port_idio  = float(w ** 2 @ resid_var)

    total      = port_sys + port_idio

    return {
        "total_variance"        : round(total, 6),
        "total_vol"             : round(total ** 0.5, 4),
        "systematic_variance"   : round(port_sys, 6),
        "systematic_vol"        : round(port_sys ** 0.5, 4),
        "idiosyncratic_variance": round(port_idio, 6),
        "idiosyncratic_vol"     : round(port_idio ** 0.5, 4),
        "systematic_pct"        : round(port_sys / total * 100, 1),
        "idiosyncratic_pct"     : round(port_idio / total * 100, 1),
        "factor_covariance"     : pd.DataFrame(
            F,
            index=recent_factors.columns,
            columns=recent_factors.columns
        ),
    }


# ─────────────────────────────────────────
# Marginal Risk Contributions
# ─────────────────────────────────────────

def marginal_risk_contribution(weights: pd.Series,
                                cov_matrix: pd.DataFrame) -> pd.Series:
    """
    Marginal risk contribution of each asset to portfolio vol.
    MRC_i = (cov_matrix @ w)_i / portfolio_vol
    """
    w        = weights.values
    cov      = cov_matrix.values
    port_var = w @ cov @ w
    port_vol = port_var ** 0.5
    mrc      = (cov @ w) / port_vol
    pct_rc   = w * mrc / port_vol   # percentage contribution

    return pd.DataFrame({
        "weight"          : weights.values,
        "marginal_rc"     : mrc,
        "pct_contribution": pct_rc / pct_rc.sum(),
    }, index=weights.index)