"""
src/credit_risk/pd_model.py
----------------------------
Two approaches to estimating Probability of Default (PD):

1. Merton Structural Model
   - Treats equity as a call option on firm assets
   - Uses Black-Scholes to back out asset value & volatility
   - PD = N(-d2)  where d2 is the BSM d2 term

2. Logistic Regression (Reduced Form)
   - Uses observable financial ratios as features
   - Predicts PD directly from accounting data
   - Includes synthetic data generator for demonstration
"""

import numpy as np
import pandas as pd
from scipy import stats, optimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report


# ─────────────────────────────────────────
# 1. Merton Structural Model
# ─────────────────────────────────────────

def merton_pd(equity_value: float,
              equity_vol: float,
              debt_face:  float,
              risk_free:  float = 0.05,
              maturity:   float = 1.0) -> dict:
    """
    Merton (1974) model: equity = call on assets.

    Iteratively solves for asset value (V_A) and asset vol (sigma_A)
    using the two BSM equations:
        E  = V_A * N(d1) - D * e^{-rT} * N(d2)
        sigma_E * E = sigma_A * V_A * N(d1)

    Parameters
    ----------
    equity_value : market cap (USD)
    equity_vol   : annualised equity return volatility
    debt_face    : book value of total debt
    risk_free    : risk-free rate
    maturity     : time horizon in years (default 1yr)

    Returns
    -------
    dict with asset_value, asset_vol, d1, d2, pd (probability of default)
    """
    E  = equity_value
    sE = equity_vol
    D  = debt_face
    r  = risk_free
    T  = maturity

    def equations(x):
        Va, sA = x
        if Va <= 0 or sA <= 0:
            return [1e6, 1e6]
        d1 = (np.log(Va / D) + (r + 0.5 * sA**2) * T) / (sA * np.sqrt(T))
        d2 = d1 - sA * np.sqrt(T)
        eq1 = Va * stats.norm.cdf(d1) - D * np.exp(-r * T) * stats.norm.cdf(d2) - E
        eq2 = stats.norm.cdf(d1) * sA * Va - sE * E
        return [eq1, eq2]

    # Initial guess: asset value ≈ equity + debt
    x0 = [E + D, sE * E / (E + D)]
    try:
        sol = optimize.fsolve(equations, x0, full_output=True)
        Va, sA = sol[0]
    except Exception:
        Va, sA = E + D, sE

    d1 = (np.log(Va / D) + (r + 0.5 * sA**2) * T) / (sA * np.sqrt(T))
    d2 = d1 - sA * np.sqrt(T)
    pd = stats.norm.cdf(-d2)   # risk-neutral PD

    # Distance to default
    dd = (np.log(Va / D) + (r - 0.5 * sA**2) * T) / (sA * np.sqrt(T))

    return {
        "asset_value"       : round(Va, 2),
        "asset_volatility"  : round(sA, 4),
        "d1"                : round(d1, 4),
        "d2"                : round(d2, 4),
        "distance_to_default": round(dd, 4),
        "probability_of_default": round(pd, 4),
    }


def merton_pd_series(equity_prices: pd.Series,
                     debt_face: float,
                     risk_free: float = 0.05,
                     vol_window: int = 63) -> pd.DataFrame:
    """
    Apply Merton model on a rolling basis to a time series of equity prices.
    equity_prices: daily market cap series
    debt_face    : assumed constant book debt
    """
    log_ret  = np.log(equity_prices / equity_prices.shift(1)).dropna()
    eq_vol   = log_ret.rolling(vol_window).std() * np.sqrt(252)

    results = []
    for date in eq_vol.dropna().index:
        E  = equity_prices.loc[date]
        sE = eq_vol.loc[date]
        r  = merton_pd(E, sE, debt_face, risk_free)
        r["date"] = date
        results.append(r)

    return pd.DataFrame(results).set_index("date")


# ─────────────────────────────────────────
# 2. Logistic Regression PD Model
# ─────────────────────────────────────────

def generate_synthetic_credit_data(n: int = 500,
                                   seed: int = 42) -> pd.DataFrame:
    """
    Generates synthetic corporate credit data for demonstration.
    Features are inspired by Altman Z-score and common risk ratios.
    """
    rng = np.random.default_rng(seed)

    debt_to_equity  = rng.lognormal(0.5, 0.8, n)
    roa             = rng.normal(0.05, 0.06, n)
    current_ratio   = rng.lognormal(0.3, 0.4, n)
    interest_cov    = rng.lognormal(1.0, 0.8, n)
    asset_turnover  = rng.uniform(0.3, 2.0, n)

    # Logit of default (calibrated weights)
    logit = (
        -2.5
        + 0.8 * debt_to_equity
        - 12  * roa
        - 0.4 * current_ratio
        - 0.3 * interest_cov
        + 0.2 * asset_turnover
        + rng.normal(0, 0.5, n)
    )
    prob_default = 1 / (1 + np.exp(-logit))
    default      = (rng.uniform(size=n) < prob_default).astype(int)

    return pd.DataFrame({
        "debt_to_equity" : debt_to_equity,
        "roa"            : roa,
        "current_ratio"  : current_ratio,
        "interest_coverage": interest_cov,
        "asset_turnover" : asset_turnover,
        "default"        : default,
    })


class LogisticPDModel:
    """
    Logistic regression model for PD estimation.
    Wraps sklearn with standardisation and evaluation metrics.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.model  = LogisticRegression(max_iter=1000, random_state=42)
        self.features = None
        self.is_fitted = False

    def fit(self, df: pd.DataFrame, target: str = "default") -> dict:
        self.features = [c for c in df.columns if c != target]
        X = df[self.features].values
        y = df[target].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s  = self.scaler.transform(X_test)

        self.model.fit(X_train_s, y_train)
        self.is_fitted = True

        y_pred_prob = self.model.predict_proba(X_test_s)[:, 1]
        y_pred      = self.model.predict(X_test_s)
        auc         = roc_auc_score(y_test, y_pred_prob)

        coef_df = pd.DataFrame({
            "feature"    : self.features,
            "coefficient": self.model.coef_[0],
        }).sort_values("coefficient", key=abs, ascending=False)

        return {
            "auc"         : round(auc, 4),
            "coefficients": coef_df,
            "report"      : classification_report(y_test, y_pred),
        }

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        assert self.is_fitted, "Model not fitted yet."
        Xs = self.scaler.transform(X[self.features].values)
        return self.model.predict_proba(Xs)[:, 1]