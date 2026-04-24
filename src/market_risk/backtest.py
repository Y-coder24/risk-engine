"""
src/market_risk/backtest.py
----------------------------
VaR model validation via statistical backtesting.

Tests implemented
-----------------
1. Kupiec POF (Proportion of Failures) Test
   - H0: actual violation rate == (1 - confidence)
   - Chi-squared LR statistic, 1 df

2. Christoffersen Independence Test
   - H0: violations are independently distributed (no clustering)
   - Chi-squared LR statistic, 1 df

3. Christoffersen Conditional Coverage (joint) Test
   - Combines POF + Independence
   - Chi-squared LR statistic, 2 df
"""

import numpy as np
import pandas as pd
from scipy import stats


def compute_violations(returns: pd.Series,
                       var_series: pd.Series) -> pd.Series:
    """
    Boolean Series: True where realised loss exceeds VaR estimate.
    VaR and returns must share the same index.
    """
    aligned = pd.concat([returns, var_series], axis=1).dropna()
    r, v    = aligned.iloc[:, 0], aligned.iloc[:, 1]
    return (r < -v).astype(int)   # 1 = violation, 0 = no violation


def kupiec_test(violations: pd.Series,
                confidence: float = 0.99) -> dict:
    """
    Kupiec (1995) Proportion of Failures test.

    Returns
    -------
    dict with:
      n_obs        : total observations
      n_violations : observed violations
      expected_rate: 1 - confidence
      actual_rate  : observed violation rate
      lr_stat      : likelihood ratio statistic
      p_value      : p-value (chi2, df=1)
      result       : 'PASS' if model not rejected at 5%
    """
    n   = len(violations)
    x   = violations.sum()
    p   = 1 - confidence      # expected violation rate
    p_hat = x / n             # observed violation rate

    if x == 0 or x == n:
        # Edge case: avoid log(0)
        return {"n_obs": n, "n_violations": int(x),
                "expected_rate": p, "actual_rate": p_hat,
                "lr_stat": np.nan, "p_value": np.nan,
                "result": "INCONCLUSIVE"}

    lr = -2 * (
        x * np.log(p / p_hat) + (n - x) * np.log((1 - p) / (1 - p_hat))
    )
    p_val  = 1 - stats.chi2.cdf(lr, df=1)
    result = "PASS" if p_val > 0.05 else "FAIL"

    return {
        "n_obs"         : n,
        "n_violations"  : int(x),
        "expected_rate" : p,
        "actual_rate"   : round(p_hat, 4),
        "lr_stat"       : round(lr, 4),
        "p_value"       : round(p_val, 4),
        "result"        : result,
    }


def christoffersen_test(violations: pd.Series,
                        confidence: float = 0.99) -> dict:
    """
    Christoffersen (1998) Conditional Coverage test.
    Combines unconditional coverage (Kupiec) + independence.

    Transition counts:
      n00: no-viol following no-viol
      n01: viol following no-viol
      n10: no-viol following viol
      n11: viol following viol

    Returns
    -------
    dict with POF, independence, and joint CC results.
    """
    v = violations.values
    n00 = ((v[:-1] == 0) & (v[1:] == 0)).sum()
    n01 = ((v[:-1] == 0) & (v[1:] == 1)).sum()
    n10 = ((v[:-1] == 1) & (v[1:] == 0)).sum()
    n11 = ((v[:-1] == 1) & (v[1:] == 1)).sum()

    n0  = n00 + n01
    n1  = n10 + n11

    # Transition probabilities
    pi01 = n01 / n0  if n0  > 0 else 0
    pi11 = n11 / n1  if n1  > 0 else 0
    pi   = (n01 + n11) / (n0 + n1)

    # Independence LR
    if pi == 0 or pi == 1 or pi01 == 0 or pi11 == 0:
        lr_ind = np.nan
    else:
        lr_ind = -2 * (
            (n00 + n10) * np.log(1 - pi)
            + (n01 + n11) * np.log(pi)
            - n00 * np.log(1 - pi01)
            - n01 * np.log(pi01 + 1e-10)
            - n10 * np.log(1 - pi11 + 1e-10)
            - n11 * np.log(pi11 + 1e-10)
        )

    p_ind = 1 - stats.chi2.cdf(lr_ind, df=1) if not np.isnan(lr_ind) else np.nan

    # Kupiec component
    kup   = kupiec_test(violations, confidence)
    lr_uc = kup["lr_stat"]

    # Joint conditional coverage
    lr_cc = (lr_uc + lr_ind) if not np.isnan(lr_ind) and not np.isnan(lr_uc) else np.nan
    p_cc  = 1 - stats.chi2.cdf(lr_cc, df=2) if not np.isnan(lr_cc) else np.nan

    return {
        "kupiec"          : kup,
        "independence": {
            "pi01"   : round(pi01, 4),
            "pi11"   : round(pi11, 4),
            "lr_stat": round(lr_ind, 4) if not np.isnan(lr_ind) else None,
            "p_value": round(p_ind, 4) if not np.isnan(p_ind) else None,
            "result" : "PASS" if (not np.isnan(p_ind) and p_ind > 0.05) else "FAIL",
        },
        "conditional_coverage": {
            "lr_stat": round(lr_cc, 4) if not np.isnan(lr_cc) else None,
            "p_value": round(p_cc, 4)  if not np.isnan(p_cc)  else None,
            "result" : "PASS" if (not np.isnan(p_cc) and p_cc > 0.05) else "FAIL",
        },
    }


def backtest_summary(returns: pd.Series,
                     var_series: pd.Series,
                     confidence: float = 0.99) -> dict:
    """
    Full backtest: compute violations + run both tests.
    """
    violations = compute_violations(returns, var_series)
    results = christoffersen_test(violations, confidence)
    results["violations_series"] = violations
    return results