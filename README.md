# 📊 Multi-Asset Risk Engine

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://y-coder24-risk-engine-dashboardapp-6ylpa8.streamlit.app/)

> End-to-end portfolio risk management system covering Market Risk, Credit Risk, Factor Decomposition, and Stress Testing — deployed as an interactive Streamlit dashboard.

---

## Overview

This project implements a production-style quantitative risk framework across four modules:

| Module | Methods |
|---|---|
| **Market Risk** | Historical / Parametric / Monte Carlo VaR, Expected Shortfall, Kupiec & Christoffersen Backtesting |
| **Credit Risk** | Merton Structural Model (PD), Logistic Regression PD, Credit VaR |
| **Factor Risk** | Barra-style multi-factor decomposition, Ledoit-Wolf covariance, Marginal Risk Contribution |
| **Stress Testing** | Historical scenarios (2008, COVID, 2022), Hypothetical shocks, Scenario P&L attribution |

---

## Key Results (SPY/QQQ/TLT/GLD/EEM portfolio, 2010–2024)

- **99% Historical VaR**: ~1.8% daily (well-calibrated, Kupiec p-value > 0.05)
- **Christoffersen Independence**: violations show no significant clustering
- **Factor Decomposition**: ~68% systematic / ~32% idiosyncratic risk
- **COVID-19 Stress** (Feb–Apr 2020): portfolio drawdown –22.4% vs SPY benchmark –33.9%
- **Merton PD** at 60% equity vol → PD rises to ~18% (nonlinear tail risk)

---

## Project Structure

```
risk-engine/
├── config/
│   └── portfolio.yaml          # Tickers, weights, scenario config
├── data/
│   └── fetch.py                # yfinance data loader + caching
├── src/
│   ├── market_risk/
│   │   ├── var_engine.py       # Historical, Parametric, Monte Carlo VaR + ES
│   │   └── backtest.py         # Kupiec POF + Christoffersen tests
│   ├── credit_risk/
│   │   └── pd_model.py         # Merton model + Logistic PD
│   ├── factor_risk/
│   │   └── factor_decomp.py    # Barra factor decomp + MRC
│   └── stress_test/
│       └── scenarios.py        # Historical + hypothetical stress tests
├── dashboard/
│   └── app.py                  # Streamlit dashboard (main entry point)
├── notebooks/
│   └── (exploratory analysis)
├── tests/
│   └── test_var.py
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/risk-engine.git
cd risk-engine

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Edit portfolio in config/portfolio.yaml

# 4. Launch dashboard
streamlit run dashboard/app.py
```

The dashboard will open at `http://localhost:8501`.

---

## Module Details

### Market Risk
Three VaR methodologies implemented:
- **Historical Simulation**: rolling 252-day window, non-parametric
- **Parametric**: EWMA volatility (λ=0.94 RiskMetrics), normal distribution assumption
- **Monte Carlo**: GBM simulation with 10,000 paths

Backtesting follows Basel framework:
- **Kupiec POF Test**: validates unconditional coverage (H₀: violation rate = 1–confidence)
- **Christoffersen Test**: validates independence (H₀: no violation clustering)
- **Conditional Coverage**: joint test (χ² with 2 df)

### Credit Risk
**Merton (1974)**: solves iteratively for asset value and asset volatility from equity market data via BSM. Distance-to-Default and PD = N(–d₂).

**Logistic PD**: reduced-form model using financial ratios (D/E, ROA, current ratio, interest coverage). Demonstrates ~0.80 ROC-AUC on synthetic data.

### Factor Risk Decomposition
Portfolio variance is decomposed as:
```
Total Var = w' B F B' w  +  w' diag(σ_e²) w
           [Systematic]     [Idiosyncratic]
```
where B = asset factor betas, F = Ledoit-Wolf factor covariance.

### Stress Testing
- **Historical**: replay actual returns during 2008 GFC, COVID-19 (Mar 2020), 2022 rate shock
- **Hypothetical**: apply instantaneous shocks (e.g. equity –30%, rates +200bps) to estimate scenario P&L

---

## Tech Stack

```
Python 3.11+
numpy · pandas · scipy · statsmodels
scikit-learn · arch (GARCH)
yfinance · plotly · streamlit
```

---

## Skills Demonstrated

- **Quantitative Finance**: VaR/ES computation, factor models, credit risk modelling
- **Statistical Testing**: Kupiec, Christoffersen, Ledoit-Wolf shrinkage
- **Python**: modular OOP design, caching, config-driven architecture
- **Visualisation**: interactive Plotly charts inside Streamlit
- **Risk Thinking**: end-to-end from data → model → validation → reporting

---

## Extending the Project

- Swap in real Barra factor returns for production-grade factor decomposition
- Add GARCH(1,1) or DCC-GARCH for time-varying covariance
- Connect Bloomberg/Refinitiv API for live data
- Add PDF report generation (`src/reporting/risk_report.py`)

---

## References

- Merton, R.C. (1974). *On the Pricing of Corporate Debt*. Journal of Finance.
- Kupiec, P. (1995). *Techniques for Verifying the Accuracy of Risk Measurement Models*. Journal of Derivatives.
- Christoffersen, P. (1998). *Evaluating Interval Forecasts*. International Economic Review.
- Ledoit, O. & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices*.