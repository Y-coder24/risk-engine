"""
dashboard/app.py
-----------------
Multi-Asset Risk Engine — Interactive Dashboard
Run with: streamlit run dashboard/app.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

from data.fetch import load_all, get_portfolio_returns
from src.market_risk.var_engine import (
    historical_var, historical_es,
    parametric_var, parametric_es,
    monte_carlo_var, var_summary,
)
from src.market_risk.backtest import backtest_summary, compute_violations
from src.credit_risk.pd_model import (
    merton_pd, generate_synthetic_credit_data, LogisticPDModel
)
from src.factor_risk.factor_decomp import (
    build_factor_returns, estimate_factor_exposures,
    decompose_portfolio_risk, marginal_risk_contribution
)
from src.stress_test.scenarios import (
    run_historical_scenarios, run_hypothetical_scenarios,
    scenario_summary_table
)

# ─────────────────────────────────────────
# Page config & theme
# ─────────────────────────────────────────

st.set_page_config(
    page_title="Risk Engine",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #0f1117;
    color: #f0f4f8;
}
.stApp { background-color: #0f1117; }

/* ── Headings ── */
h1, h2, h3 {
    font-family: 'IBM Plex Mono', monospace;
    color: #ffffff;
    letter-spacing: -0.5px;
}
h1 { font-size: 2rem; border-bottom: 2px solid #00d4ff; padding-bottom: 0.5rem; }
h2 { color: #e2e8f0; }
h3 { color: #cbd5e1; }

/* ── Streamlit native text ── */
p, span, div, label { color: #e2e8f0; }

/* ── Tabs ── */
[data-baseweb="tab-list"] {
    background-color: #1a1f2e;
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
}
[data-baseweb="tab"] {
    color: #94a3b8 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    border-radius: 6px !important;
    padding: 8px 16px !important;
}
[aria-selected="true"][data-baseweb="tab"] {
    background-color: #00d4ff !important;
    color: #0f1117 !important;
    font-weight: 700 !important;
}
[data-baseweb="tab"]:hover {
    color: #ffffff !important;
    background-color: #2d3748 !important;
}

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg, #1a1f2e 0%, #252d3d 100%);
    border: 1px solid #2d3f5e;
    border-left: 3px solid #00d4ff;
    border-radius: 8px;
    padding: 1rem 1.25rem;
    margin: 0.25rem 0;
}
.metric-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 4px;
}
.metric-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.6rem;
    font-weight: 600;
    color: #ffffff;
}
.metric-value.red   { color: #ff6b6b; }
.metric-value.green { color: #51cf66; }
.metric-value.blue  { color: #00d4ff; }

/* ── Badges ── */
.pass-badge { background: #0d2e1a; color: #51cf66; padding: 3px 10px;
              border-radius: 4px; font-family: 'IBM Plex Mono', monospace;
              font-size: 0.75rem; border: 1px solid #51cf66; font-weight: 600; }
.fail-badge { background: #2e0d0d; color: #ff6b6b; padding: 3px 10px;
              border-radius: 4px; font-family: 'IBM Plex Mono', monospace;
              font-size: 0.75rem; border: 1px solid #ff6b6b; font-weight: 600; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #131720;
    border-right: 1px solid #2d3f5e;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] h2 { color: #00d4ff !important; }

/* ── Inputs ── */
div[data-testid="stSelectbox"] > div,
div[data-testid="stMultiSelect"] > div {
    background-color: #1a1f2e;
    border: 1px solid #2d3f5e;
    border-radius: 6px;
    color: #f0f4f8;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border: 1px solid #2d3f5e; border-radius: 8px; }

/* ── Caption / small text ── */
.stCaption, small { color: #94a3b8 !important; }

/* ── Divider ── */
hr { border-color: #2d3f5e; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(26,31,46,0.8)",
    font=dict(family="IBM Plex Mono", color="#e2e8f0", size=11),
    title_font=dict(family="IBM Plex Mono", color="#ffffff", size=14),
    xaxis=dict(gridcolor="#2d3f5e", zerolinecolor="#2d3f5e",
               tickfont=dict(color="#cbd5e1"), title_font=dict(color="#e2e8f0")),
    yaxis=dict(gridcolor="#2d3f5e", zerolinecolor="#2d3f5e",
               tickfont=dict(color="#cbd5e1"), title_font=dict(color="#e2e8f0")),
    legend=dict(font=dict(color="#e2e8f0"), bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=40, r=20, t=48, b=40),
)

def metric_card(label, value, color=""):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value {color}">{value}</div>
    </div>""", unsafe_allow_html=True)

def badge(result):
    cls = "pass-badge" if result == "PASS" else "fail-badge"
    return f'<span class="{cls}">{result}</span>'


# ─────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────

st.sidebar.markdown("## ⚙️ Configuration")
confidence = st.sidebar.selectbox("VaR Confidence Level", [0.99, 0.95], index=0,
                                   format_func=lambda x: f"{x:.0%}")
var_window = st.sidebar.slider("Historical Window (days)", 126, 504, 252, 63)
portfolio_value = st.sidebar.number_input("Portfolio NAV ($)", value=1_000_000,
                                           step=100_000, format="%d")
show_mc = st.sidebar.checkbox("Show Monte Carlo VaR (slow)", value=False)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📁 Data")
use_cache = st.sidebar.checkbox("Use cached data", value=True)


# ─────────────────────────────────────────
# Load data
# ─────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def load_data(cache):
    return load_all()

with st.spinner("Loading market data..."):
    try:
        cfg, prices, returns, port_returns = load_data(use_cache)
        tickers = cfg["portfolio"]["tickers"]
        weights_list = cfg["portfolio"]["weights"]
        weights = pd.Series(weights_list, index=tickers)
        DATA_OK = True
    except Exception as e:
        st.error(f"Data load failed: {e}")
        DATA_OK = False

if not DATA_OK:
    st.stop()


# ─────────────────────────────────────────
# Header
# ─────────────────────────────────────────

st.markdown("# 📊 Multi-Asset Risk Engine")
st.markdown(f"*Portfolio: {' · '.join(tickers)} &nbsp;|&nbsp; NAV: ${portfolio_value:,.0f} &nbsp;|&nbsp; Data: {prices.index[0].date()} → {prices.index[-1].date()}*")
st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "📉 Market Risk",
    "💳 Credit Risk",
    "🔬 Factor Decomp",
    "🌪️ Stress Testing",
])


# ═══════════════════════════════════════════
# TAB 1 — MARKET RISK
# ═══════════════════════════════════════════

with tab1:
    st.markdown("## Market Risk — VaR & Expected Shortfall")

    # Compute
    hist_var_s  = historical_var(port_returns, confidence, var_window)
    hist_es_s   = historical_es(port_returns, confidence, var_window)
    para_var_s  = parametric_var(port_returns, confidence)
    para_es_s   = parametric_es(port_returns, confidence)

    summary = var_summary(port_returns, confidence, var_window,
                           portfolio_value=portfolio_value)

    # KPI row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Historical VaR",
                    f"${summary['historical_var_usd']:,.0f}", "red")
        st.caption(f"{summary['historical_var_pct']:.2%} of NAV")
    with col2:
        metric_card("Historical ES (CVaR)",
                    f"${summary['historical_es_usd']:,.0f}", "red")
        st.caption(f"{summary['historical_es_pct']:.2%} of NAV")
    with col3:
        metric_card("Parametric VaR",
                    f"${summary['parametric_var_usd']:,.0f}", "blue")
        st.caption(f"{summary['parametric_var_pct']:.2%} of NAV")
    with col4:
        metric_card("Parametric ES",
                    f"${summary['parametric_es_usd']:,.0f}", "blue")
        st.caption(f"{summary['parametric_es_pct']:.2%} of NAV")

    st.markdown("---")

    # Chart: returns + VaR bands
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=port_returns.index, y=port_returns * 100,
        mode="lines", name="Daily Return (%)",
        line=dict(color="#38bdf8", width=0.8),
        fill="tozeroy", fillcolor="rgba(56,189,248,0.07)",
    ))
    fig.add_trace(go.Scatter(
        x=hist_var_s.index, y=-hist_var_s * 100,
        mode="lines", name=f"Hist VaR {confidence:.0%}",
        line=dict(color="#f87171", width=1.5, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=para_var_s.index, y=-para_var_s * 100,
        mode="lines", name=f"Para VaR {confidence:.0%}",
        line=dict(color="#fb923c", width=1.5, dash="dash"),
    ))

    if show_mc:
        with st.spinner("Running Monte Carlo simulations..."):
            mc_var_s = monte_carlo_var(port_returns, confidence,
                                       n_sims=cfg["risk_params"]["mc_simulations"])
        fig.add_trace(go.Scatter(
            x=mc_var_s.index, y=-mc_var_s * 100,
            mode="lines", name=f"MC VaR {confidence:.0%}",
            line=dict(color="#c084fc", width=1.5, dash="longdash"),
        ))

    fig.update_layout(
        title="Portfolio Daily Returns vs VaR Bands",
        yaxis_title="Return (%)",
        **{k: v for k, v in PLOTLY_LAYOUT.items() if k != "legend"},
        legend=dict(bgcolor="rgba(0,0,0,0)", x=0.01, y=0.99, font=dict(color="#e2e8f0")),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Backtesting ──
    st.markdown("### 🔬 VaR Backtesting")
    bt = backtest_summary(port_returns, hist_var_s, confidence)
    kup = bt["kupiec"]
    ind = bt["independence"]
    cc  = bt["conditional_coverage"]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Kupiec POF Test**")
        st.markdown(f"Violations: **{kup['n_violations']}** / {kup['n_obs']}")
        st.markdown(f"Expected rate: {kup['expected_rate']:.1%} | Actual: {kup['actual_rate']:.2%}")
        st.markdown(f"LR stat: {kup['lr_stat']} | p-value: {kup['p_value']}")
        st.markdown(badge(kup['result']), unsafe_allow_html=True)
    with c2:
        st.markdown("**Independence Test**")
        st.markdown(f"π₀₁ (viol|no-viol): {ind['pi01']}")
        st.markdown(f"π₁₁ (viol|viol): {ind['pi11']}")
        st.markdown(f"LR stat: {ind['lr_stat']} | p-value: {ind['p_value']}")
        st.markdown(badge(ind['result']), unsafe_allow_html=True)
    with c3:
        st.markdown("**Conditional Coverage (Joint)**")
        st.markdown("Combines POF + Independence")
        st.markdown(f"LR stat: {cc['lr_stat']} | p-value: {cc['p_value']}")
        st.markdown(badge(cc['result']), unsafe_allow_html=True)

    # Violation timeline
    viol = bt["violations_series"]
    viol_dates = viol[viol == 1].index
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=port_returns.index, y=port_returns * 100,
        mode="lines", name="Daily Return",
        line=dict(color="#38bdf8", width=0.7),
    ))
    fig2.add_trace(go.Scatter(
        x=hist_var_s.index, y=-hist_var_s * 100,
        mode="lines", name="VaR Threshold",
        line=dict(color="#f87171", width=1.2, dash="dot"),
    ))
    fig2.add_trace(go.Scatter(
        x=viol_dates,
        y=port_returns.loc[viol_dates] * 100,
        mode="markers", name="VaR Violation",
        marker=dict(color="#fbbf24", size=6, symbol="x"),
    ))
    fig2.update_layout(title="VaR Violations Timeline",
                       yaxis_title="Return (%)", **PLOTLY_LAYOUT)
    st.plotly_chart(fig2, use_container_width=True)


# ═══════════════════════════════════════════
# TAB 2 — CREDIT RISK
# ═══════════════════════════════════════════

with tab2:
    st.markdown("## Credit Risk — Merton Model & Logistic PD")

    c1, c2 = st.columns(2)

    # ── Merton ──
    with c1:
        st.markdown("### Merton Structural Model")
        st.caption("Estimates PD by treating equity as a call option on firm assets.")

        eq_val  = st.number_input("Equity Market Cap ($M)", value=500.0, step=50.0)
        eq_vol  = st.slider("Equity Volatility (annualised)", 0.10, 0.80, 0.30, 0.01)
        debt    = st.number_input("Book Debt ($M)", value=300.0, step=50.0)
        rf      = st.slider("Risk-Free Rate", 0.01, 0.10, 0.05, 0.005,
                            format="%.3f")
        T       = st.selectbox("Time Horizon (yrs)", [0.5, 1.0, 2.0, 3.0], index=1)

        if st.button("Run Merton Model", type="primary"):
            res = merton_pd(eq_val * 1e6, eq_vol, debt * 1e6, rf, T)
            st.markdown("---")
            m1, m2 = st.columns(2)
            with m1:
                metric_card("Asset Value", f"${res['asset_value']/1e6:.1f}M")
                metric_card("Asset Volatility", f"{res['asset_volatility']:.1%}")
                metric_card("Distance to Default", f"{res['distance_to_default']:.2f}σ", "blue")
            with m2:
                metric_card("d₁", f"{res['d1']:.4f}")
                metric_card("d₂", f"{res['d2']:.4f}")
                pd_color = "red" if res['probability_of_default'] > 0.10 else "green"
                metric_card("Probability of Default",
                            f"{res['probability_of_default']:.2%}", pd_color)

            # PD sensitivity to equity vol
            vols = np.linspace(0.05, 0.80, 50)
            pds  = [merton_pd(eq_val*1e6, v, debt*1e6, rf, T)["probability_of_default"]
                    for v in vols]
            fig_m = go.Figure()
            fig_m.add_trace(go.Scatter(
                x=vols * 100, y=[p * 100 for p in pds],
                mode="lines", line=dict(color="#38bdf8", width=2),
                fill="tozeroy", fillcolor="rgba(56,189,248,0.1)",
            ))
            fig_m.add_vline(x=eq_vol * 100,
                            line=dict(color="#f87171", dash="dash"),
                            annotation_text=f"Current: {eq_vol:.0%}")
            fig_m.update_layout(
                title="PD Sensitivity to Equity Volatility",
                xaxis_title="Equity Vol (%)", yaxis_title="PD (%)",
                **PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig_m, use_container_width=True)

    # ── Logistic PD ──
    with c2:
        st.markdown("### Logistic Regression PD Model")
        st.caption("Reduced-form model using financial ratios to predict default.")

        if st.button("Train Model on Synthetic Data", type="primary"):
            with st.spinner("Training..."):
                df      = generate_synthetic_credit_data(n=800)
                lm      = LogisticPDModel()
                metrics = lm.fit(df)

            col_a, col_b = st.columns(2)
            with col_a:
                metric_card("ROC-AUC", f"{metrics['auc']:.4f}", "green")
            with col_b:
                default_rate = df["default"].mean()
                metric_card("Default Rate (sample)", f"{default_rate:.1%}")

            st.markdown("**Feature Coefficients**")
            coef = metrics["coefficients"]
            fig_c = go.Figure(go.Bar(
                x=coef["coefficient"],
                y=coef["feature"],
                orientation="h",
                marker=dict(
                    color=["#f87171" if c < 0 else "#34d399"
                           for c in coef["coefficient"]]
                ),
            ))
            fig_c.update_layout(
                title="Logistic Model Coefficients",
                xaxis_title="Coefficient",
                **PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig_c, use_container_width=True)

            # PD distribution
            preds = lm.predict_pd(df[lm.features])
            fig_d = go.Figure()
            fig_d.add_trace(go.Histogram(
                x=preds[df["default"] == 0],
                name="Non-Default", nbinsx=40,
                marker_color="rgba(56,189,248,0.7)",
            ))
            fig_d.add_trace(go.Histogram(
                x=preds[df["default"] == 1],
                name="Default", nbinsx=40,
                marker_color="rgba(248,113,113,0.7)",
            ))
            fig_d.update_layout(
                title="PD Distribution by Outcome",
                barmode="overlay",
                xaxis_title="Predicted PD",
                **PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig_d, use_container_width=True)


# ═══════════════════════════════════════════
# TAB 3 — FACTOR DECOMPOSITION
# ═══════════════════════════════════════════

with tab3:
    st.markdown("## Factor Risk Decomposition")
    st.caption("Barra-style decomposition of portfolio variance into systematic and idiosyncratic components.")

    with st.spinner("Running factor analysis..."):
        factor_ret = build_factor_returns(returns)
        exposures  = estimate_factor_exposures(returns, factor_ret)
        betas      = exposures["betas"]
        residuals  = exposures["residuals"]
        decomp     = decompose_portfolio_risk(weights, betas, factor_ret, residuals)

    # Summary KPIs
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Total Portfolio Vol",
                    f"{decomp['total_vol']:.2%}", "blue")
    with c2:
        metric_card(f"Systematic ({decomp['systematic_pct']}%)",
                    f"{decomp['systematic_vol']:.2%}", "red")
    with c3:
        metric_card(f"Idiosyncratic ({decomp['idiosyncratic_pct']}%)",
                    f"{decomp['idiosyncratic_vol']:.2%}", "green")

    # Pie chart
    fig_pie = go.Figure(go.Pie(
        labels=["Systematic Risk", "Idiosyncratic Risk"],
        values=[decomp["systematic_variance"], decomp["idiosyncratic_variance"]],
        hole=0.55,
        marker=dict(colors=["#f87171", "#34d399"],
                    line=dict(color="#0a0e1a", width=2)),
        textinfo="label+percent",
        textfont=dict(family="IBM Plex Mono", size=12),
    ))
    fig_pie.update_layout(
        title="Portfolio Variance Decomposition",
        **PLOTLY_LAYOUT,
        showlegend=False,
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    # Factor betas heatmap
    st.markdown("### Asset Factor Exposures (β)")
    fig_hm = go.Figure(go.Heatmap(
        z=betas.values,
        x=betas.columns.tolist(),
        y=betas.index.tolist(),
        colorscale="RdBu",
        zmid=0,
        text=betas.round(3).values,
        texttemplate="%{text}",
        textfont=dict(size=11, family="IBM Plex Mono"),
        colorbar=dict(title="β"),
    ))
    fig_hm.update_layout(
        title="Factor Beta Matrix",
        **{k: v for k, v in PLOTLY_LAYOUT.items() if k != "yaxis"},
        yaxis=dict(gridcolor="#1e3a5f", autorange="reversed"),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    # Marginal risk contribution
    st.markdown("### Marginal Risk Contribution by Asset")
    lw_cov = pd.DataFrame(
        decomp["factor_covariance"].values @
        betas.T.values,
    )  # simplified; use full asset cov for MRC
    asset_cov = returns.tail(252).cov() * 252
    mrc = marginal_risk_contribution(weights, asset_cov)

    fig_mrc = go.Figure(go.Bar(
        x=mrc.index,
        y=mrc["pct_contribution"] * 100,
        marker=dict(
            color=mrc["pct_contribution"] * 100,
            colorscale="Blues",
            showscale=False,
        ),
        text=[f"{v:.1f}%" for v in mrc["pct_contribution"] * 100],
        textposition="outside",
    ))
    fig_mrc.update_layout(
        title="% Risk Contribution by Asset",
        yaxis_title="% of Total Vol",
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig_mrc, use_container_width=True)


# ═══════════════════════════════════════════
# TAB 4 — STRESS TESTING
# ═══════════════════════════════════════════

with tab4:
    st.markdown("## Stress Testing")

    hist_scenarios = cfg.get("stress_scenarios", [])
    hypo_scenarios = cfg.get("hypothetical_scenarios", [])

    with st.spinner("Running stress scenarios..."):
        hist_results = run_historical_scenarios(
            returns, weights, hist_scenarios, portfolio_value
        )
        hypo_results = run_hypothetical_scenarios(
            weights, hypo_scenarios, portfolio_value
        )

    summary_df = scenario_summary_table(hist_results, hypo_results)
    st.dataframe(
        summary_df.style.applymap(
            lambda v: "color: #f87171" if "-" in str(v) and "$" in str(v) else "",
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Bar chart: P&L across scenarios (filter out any error results)
    valid_hist = [r for r in hist_results if "error" not in r]
    valid_hypo = [r for r in hypo_results if "error" not in r]
    all_names  = [r["scenario"] for r in valid_hist + valid_hypo]
    all_rets   = (
        [r["period_return"]    for r in valid_hist] +
        [r["portfolio_return"] for r in valid_hypo]
    )
    colors = ["#f87171" if r < 0 else "#34d399" for r in all_rets]

    fig_bar = go.Figure(go.Bar(
        x=all_names, y=[r * 100 for r in all_rets],
        marker_color=colors,
        text=[f"{r:.1%}" for r in all_rets],
        textposition="outside",
    ))
    fig_bar.add_hline(y=0, line=dict(color="#475569", width=1))
    fig_bar.update_layout(
        title="Scenario Portfolio Returns",
        yaxis_title="Return (%)",
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # Detailed drilldown for historical scenarios
    st.markdown("### Historical Scenario Drilldown")
    valid_hist_sel = [r["scenario"] for r in hist_results if "error" not in r]
    if not valid_hist_sel:
        st.warning("No valid historical scenarios — check that data covers the scenario dates in config/portfolio.yaml.")
    else:
        sel = st.selectbox("Select scenario", valid_hist_sel)
        sel_r = next(r for r in hist_results if r.get("scenario") == sel and "error" not in r)

        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(
            x=sel_r["cumulative_ret"].index,
            y=sel_r["cumulative_ret"] * 100,
            mode="lines", fill="tozeroy",
            line=dict(color="#38bdf8", width=2),
            fillcolor="rgba(56,189,248,0.1)",
            name="Cumulative Return",
        ))
        fig_cum.update_layout(
            title=f"Cumulative Return — {sel}",
            yaxis_title="Cumulative Return (%)",
            **PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig_cum, use_container_width=True)

        # Asset breakdown
        asset_ret_df = pd.Series(sel_r["asset_returns"]).sort_values()
        fig_ab = go.Figure(go.Bar(
            y=asset_ret_df.index,
            x=asset_ret_df.values * 100,
            orientation="h",
            marker_color=["#f87171" if v < 0 else "#34d399"
                          for v in asset_ret_df.values],
            text=[f"{v:.1%}" for v in asset_ret_df.values],
            textposition="outside",
        ))
        fig_ab.update_layout(
            title="Asset Returns in Scenario",
            xaxis_title="Return (%)",
            **PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig_ab, use_container_width=True)