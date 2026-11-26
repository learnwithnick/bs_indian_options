"""THE BLACK-SCHOLES OPTION PRICING MODEL IN THE INDIAN EQUITY INDEX MARKET.

A research-oriented Streamlit application: a mathematically correct
dividend-adjusted Black-Scholes engine, an experimental machine-learning pricing
module (Random Forest + Gradient Boosting), comparative error metrics, interactive
sensitivity analysis, and an academic write-up.

Run with:  streamlit run app.py

Data integrity: this app never fabricates real NSE prices. Supply real data via
CSV upload; the bundled sample is clearly labelled SYNTHETIC demonstration data.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import streamlit as st

from src import pricing, data_loader, ml_models, metrics, sensitivity, viz, content

# ---------------------------------------------------------------------------
# Page config + global dark-terminal styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Black-Scholes | Indian Index Options",
    page_icon="chart",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background-color: #0b0f1a; color: #d7e0f0; }
      section[data-testid="stSidebar"] { background-color: #121826; }
      .metric-card {
        background: #121826; border: 1px solid #1f2a3d; border-radius: 10px;
        padding: 14px 16px; }
      h1, h2, h3, h4 { color: #eaf1ff !important; }
      .pos { color: #26d07c; font-weight: 600; }
      .neg { color: #ff5c6c; font-weight: 600; }
      .tag { display:inline-block; padding:2px 8px; border-radius:6px;
             font-size:0.75rem; font-weight:600; }
      .tag-syn { background:#3a2a00; color:#ffb02e; border:1px solid #ffb02e55; }
      .tag-mkt { background:#06281b; color:#26d07c; border:1px solid #26d07c55; }
      .stDataFrame { background-color: #121826; }
      div[data-testid="stMetricValue"] { color: #eaf1ff; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------
def _get_dataset() -> pd.DataFrame | None:
    return st.session_state.get("dataset")


def _set_dataset(df: pd.DataFrame, source_label: str) -> None:
    st.session_state["dataset"] = df
    st.session_state["dataset_label"] = source_label


def _source_badge() -> str:
    df = _get_dataset()
    if df is None:
        return ""
    if "data_source" in df.columns and (df["data_source"] == "synthetic").any():
        return '<span class="tag tag-syn">SYNTHETIC DEMO DATA</span>'
    return '<span class="tag tag-mkt">MARKET / UPLOADED DATA</span>'


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("BSM - Indian Index Options")
st.sidebar.caption("Research analytics terminal")
PAGES = [
    "Overview",
    "Black-Scholes Calculator",
    "Indian Index Data",
    "Machine Learning Models",
    "Model Comparison",
    "Sensitivity Analysis",
    "Research Findings",
]
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
st.sidebar.markdown("---")
if _get_dataset() is not None:
    st.sidebar.markdown(_source_badge(), unsafe_allow_html=True)
    st.sidebar.caption(f"{len(_get_dataset())} rows loaded "
                       f"({st.session_state.get('dataset_label','')})")
else:
    st.sidebar.info("No dataset loaded. Go to **Indian Index Data** to upload a "
                    "CSV or generate synthetic demo data.")
st.sidebar.markdown("---")
st.sidebar.caption(content.DISCLAIMER)


# ===========================================================================
# PAGE 1 — OVERVIEW
# ===========================================================================
def page_overview():
    st.title("Black-Scholes Option Pricing in the Indian Equity Index Market")
    st.markdown(
        "A research platform comparing the **closed-form Black-Scholes-Merton** "
        "model against **machine-learning** pricing on NIFTY 50 / BANK NIFTY "
        "options, with full error analysis by moneyness and maturity."
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><b>Pricing engine</b><br>'
                    'Dividend-adjusted BSM<br>Calls, Puts, Greeks</div>',
                    unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><b>ML module</b><br>'
                    'Random Forest +<br>Gradient Boosting</div>',
                    unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><b>Metrics</b><br>'
                    'MAE / RMSE / MAPE<br>by moneyness</div>',
                    unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-card"><b>Data integrity</b><br>'
                    'No fabricated NSE prices<br>Synthetic clearly tagged</div>',
                    unsafe_allow_html=True)

    st.markdown("### How to use")
    st.markdown(
        "1. **Indian Index Data** - upload a real options CSV, or generate "
        "labelled synthetic demo data to explore the app.\n"
        "2. **Black-Scholes Calculator** - price any single contract and see the "
        "Greeks and formulas.\n"
        "3. **Machine Learning Models** - train RF + Gradient Boosting with a "
        "chronological, leakage-free split.\n"
        "4. **Model Comparison** - compare Market vs BSM vs ML with error metrics "
        "and charts.\n"
        "5. **Sensitivity Analysis** - see how price moves with volatility, time, "
        "spot and strike.\n"
        "6. **Research Findings** - the full academic write-up for your paper."
    )
    st.info("Tip: the required CSV columns are shown on the **Indian Index Data** "
            "page, and a ready-made synthetic sample ships in `data/`.")


# ===========================================================================
# PAGE 2 — BLACK-SCHOLES CALCULATOR
# ===========================================================================
def page_calculator():
    st.title("Black-Scholes Calculator")
    st.caption("Dividend-adjusted European option pricing with Greeks.")

    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("Inputs")
        underlying = st.selectbox("Underlying", ["NIFTY 50", "BANK NIFTY", "Custom"])
        default_spot = 24000.0 if underlying == "NIFTY 50" else (
            51000.0 if underlying == "BANK NIFTY" else 1000.0)
        S = st.number_input("Spot / index level (S)", min_value=0.01,
                            value=float(default_spot), step=50.0)
        K = st.number_input("Strike price (K)", min_value=0.01,
                            value=float(round(default_spot / 50) * 50), step=50.0)
        dte = st.number_input("Days to expiry", min_value=0, value=7, step=1)
        T = dte / 365.0
        r = st.number_input("Risk-free rate r (decimal)", value=0.0665,
                            step=0.0005, format="%.4f")
        q = st.number_input("Dividend yield q (decimal)", value=0.0130,
                            step=0.0005, format="%.4f")
        sigma = st.number_input("Volatility sigma (decimal)", min_value=0.0001,
                               value=0.16, step=0.01, format="%.4f")

    with right:
        st.subheader("Outputs")
        try:
            call = pricing.call_price(S, K, T, r, sigma, q)
            put = pricing.put_price(S, K, T, r, sigma, q)
            d1, d2 = pricing.d1_d2(S, K, T, r, sigma, q)
            gc = pricing.greeks("call", S, K, T, r, sigma, q)
            gp = pricing.greeks("put", S, K, T, r, sigma, q)
            parity = pricing.parity_gap(call, put, S, K, T, r, q)

            m1, m2 = st.columns(2)
            m1.metric("Call price", f"{call:,.2f}")
            m2.metric("Put price", f"{put:,.2f}")

            st.markdown(f"**d1** = `{d1:.4f}`  **d2** = `{d2:.4f}`")
            st.markdown(f"Put-call parity residual = `{parity:,.4f}` "
                        "(should be ~0)")

            st.markdown("#### Greeks")
            gdf = pd.DataFrame({
                "Greek": ["Delta", "Gamma", "Vega (per 1.00 vol)",
                          "Theta (per year)", "Rho (per 1.00 r)"],
                "Call": [gc.delta, gc.gamma, gc.vega, gc.theta, gc.rho],
                "Put": [gp.delta, gp.gamma, gp.vega, gp.theta, gp.rho],
            })
            st.dataframe(gdf, hide_index=True, use_container_width=True)
            st.caption("Vega is per 1.00 (100 vol points) change in sigma; divide "
                       "by 100 for a 1-point move. Theta is per year; divide by "
                       "365 for per-day.")
        except ValueError as exc:
            st.error(f"Invalid input: {exc}")

    st.markdown("---")
    with st.expander("Formulas used"):
        st.latex(r"d_1 = \frac{\ln(S/K) + (r - q + \tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}}")
        st.latex(r"d_2 = d_1 - \sigma\sqrt{T}")
        st.latex(r"C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2)")
        st.latex(r"P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)")
        st.caption("N(.) is the standard normal CDF. Dividend-adjusted (Merton) form.")


# ===========================================================================
# PAGE 3 — INDIAN INDEX DATA
# ===========================================================================
def page_data():
    st.title("Indian Index Data")
    st.caption("Load real option data (CSV) or generate labelled synthetic demo data.")

    st.markdown("#### Required CSV schema")
    st.code(", ".join(data_loader.REQUIRED_COLUMNS) +
            "\n(optional: " + ", ".join(data_loader.OPTIONAL_COLUMNS) + ")",
            language="text")
    st.caption("`date` and `expiry` as YYYY-MM-DD; `option_type` as call/put; "
               "`market_price` is the observed premium. Time to expiry is derived.")

    tab_upload, tab_synth, tab_live = st.tabs(
        ["Upload CSV (real data)", "Generate synthetic demo", "Live spot (optional)"])

    with tab_upload:
        up = st.file_uploader("Upload options CSV", type=["csv"])
        if up is not None:
            try:
                raw = pd.read_csv(up)
                res = data_loader.validate_and_normalise(raw)
                for m in res.messages:
                    st.write("- " + m)
                if res.ok:
                    _set_dataset(res.df, "uploaded CSV")
                    st.success(f"Loaded {len(res.df)} rows.")
                    st.dataframe(res.df.head(20), use_container_width=True)
                else:
                    st.error("Could not load this file; fix the issues above.")
            except Exception as exc:
                st.error(f"Failed to read CSV: {exc}")

    with tab_synth:
        st.warning("Synthetic data is for demonstration/testing ONLY. It is not "
                   "real NSE data; its metrics do not represent real-market accuracy.")
        c1, c2, c3 = st.columns(3)
        with c1:
            u = st.selectbox("Underlying", ["NIFTY 50", "BANK NIFTY"], key="syn_u")
            spot = st.number_input("Start spot", value=24000.0 if u == "NIFTY 50"
                                   else 51000.0, step=100.0)
        with c2:
            n_days = st.slider("Trading days", 20, 120, 60)
            base_vol = st.slider("Base volatility", 0.08, 0.40, 0.16, 0.01)
        with c3:
            smile = st.slider("Smile strength", 0.0, 0.6, 0.25, 0.05)
            noise = st.slider("Price noise", 0.0, 0.08, 0.03, 0.01)
        if st.button("Generate synthetic dataset", type="primary"):
            df = data_loader.generate_synthetic_options(
                underlying=u, spot=spot, n_days=n_days, base_vol=base_vol,
                smile_strength=smile, noise_pct=noise)
            res = data_loader.validate_and_normalise(df)
            _set_dataset(res.df, "synthetic demo")
            st.success(f"Generated {len(res.df)} synthetic rows.")
            st.dataframe(res.df.head(20), use_container_width=True)
            st.download_button("Download this synthetic CSV",
                               df.to_csv(index=False).encode(),
                               file_name="synthetic_options_demo.csv")

    with tab_live:
        st.caption("Optional real fetch of the index spot and 3-month realised "
                   "volatility via yfinance. Requires internet + the yfinance "
                   "package; if unavailable it says so rather than inventing data.")
        u2 = st.selectbox("Index", ["NIFTY 50", "BANK NIFTY"], key="live_u")
        if st.button("Fetch live spot"):
            spot, rv, msg = data_loader.fetch_live_spot(u2)
            st.write(msg)
            if spot is not None:
                cc1, cc2 = st.columns(2)
                cc1.metric("Live spot", f"{spot:,.2f}")
                cc2.metric("Realised vol (3m, annualised)",
                           f"{rv:.2%}" if rv else "n/a")


# ===========================================================================
# PAGE 4 — MACHINE LEARNING MODELS
# ===========================================================================
def page_ml():
    st.title("Machine Learning Models")
    st.caption("Random Forest + Gradient Boosting, chronological & leakage-free.")

    df = _get_dataset()
    if df is None:
        st.warning("Load a dataset first on the **Indian Index Data** page.")
        return

    st.markdown(_source_badge(), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        test_frac = st.slider("Test fraction", 0.1, 0.4, 0.25, 0.05)
    with c2:
        sigma_mode = st.radio("Black-Scholes benchmark volatility",
                              ["Auto (realised-vol proxy)", "Manual"], horizontal=True)
    sigma_for_bs = None
    if sigma_mode == "Manual":
        sigma_for_bs = st.number_input("Manual sigma for BSM benchmark",
                                       min_value=0.01, value=0.16, step=0.01)

    st.markdown("**Features used (leakage-free):** " +
                ", ".join(ml_models.FEATURE_COLUMNS))
    st.caption("The target `market_price` and any implied-vol column are excluded "
               "from features to prevent leakage.")

    if st.button("Train models", type="primary"):
        try:
            with st.spinner("Training Random Forest and Gradient Boosting..."):
                trained = ml_models.train_models(
                    df, test_fraction=test_frac, sigma_for_bs=sigma_for_bs)
            st.session_state["trained"] = trained
        except ValueError as exc:
            st.error(str(exc))
            return

    trained = st.session_state.get("trained")
    if trained is None:
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Training observations", f"{trained.n_train:,}")
    m2.metric("Testing observations", f"{trained.n_test:,}")
    m3.metric("Split", trained.split_kind)
    for msg in trained.messages:
        st.write("- " + msg)

    st.markdown("#### Feature importance")
    fi = ml_models.feature_importance(trained)
    if not fi.empty:
        piv = fi.pivot(index="Feature", columns="Model", values="Importance")
        st.dataframe(piv.style.format("{:.3f}"), use_container_width=True)


# ===========================================================================
# PAGE 5 — MODEL COMPARISON
# ===========================================================================
def page_comparison():
    st.title("Model Comparison")
    st.caption("Market vs Black-Scholes vs Random Forest vs Gradient Boosting.")

    trained = st.session_state.get("trained")
    if trained is None:
        st.warning("Train the models first on the **Machine Learning Models** page.")
        return

    test = ml_models.add_moneyness_bucket(trained.test_df.copy())
    if trained.is_synthetic:
        st.warning("SYNTHETIC data — demonstration metrics only, not real-market accuracy.")

    model_cols = {"Black-Scholes": "bs_price",
                  "Random Forest": "rf_price",
                  "Gradient Boosting": "gb_price"}

    # Overall metric table.
    mt = metrics.metric_table(test, "market_price", model_cols)
    st.markdown("#### Error metrics on the held-out test set")
    st.dataframe(mt.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}",
                                  "MAPE (%)": "{:.2f}", "Bias (pred-mkt)": "{:.3f}"}),
                 hide_index=True, use_container_width=True)

    cc1, cc2 = st.columns(2)
    with cc1:
        st.plotly_chart(viz.metric_bars(mt, "RMSE", "RMSE by model"),
                        use_container_width=True)
    with cc2:
        st.plotly_chart(viz.predicted_vs_actual(
            test, "market_price", model_cols, "Predicted vs actual"),
            use_container_width=True)

    # Error by moneyness bucket.
    st.markdown("#### MAE by moneyness bucket")
    rows = []
    for name, col in model_cols.items():
        for bucket, grp in test.groupby("moneyness_bucket"):
            rows.append({"Model": name, "moneyness_bucket": bucket,
                         "MAE": metrics.mae(grp["market_price"], grp[col])})
    mbucket = pd.DataFrame(rows)
    order = ["ITM", "ATM", "OTM"]
    mbucket["moneyness_bucket"] = pd.Categorical(
        mbucket["moneyness_bucket"], categories=order, ordered=True)
    mbucket = mbucket.sort_values("moneyness_bucket")
    st.plotly_chart(viz.error_by_moneyness(mbucket, "MAE by moneyness"),
                    use_container_width=True)

    # Price curves against strike for one date.
    st.markdown("#### Premiums vs strike (sample slice)")
    if "date" in test.columns:
        dsel = st.selectbox("Date", sorted(test["date"].astype(str).unique()))
        otsel = st.radio("Option type", ["call", "put"], horizontal=True)
        slice_df = test[(test["date"].astype(str) == dsel) &
                        (test["option_type"] == otsel)]
    else:
        otsel = st.radio("Option type", ["call", "put"], horizontal=True)
        slice_df = test[test["option_type"] == otsel]
    if len(slice_df) >= 2:
        st.plotly_chart(viz.model_comparison_scatter(
            slice_df, "strike", "market_price", model_cols,
            f"{otsel.title()} premiums vs strike", "Strike"),
            use_container_width=True)
    else:
        st.info("Not enough rows in this slice to plot.")

    # Export the comparison.
    st.download_button(
        "Download test-set predictions (CSV)",
        test.to_csv(index=False).encode(),
        file_name="model_comparison_testset.csv")


# ===========================================================================
# PAGE 6 — SENSITIVITY ANALYSIS
# ===========================================================================
def page_sensitivity():
    st.title("Sensitivity Analysis")
    st.caption("How the option price responds to each input, others held fixed.")

    c1, c2, c3 = st.columns(3)
    with c1:
        S = st.number_input("Spot (S)", min_value=0.01, value=24000.0, step=50.0)
        K = st.number_input("Strike (K)", min_value=0.01, value=24000.0, step=50.0)
    with c2:
        dte = st.number_input("Days to expiry", min_value=1, value=30)
        r = st.number_input("r", value=0.0665, step=0.0005, format="%.4f")
    with c3:
        q = st.number_input("q", value=0.0130, step=0.0005, format="%.4f")
        sigma = st.number_input("sigma", min_value=0.0001, value=0.16, step=0.01,
                               format="%.4f")
    T = dte / 365.0

    a, b = st.columns(2)
    with a:
        st.plotly_chart(viz.call_put_sweep(
            sensitivity.vs_volatility(S, K, T, r, q), "sigma",
            "Price vs volatility", "Volatility (sigma)"), use_container_width=True)
        st.plotly_chart(viz.call_put_sweep(
            sensitivity.vs_spot(K, T, r, sigma, q), "S",
            "Price vs underlying", "Spot (S)"), use_container_width=True)
    with b:
        st.plotly_chart(viz.call_put_sweep(
            sensitivity.vs_time(S, K, r, sigma, q), "T",
            "Price vs time to expiry", "Time to expiry (years)"),
            use_container_width=True)
        st.plotly_chart(viz.call_put_sweep(
            sensitivity.vs_strike(S, T, r, sigma, q), "K",
            "Price vs strike", "Strike (K)"), use_container_width=True)


# ===========================================================================
# PAGE 7 — RESEARCH FINDINGS
# ===========================================================================
def _bullets(items):
    st.markdown("\n".join(f"- {x}" for x in items))


def page_research():
    st.title("Research Findings")
    st.caption("Academic write-up for the project report.")

    st.header("Research problem")
    st.write(content.RESEARCH_PROBLEM)

    st.header("Research objectives")
    _bullets(content.RESEARCH_OBJECTIVES)

    st.header("Black-Scholes theoretical foundation")
    st.text(content.THEORETICAL_FOUNDATION)

    st.header("Model assumptions")
    _bullets(content.MODEL_ASSUMPTIONS)

    st.header("Research methodology")
    st.write(content.RESEARCH_METHODOLOGY)

    st.header("Machine-learning methodology")
    st.write(content.ML_METHODOLOGY)

    st.header("Performance evaluation")
    st.write(content.PERFORMANCE_EVALUATION)

    st.header("Limitations")
    _bullets(content.LIMITATIONS)

    st.header("Conclusion")
    st.write(content.CONCLUSION)

    st.header("Future scope")
    _bullets(content.FUTURE_SCOPE)

    st.markdown("---")
    st.caption(content.DISCLAIMER)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
ROUTES = {
    "Overview": page_overview,
    "Black-Scholes Calculator": page_calculator,
    "Indian Index Data": page_data,
    "Machine Learning Models": page_ml,
    "Model Comparison": page_comparison,
    "Sensitivity Analysis": page_sensitivity,
    "Research Findings": page_research,
}

ROUTES[page]()
