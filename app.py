
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
import numpy_financial as npf

def yearfrac(d0: pd.Timestamp, d1: pd.Timestamp) -> float:
    return (pd.Timestamp(d1).date() - pd.Timestamp(d0).date()).days / 365.0

def irr_series(cashflows, max_iter=100, tol=1e-8):
    cf = sorted(cashflows, key=lambda x: x[0])
    t0 = cf[0][0]
    def pv(r):  return sum(a / (1.0 + r) ** yearfrac(t0, d) for d, a in cf)
    def dpv(r): return sum(-yearfrac(t0, d) * a / (1.0 + r) ** (1.0 + yearfrac(t0, d)) for d, a in cf)
    r = 0.10
    for _ in range(max_iter):
        f, df = pv(r), dpv(r)
        if abs(df) < 1e-14: break
        r_new = r - f/df
        if abs(r_new - r) < tol: return r_new
        r = max(r_new, -0.9999)
    low, high = -0.99, 10.0
    f_low = pv(low)
    for _ in range(200):
        mid = (low + high)/2
        f_mid = pv(mid)
        if abs(f_mid) < tol: return mid
        if np.sign(f_mid) == np.sign(f_low):
            low, f_low = mid, f_mid
        else:
            high = mid
    return mid

def prior_close_map(cf_dates, idx_df):
    idx_df = idx_df.sort_values("date").drop_duplicates("date")
    out = []
    for d in cf_dates:
        elig = idx_df[idx_df["date"] <= pd.to_datetime(d)]
        out.append(float(elig.iloc[-1]["level"]) if not elig.empty else np.nan)
    return np.array(out, dtype=float)

def load_csv(uploaded_file, default_path):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file, parse_dates=["date"])
    return pd.read_csv(default_path, parse_dates=["date"])

def ks_pme_demo(cashflows_df, nav_row, index_df, as_of):
    cf = cashflows_df.sort_values("date").copy()
    nav_date = pd.to_datetime(nav_row["date"])
    nav_amt = float(nav_row["amount"])
    flows = cf[cf["type"].str.upper() != "NAV"].copy()
    flow_dates = flows["date"].tolist()
    flow_amts = flows["amount"].astype(float).to_numpy()
    flow_idx = prior_close_map(flow_dates, index_df)
    as_of_idx = prior_close_map([as_of], index_df)[0]
    nav_idx  = prior_close_map([nav_date], index_df)[0]
    scaled = flow_amts * (as_of_idx / flow_idx)
    nav_scaled = nav_amt * (as_of_idx / nav_idx) if (nav_idx and nav_amt) else nav_amt
    contrib_scaled = -scaled[scaled < 0].sum()
    dist_scaled = scaled[scaled > 0].sum() + nav_scaled
    return dist_scaled / max(contrib_scaled, 1e-12), contrib_scaled, dist_scaled, flow_dates, flow_amts, flow_idx, as_of_idx, nav_idx

def direct_alpha_demo(cashflows_df, nav_row, index_df, as_of):
    cf = cashflows_df.sort_values("date").copy()
    nav_date = pd.to_datetime(nav_row["date"]); nav_amt = float(nav_row["amount"])
    flows = cf[cf["type"].str.upper() != "NAV"].copy()
    flow_dates = flows["date"].tolist()
    flow_amts = flows["amount"].astype(float).to_numpy()
    flow_idx = prior_close_map(flow_dates, index_df)
    as_of_idx = prior_close_map([as_of], index_df)[0]
    nav_idx = prior_close_map([nav_date], index_df)[0]
    defl = flow_idx / as_of_idx
    cf_defl = flow_amts * defl
    nav_defl = nav_amt * (nav_idx / as_of_idx) if (nav_idx and nav_amt) else nav_amt
    series = [(pd.to_datetime(d), float(a)) for d, a in zip(flow_dates, cf_defl)]
    series.append((pd.to_datetime(as_of), float(nav_defl)))
    return irr_series(series), cf_defl, nav_defl

def load_demo_data(cashflows_file, index_file):
    cfs = load_csv(cashflows_file, "data/cashflows_sample.csv")
    idx = load_csv(index_file, "data/index_sample.csv")
    cfs["amount"] = cfs["amount"].astype(float)
    cfs["type"] = cfs["type"].str.upper()
    idx["level"] = idx["level"].astype(float)
    nav_row = cfs[cfs["type"]=="NAV"].iloc[-1]
    as_of = nav_row["date"]
    flows = cfs[cfs["type"]!="NAV"].copy()
    return flows, nav_row, idx, as_of

def page_pme_da_demo():
    st.header("KS‑PME vs Direct Alpha — Private/Public Comparison Demo")
    st.markdown("Upload **cashflows** and **index curve**, or use samples.")
    col1, col2 = st.columns(2)
    with col1:
        cf_file = st.file_uploader("Cashflows CSV", type=["csv"], key="cf_up")
    with col2:
        idx_file = st.file_uploader("Index CSV", type=["csv"], key="idx_up")
    flows, nav_row, index_df, default_as_of = load_demo_data(cf_file, idx_file)
    as_of = st.date_input("As-of date", value=pd.to_datetime(default_as_of).date())
    ks, contrib_scaled, dist_scaled, flow_dates, flow_amts, flow_idx, as_idx, nav_idx = ks_pme_demo(flows, nav_row, index_df, pd.to_datetime(as_of))
    da, cf_defl, nav_defl = direct_alpha_demo(flows, nav_row, index_df, pd.to_datetime(as_of))
    series = list(zip(flows["date"].tolist(), flows["amount"].tolist()))
    series.append((nav_row["date"], float(nav_row["amount"])))
    irr_ = irr_series(series)
    contrib = -flows.loc[flows["amount"]<0, "amount"].sum()
    dist = flows.loc[flows["amount"]>0, "amount"].sum()
    tvpi = (dist + float(nav_row["amount"])) / max(contrib, 1e-12)
    dpi  = dist / max(contrib, 1e-12)
    c1,c2,c3 = st.columns(3)
    with c1: st.metric("KS‑PME (multiple)", f"{ks:0.3f}")
    with c2: st.metric("Direct Alpha (annualized)", f"{da*100:0.2f}%")
    with c3: st.metric("IRR / TVPI / DPI", f"{irr_*100:0.2f}% | {tvpi:0.3f} | {dpi:0.3f}")
    st.subheader("Cash‑flow timeline and index path (prior‑close)")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=flows["date"], y=flows["amount"], name="Cash flows"))
    fig.add_trace(go.Scatter(x=index_df["date"], y=index_df["level"], name="Index level", yaxis="y2"))
    fig.update_layout(barmode="relative", xaxis_title="Date",
                      yaxis=dict(title="Cash flow (±)"),
                      yaxis2=dict(title="Index level", overlaying="y", side="right"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("KS‑PME intuition: scaled contributions vs (distributions + NAV)")
    scaled = flow_amts * (as_idx / flow_idx)
    nav_scaled = float(nav_row["amount"]) * (as_idx / nav_idx) if (nav_idx and float(nav_row["amount"])) else float(nav_row["amount"])
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=["Scaled Contributions","Scaled Distributions + NAV"],
                          y=[-scaled[scaled<0].sum(), scaled[scaled>0].sum() + nav_scaled],
                          text=[f"{-scaled[scaled<0].sum():,.0f}", f"{(scaled[scaled>0].sum() + nav_scaled):,.0f}"],
                          textposition="auto"))
    fig2.update_layout(yaxis_title="Scaled USD (to as‑of by index)")
    st.plotly_chart(fig2, use_container_width=True)
    st.subheader("Direct Alpha intuition: index‑deflated cash flows")
    df_da = pd.DataFrame({"date": flows["date"].tolist() + [pd.to_datetime(as_of)],
                          "amount_deflated": list(cf_defl) + [nav_defl]})
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(x=df_da["date"], y=df_da["amount_deflated"]))
    fig3.update_layout(yaxis_title="Index‑deflated amount (as‑of index = 1.0)")
    st.plotly_chart(fig3, use_container_width=True)

# ---- Case study pages (from app2.py) ----

def generate_mock_data():
    dates = pd.date_range(start="2019-03-31", periods=12, freq="Q-DEC")
    funds = ["Fund A", "Fund B"]
    cash_flow_rows, nav_rows, benchmark_rows = [], [], []
    benchmark_value = 100.0
    for d in dates:
        growth_rate = np.random.normal(loc=0.02, scale=0.01)
        benchmark_value *= (1 + growth_rate)
        benchmark_rows.append({"date": d, "benchmark_index": benchmark_value})
    benchmark_df = pd.DataFrame(benchmark_rows)
    for fund in funds:
        contributions = -np.random.uniform(5e6, 15e6, size=len(dates))
        distributions = np.concatenate([np.zeros(4), np.random.uniform(2e6, 10e6, size=len(dates)-4)])
        nav = np.cumsum(-contributions - distributions) + np.random.normal(0, 5e6, size=len(dates))
        for i, d in enumerate(dates):
            cash_flow_rows.append({"date": d, "fund": fund, "contribution": round(contributions[i],2), "distribution": round(distributions[i],2)})
            nav_rows.append({"date": d, "fund": fund, "nav": round(nav[i],2)})
    cash_flows_df = pd.DataFrame(cash_flow_rows)
    nav_df = pd.DataFrame(nav_rows)
    sectors = ["Technology","Healthcare","Industrials","Consumer","Energy"]
    regions = ["North America","Europe","Asia"]
    exposure_rows = []
    for fund in funds:
        for sec in sectors:
            for reg in regions:
                exposure_rows.append({"fund": fund,"sector": sec,"region": reg,"exposure": round(np.random.uniform(0.0,0.3),2)})
    exposure_df = pd.DataFrame(exposure_rows)
    exposure_df["exposure"] = exposure_df["exposure"] / exposure_df.groupby("fund")["exposure"].transform("sum")
    return cash_flows_df, nav_df, exposure_df, benchmark_df

@st.cache_data(show_spinner=False)
def load_case_data():
    return generate_mock_data()

def compute_irr_np(cash_flows: np.ndarray) -> float:
    try:
        return float(npf.irr(cash_flows))
    except Exception:
        return np.nan

def compute_tvpi_np(cash_flows: np.ndarray, final_nav: float) -> float:
    total_distributions = cash_flows[cash_flows > 0].sum()
    total_contributions = -cash_flows[cash_flows < 0].sum()
    if total_contributions == 0: return np.nan
    return float((total_distributions + final_nav) / total_contributions)

def compute_dpi_np(cash_flows: np.ndarray) -> float:
    total_distributions = cash_flows[cash_flows > 0].sum()
    total_contributions = -cash_flows[cash_flows < 0].sum()
    if total_contributions == 0: return np.nan
    return float(total_distributions / total_contributions)

def compute_ks_pme_np(cash_flows: np.ndarray, nav: float, bench_index: np.ndarray) -> float:
    if len(cash_flows) != len(bench_index): return np.nan
    final_index = bench_index[-1]
    factors = final_index / bench_index
    present_values = cash_flows * factors
    pv_contrib = -present_values[present_values < 0].sum()
    pv_dists  =  present_values[present_values > 0].sum()
    if pv_contrib == 0: return np.nan
    return float((pv_dists + nav * factors[-1]) / pv_contrib)

def compute_direct_alpha_np(irr_fund: float, irr_bench: float) -> float:
    if np.isnan(irr_fund) or np.isnan(irr_bench): return np.nan
    return float((1 + irr_fund) / (1 + irr_bench) - 1)

def page_overview():
    st.header("Overview & Objectives")
    st.markdown("The roadmap targets **<24h** IC turnaround, **≥70%** look‑through coverage, and **zero** spreadsheet fragility.")

def page_raw_curated(cash_flows_df: pd.DataFrame, nav_df: pd.DataFrame):
    st.header("Raw & Curated Data")
    funds = sorted(cash_flows_df["fund"].unique())
    fund = st.selectbox("Fund", funds)
    raw_df = cash_flows_df[cash_flows_df["fund"] == fund].copy()
    merged = raw_df.merge(nav_df[nav_df["fund"] == fund], on=["date","fund"], how="left").sort_values("date")
    st.dataframe(merged, use_container_width=True)

def page_transformations(cash_flows_df: pd.DataFrame):
    st.header("Transformations & Tests")
    sample = cash_flows_df.copy().head(6)
    sample.loc[sample.index[2], "contribution"] = abs(sample.loc[sample.index[2], "contribution"])
    sample.loc[sample.index[3], "distribution"] = np.nan
    st.subheader("Raw sample with issues")
    st.dataframe(sample, use_container_width=True)
    transformed = sample.copy()
    transformed["contribution"] = -transformed["contribution"].abs()
    transformed["distribution"] = transformed["distribution"].fillna(0.0)
    st.subheader("Transformed")
    st.dataframe(transformed, use_container_width=True)
    tests = {
        "contributions_are_negative": (transformed["contribution"] <= 0).all(),
        "distributions_are_nonnegative": (transformed["distribution"] >= 0).all(),
        "no_missing_values": not transformed.isnull().any().any(),
    }
    st.subheader("Tests")
    for k,v in tests.items():
        st.write(f"• {k}: {'✅ Passed' if v else '❌ Failed'}")

def page_perfcore(cash_flows_df: pd.DataFrame, nav_df: pd.DataFrame, benchmark_df: pd.DataFrame):
    st.header("PerfCore Metrics (Case Study)")
    funds = sorted(cash_flows_df["fund"].unique())
    fund = st.selectbox("Fund (case study)", funds)
    fund_cf = cash_flows_df[cash_flows_df["fund"] == fund].sort_values("date")
    cash_flow_series = (fund_cf["contribution"] + fund_cf["distribution"]).to_numpy()
    fund_nav = nav_df[(nav_df["fund"] == fund)].sort_values("date")["nav"].iloc[-1]
    bench_index = benchmark_df.sort_values("date")["benchmark_index"].to_numpy()
    bench_flows = np.diff(bench_index, prepend=bench_index[0]); bench_flows[0] = -bench_index[0]
    irr_bench = compute_irr_np(bench_flows)
    irr_fund  = compute_irr_np(np.append(cash_flow_series, fund_nav))
    tvpi = compute_tvpi_np(cash_flow_series, fund_nav)
    dpi  = compute_dpi_np(cash_flow_series)
    ks_pme = compute_ks_pme_np(cash_flow_series, fund_nav, bench_index)
    d_alpha = compute_direct_alpha_np(irr_fund, irr_bench)
    out = pd.DataFrame([
        {"Metric":"IRR","Value": f"{irr_fund:.2%}" if not np.isnan(irr_fund) else "N/A"},
        {"Metric":"TVPI","Value": f"{tvpi:.2f}" if not np.isnan(tvpi) else "N/A"},
        {"Metric":"DPI","Value": f"{dpi:.2f}" if not np.isnan(dpi) else "N/A"},
        {"Metric":"KS‑PME","Value": f"{ks_pme:.2f}" if not np.isnan(ks_pme) else "N/A"},
        {"Metric":"Direct Alpha","Value": f"{d_alpha:.2%}" if not np.isnan(d_alpha) else "N/A"},
    ])
    st.table(out)
    timeline_df = fund_cf.copy()
    timeline_df["net_cash_flow"] = timeline_df["contribution"] + timeline_df["distribution"]
    fig = px.bar(timeline_df, x="date", y="net_cash_flow", title="Net cash flows by quarter")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

def page_exposure(exposure_df: pd.DataFrame):
    st.header("Exposure Visualisation")
    funds = sorted(exposure_df["fund"].unique()); fund = st.selectbox("Fund (exposure)", funds)
    fund_exp = exposure_df[exposure_df["fund"] == fund]
    by_sector = fund_exp.groupby("sector")["exposure"].sum().reset_index()
    by_region = fund_exp.groupby("region")["exposure"].sum().reset_index()
    c1,c2 = st.columns(2)
    with c1: st.subheader("Sector"); st.plotly_chart(px.pie(by_sector, names="sector", values="exposure"), use_container_width=True)
    with c2: st.subheader("Region"); st.plotly_chart(px.pie(by_region, names="region", values="exposure"), use_container_width=True)

def main():
    st.set_page_config(page_title="Combined Investment Analytics App", layout="wide", initial_sidebar_state="expanded")
    st.title("Combined Investment Analytics App")
    st.caption("PME/Direct Alpha demo + case‑study workflow in one app.")
    pages = ["PME/Direct Alpha Demo", "Overview", "Raw & Curated Data", "Transformations (dbt style)",
             "PerfCore Metrics (Case Study)", "Exposure Visualisation"]
    choice = st.sidebar.radio("Navigate", pages, index=0)
    cf_case, nav_case, exp_case, bench_case = load_case_data()
    if choice == "PME/Direct Alpha Demo":
        page_pme_da_demo()
    elif choice == "Overview":
        page_overview()
    elif choice == "Raw & Curated Data":
        page_raw_curated(cf_case, nav_case)
    elif choice == "Transformations (dbt style)":
        page_transformations(cf_case)
    elif choice == "PerfCore Metrics (Case Study)":
        page_perfcore(cf_case, nav_case, bench_case)
    elif choice == "Exposure Visualisation":
        page_exposure(exp_case)

if __name__ == "__main__":
    main()
