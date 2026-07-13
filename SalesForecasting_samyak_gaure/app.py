"""
Sales Forecasting & Demand Intelligence Dashboard
Task 7 — Streamlit multi-page dashboard

Run locally:   streamlit run app.py
Deploy:        push this repo to GitHub, then deploy on
                https://share.streamlit.io (Streamlit Community Cloud)
                pointing at this file. Make sure train.csv ships with the repo
                (or is loaded from a public URL / cloud bucket instead).
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import timedelta

st.set_page_config(page_title="Sales Forecasting & Demand Intelligence", layout="wide")

# ------------------------------------------------------------------
# Data loading (cached)
# ------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("train.csv", encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True, errors="coerce")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Order Date", "Ship Date"]).drop_duplicates()
    df["Order_Year"] = df["Order Date"].dt.year
    df["Order_Month"] = df["Order Date"].dt.month
    df["Shipping_Days"] = (df["Ship Date"] - df["Order Date"]).dt.days
    return df


@st.cache_data
def get_monthly_series(df, category=None, region=None):
    d = df.copy()
    if category and category != "All":
        d = d[d["Category"] == category]
    if region and region != "All":
        d = d[d["Region"] == region]
    return d.set_index("Order Date").resample("ME")["Sales"].sum()


@st.cache_data
def forecast_xgb(series, steps=3):
    """Lightweight in-dashboard forecaster (mirrors Task 3/4 logic)."""
    from xgboost import XGBRegressor

    def make_supervised(s):
        frame = pd.DataFrame({"y": s})
        frame["lag1"] = frame["y"].shift(1)
        frame["lag2"] = frame["y"].shift(2)
        frame["lag3"] = frame["y"].shift(3)
        frame["rolling_mean_3"] = frame["y"].shift(1).rolling(3).mean()
        frame["month"] = frame.index.month
        frame["quarter"] = frame.index.quarter
        return frame.dropna()

    sup = make_supervised(series)
    if len(sup) < 6:
        return pd.Series(dtype=float)
    feats = [c for c in sup.columns if c != "y"]
    model = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)
    model.fit(sup[feats], sup["y"])

    history = series.copy()
    preds = []
    for _ in range(steps):
        sup_h = make_supervised(history)
        last_row = sup_h[feats].iloc[[-1]]
        next_val = model.predict(last_row)[0]
        next_date = history.index[-1] + pd.offsets.MonthEnd(1)
        history.loc[next_date] = next_val
        preds.append((next_date, next_val))
    return pd.Series({d: v for d, v in preds})


try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "`train.csv` not found next to app.py. Place the Superstore dataset "
        "in this folder (same one used in analysis.ipynb) and reload."
    )
    st.stop()

# ------------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------------
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Overview", "Forecasting", "Anomalies", "Product Segments"],
)

st.sidebar.markdown("---")
st.sidebar.caption(f"Data range: {df['Order Date'].min().date()} → {df['Order Date'].max().date()}")
st.sidebar.caption(f"{len(df):,} line items")

# ==================================================================
# PAGE 1 — OVERVIEW
# ==================================================================
if page == "Overview":
    st.title("📈 Sales Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Sales", f"${df['Sales'].sum():,.0f}")
    col2.metric("Total Orders", f"{df['Order ID'].nunique():,}")
    col3.metric("Avg Order Value", f"${df.groupby('Order ID')['Sales'].sum().mean():,.2f}")
    col4.metric("Avg Shipping Days", f"{df['Shipping_Days'].mean():.1f}")

    st.markdown("---")

    c1, c2 = st.columns([2, 1])
    with c1:
        monthly = get_monthly_series(df)
        fig = px.line(monthly, title="Monthly Sales Trend", markers=True)
        fig.update_layout(showlegend=False, yaxis_title="Sales ($)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        cat_rev = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
        fig = px.pie(cat_rev, values=cat_rev.values, names=cat_rev.index, title="Revenue by Category", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        reg_rev = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
        fig = px.bar(reg_rev, title="Revenue by Region", color=reg_rev.index)
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        seg_rev = df.groupby("Segment")["Sales"].sum().sort_values(ascending=False)
        fig = px.bar(seg_rev, title="Revenue by Customer Segment", color=seg_rev.index)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Filter the raw data")
    f1, f2 = st.columns(2)
    cat_filter = f1.multiselect("Category", options=df["Category"].unique(), default=list(df["Category"].unique()))
    region_filter = f2.multiselect("Region", options=df["Region"].unique(), default=list(df["Region"].unique()))
    filtered = df[df["Category"].isin(cat_filter) & df["Region"].isin(region_filter)]
    st.dataframe(filtered.head(200), use_container_width=True)

# ==================================================================
# PAGE 2 — FORECASTING
# ==================================================================
elif page == "Forecasting":
    st.title("🔮 Forecasting")
    st.caption(
        "This page runs a lightweight XGBoost forecast live. For the full "
        "SARIMA / Prophet / XGBoost comparison and chosen production model, "
        "see analysis.ipynb (Task 3) — SARIMA had the lowest error on the "
        "held-out test set in our run."
    )

    c1, c2, c3 = st.columns(3)
    category = c1.selectbox("Category", ["All"] + sorted(df["Category"].unique().tolist()))
    region = c2.selectbox("Region", ["All"] + sorted(df["Region"].unique().tolist()))
    horizon = c3.slider("Forecast horizon (months)", 1, 6, 3)

    series = get_monthly_series(df, category, region)

    if len(series) < 8:
        st.warning("Not enough history for this filter combination to forecast reliably.")
    else:
        with st.spinner("Training forecast model..."):
            forecast = forecast_xgb(series, steps=horizon)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series.index, y=series.values, name="Actual", mode="lines+markers"))
        if len(forecast):
            fig.add_trace(go.Scatter(x=forecast.index, y=forecast.values, name="Forecast",
                                      mode="lines+markers", line=dict(dash="dash")))
        fig.update_layout(title=f"Sales Forecast — {category} / {region}", yaxis_title="Sales ($)")
        st.plotly_chart(fig, use_container_width=True)

        if len(forecast):
            st.markdown("#### Forecasted values")
            fc_display = forecast.reset_index()
            fc_display.columns = ["Month", "Forecasted Sales"]
            fc_display["Forecasted Sales"] = fc_display["Forecasted Sales"].round(2)
            st.dataframe(fc_display, use_container_width=True)

# ==================================================================
# PAGE 3 — ANOMALIES
# ==================================================================
elif page == "Anomalies":
    st.title("🚨 Anomaly Detection")
    st.caption("Weekly sales flagged as anomalous by Isolation Forest and/or Z-score (|z| > threshold).")

    from sklearn.ensemble import IsolationForest

    weekly = df.set_index("Order Date").resample("W")["Sales"].sum().to_frame()
    contamination = st.slider("Isolation Forest sensitivity (contamination)", 0.01, 0.15, 0.05, 0.01)
    z_thresh = st.slider("Z-score threshold", 1.5, 3.5, 2.0, 0.1)

    iso = IsolationForest(contamination=contamination, random_state=42)
    weekly["iso_anomaly"] = iso.fit_predict(weekly[["Sales"]])

    weekly["rolling_mean"] = weekly["Sales"].rolling(8, min_periods=1).mean()
    weekly["rolling_std"] = weekly["Sales"].rolling(8, min_periods=1).std()
    weekly["z_score"] = (weekly["Sales"] - weekly["rolling_mean"]) / weekly["rolling_std"]
    weekly["z_anomaly"] = weekly["z_score"].abs() > z_thresh

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=weekly.index, y=weekly["Sales"], name="Weekly Sales", mode="lines"))
    iso_pts = weekly[weekly["iso_anomaly"] == -1]
    z_pts = weekly[weekly["z_anomaly"]]
    fig.add_trace(go.Scatter(x=iso_pts.index, y=iso_pts["Sales"], mode="markers", name="Isolation Forest",
                              marker=dict(color="red", size=10, symbol="circle")))
    fig.add_trace(go.Scatter(x=z_pts.index, y=z_pts["Sales"], mode="markers", name="Z-score",
                              marker=dict(color="orange", size=10, symbol="x")))
    fig.update_layout(title="Weekly Sales Anomalies", yaxis_title="Sales ($)")
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    c1.metric("Isolation Forest anomalies", len(iso_pts))
    c2.metric("Z-score anomalies", len(z_pts))

    st.markdown("#### Flagged weeks")
    flagged = weekly[(weekly["iso_anomaly"] == -1) | (weekly["z_anomaly"])].copy()
    flagged = flagged[["Sales", "z_score", "iso_anomaly", "z_anomaly"]].round(2)
    st.dataframe(flagged, use_container_width=True)

# ==================================================================
# PAGE 4 — PRODUCT SEGMENTS
# ==================================================================
elif page == "Product Segments":
    st.title("🧩 Product Demand Segments")
    st.caption("K-Means clusters of sub-categories by total sales, growth rate, volatility, and average order value.")

    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    subcat = df.groupby("Sub-Category").agg(
        Total_Sales=("Sales", "sum"),
        Avg_Order_Value=("Sales", "mean"),
    ).reset_index()

    yearly_subcat = df.groupby(["Sub-Category", "Order_Year"])["Sales"].sum().reset_index()
    growth = (
        yearly_subcat.sort_values(["Sub-Category", "Order_Year"])
        .groupby("Sub-Category")["Sales"]
        .apply(lambda s: (s.iloc[-1] - s.iloc[0]) / s.iloc[0] if s.iloc[0] != 0 else 0)
        .reset_index(name="Growth_Rate")
    )
    monthly_subcat = df.groupby(["Sub-Category", pd.Grouper(key="Order Date", freq="ME")])["Sales"].sum().reset_index()
    volatility = monthly_subcat.groupby("Sub-Category")["Sales"].std().reset_index(name="Sales_Volatility")

    subcat = subcat.merge(growth, on="Sub-Category").merge(volatility, on="Sub-Category")

    k = st.slider("Number of clusters (k)", 2, 6, 4)
    feature_cols = ["Total_Sales", "Growth_Rate", "Sales_Volatility", "Avg_Order_Value"]
    X = subcat[feature_cols].fillna(0)
    X_scaled = StandardScaler().fit_transform(X)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    subcat["Cluster"] = kmeans.fit_predict(X_scaled).astype(str)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    subcat["PCA1"], subcat["PCA2"] = coords[:, 0], coords[:, 1]

    fig = px.scatter(
        subcat, x="PCA1", y="PCA2", color="Cluster", text="Sub-Category",
        hover_data=feature_cols, title="Product Sub-Category Clusters",
    )
    fig.update_traces(textposition="top center")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Cluster profile (average values)")
    profile = subcat.groupby("Cluster")[feature_cols].mean().round(2)
    profile["Count"] = subcat.groupby("Cluster").size()
    st.dataframe(profile, use_container_width=True)

    st.markdown("#### Sub-categories by cluster")
    st.dataframe(subcat[["Sub-Category", "Cluster"] + feature_cols].round(2), use_container_width=True)
