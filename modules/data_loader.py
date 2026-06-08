import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np
import os


def _generate_sample_data():
    """Generate sample datasets if they don't exist."""
    rng = np.random.default_rng(42)
    sample_dir = os.path.join(os.path.dirname(__file__), "..", "sample_data")
    os.makedirs(sample_dir, exist_ok=True)

    linear_path = os.path.join(sample_dir, "linear_sample.csv")
    if not os.path.exists(linear_path):
        n = 200
        size = rng.normal(1500, 400, n).clip(500, 4000)
        rooms = rng.integers(2, 7, n)
        age = rng.integers(1, 50, n)
        distance = rng.normal(15, 8, n).clip(1, 50)
        price = (
            120 * size
            + 30000 * rooms
            - 800 * age
            - 5000 * distance
            + rng.normal(0, 30000, n)
        ).clip(80000, 1200000)
        df = pd.DataFrame(
            {"size_sqft": size.round(0), "rooms": rooms, "age_years": age,
             "distance_km": distance.round(1), "price_sgd": price.round(0)}
        )
        df.to_csv(linear_path, index=False)

    logistic_path = os.path.join(sample_dir, "logistic_sample.csv")
    if not os.path.exists(logistic_path):
        n = 300
        income = rng.normal(55000, 20000, n).clip(15000, 200000)
        credit_score = rng.normal(650, 80, n).clip(300, 850)
        debt_ratio = rng.uniform(0.1, 0.8, n).round(2)
        employed = rng.integers(0, 2, n)
        # Normalise inputs to 0-1 range so log-odds are in a reasonable range
        income_norm = (income - 15000) / (200000 - 15000)
        credit_norm = (credit_score - 300) / (850 - 300)
        log_odds = (
            1.0
            - 3.0 * income_norm
            - 2.5 * credit_norm
            + 3.0 * debt_ratio
            - 1.0 * employed
        )
        prob = 1 / (1 + np.exp(-log_odds))
        default = (rng.uniform(0, 1, n) < prob).astype(int)
        df = pd.DataFrame(
            {"income_sgd": income.round(0), "credit_score": credit_score.round(0),
             "debt_ratio": debt_ratio, "employed": employed, "default": default}
        )
        df.to_csv(logistic_path, index=False)


def render_data_loader():
    """Render Step 1: Upload Data. Returns loaded DataFrame or None."""
    st.header("📁 Step 1: Upload Data")

    st.info(
        "💡 **What's happening here:** You're loading the dataset that the model will learn from. "
        "A clean dataset has no missing values, numeric features, and enough rows to generalise. "
        "**Why it matters:** Garbage in, garbage out — data quality directly determines model reliability. "
        "**What to look for:** Missing values (flagged below), column types, and whether the data makes sense at a glance."
    )

    _generate_sample_data()

    sample_dir = os.path.join(os.path.dirname(__file__), "..", "sample_data")
    source = st.radio(
        "Data source",
        ["Upload CSV", "Sample: House Prices (Linear Regression)", "Sample: Loan Default (Logistic Regression)"],
        horizontal=True,
    )

    df = None

    if source == "Upload CSV":
        uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
        if uploaded:
            try:
                df = pd.read_csv(uploaded)
            except Exception as e:
                st.error(f"Could not read file: {e}")
                return None
    elif source == "Sample: House Prices (Linear Regression)":
        df = pd.read_csv(os.path.join(sample_dir, "linear_sample.csv"))
        st.success("Loaded house price sample dataset (Multiple Linear Regression).")
    else:
        df = pd.read_csv(os.path.join(sample_dir, "logistic_sample.csv"))
        st.success("Loaded loan default sample dataset (Logistic Regression).")

    if df is None:
        return None

    # Validation
    if df.empty:
        st.error("The dataset is empty. Please upload a file with data.")
        return None
    if df.shape[1] < 2:
        st.error("The dataset must have at least 2 columns (features + target).")
        return None
    fully_null = [c for c in df.columns if df[c].isna().all()]
    if fully_null:
        st.error(f"These columns are entirely null and must be removed: {fully_null}")
        return None

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing values", int(df.isna().sum().sum()))

    with st.expander("Column data types"):
        dtype_df = pd.DataFrame({"Column": df.dtypes.index, "Type": df.dtypes.values.astype(str)})
        st.dataframe(dtype_df, use_container_width=True)

    # Null heatmap
    null_pct = df.isna().mean() * 100
    if null_pct.max() > 0:
        st.subheader("Missing Value Map")
        cols_with_nulls = null_pct[null_pct > 0]
        colors = ["#2ecc71" if v <= 10 else "#e74c3c" for v in cols_with_nulls]
        fig = go.Figure(go.Bar(
            x=cols_with_nulls.index.tolist(),
            y=cols_with_nulls.values,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in cols_with_nulls.values],
            textposition="auto",
        ))
        fig.update_layout(
            yaxis_title="% Missing", xaxis_title="Column",
            title="Columns with Missing Values (red = >10%)",
            height=300, margin=dict(t=40, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

        high_null = null_pct[null_pct > 10].index.tolist()
        if high_null:
            st.warning(f"⚠️ These columns have >10% missing values: {high_null}. Consider dropping or imputing them before modelling.")
    else:
        st.success("No missing values detected.")

    return df
