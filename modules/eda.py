import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
import io


def render_eda(df: pd.DataFrame, features: list, target: str, algo: str):
    """Render Step 3: Exploratory Data Analysis."""
    st.header("🔍 Step 3: Explore Data")

    st.info(
        "💡 **What's happening here:** Before training a model, we inspect the data visually. "
        "This reveals skew, outliers, relationships between features, and class imbalance. "
        "**Why it matters:** A model trained on skewed or imbalanced data will give misleading results. "
        "**What to look for:** Histograms that are heavily skewed, correlations above 0.8 (multicollinearity risk), "
        "and — for classification — class counts that are very unequal."
    )

    subset = df[features + [target]].dropna()

    # --- Descriptive Statistics ---
    st.subheader("Descriptive Statistics")
    st.dataframe(subset.describe().T.style.format("{:.3f}"), use_container_width=True)

    # Class balance for logistic
    if algo == "Logistic Regression":
        st.subheader("Class Balance")
        counts = subset[target].value_counts().reset_index()
        counts.columns = [target, "count"]
        counts["pct"] = counts["count"] / counts["count"].sum() * 100
        fig = px.bar(
            counts, x=target, y="count",
            text=counts["pct"].map("{:.1f}%".format),
            color=target, color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(showlegend=False, height=300, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

        minority_pct = counts["pct"].min()
        if minority_pct < 30:
            st.warning(
                f"⚠️ Class imbalance detected: minority class is {minority_pct:.1f}% of data. "
                "Metrics like accuracy can be misleading — focus on Precision, Recall, and AUC."
            )

    # --- Univariate: Histograms ---
    st.subheader("Feature Distributions")
    n_cols = 2
    cols = st.columns(n_cols)
    for i, feat in enumerate(features):
        with cols[i % n_cols]:
            fig = px.histogram(
                subset, x=feat, nbins=30,
                marginal="box",
                color_discrete_sequence=["#4C72B0"],
                title=feat,
            )
            fig.update_layout(height=300, margin=dict(t=40, b=20), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    # --- Correlation Heatmap ---
    st.subheader("Correlation Heatmap (Features)")
    corr = subset[features].corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        aspect="auto",
    )
    fig.update_layout(height=400, margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

    high_corr_pairs = [
        (corr.columns[i], corr.columns[j], corr.iloc[i, j])
        for i in range(len(corr.columns))
        for j in range(i + 1, len(corr.columns))
        if abs(corr.iloc[i, j]) > 0.8
    ]
    if high_corr_pairs:
        pairs_str = ", ".join([f"{a} & {b} (r={v:.2f})" for a, b, v in high_corr_pairs])
        st.warning(f"⚠️ High correlation detected: {pairs_str}. This may cause multicollinearity — check VIF in Step 4.")

    # --- Pairplot (seaborn → image) ---
    st.subheader("Pairplot")
    with st.spinner("Generating pairplot..."):
        plot_cols = features + [target]
        plot_df = subset[plot_cols].copy()
        if algo == "Logistic Regression":
            plot_df[target] = plot_df[target].astype(str)
            g = sns.pairplot(plot_df, hue=target, diag_kind="kde", plot_kws={"alpha": 0.5})
        else:
            g = sns.pairplot(plot_df, diag_kind="kde", plot_kws={"alpha": 0.5})
        buf = io.BytesIO()
        g.fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        plt.close("all")
        buf.seek(0)
        st.image(buf, use_container_width=True)

    # --- Box plots by class (logistic only) ---
    if algo == "Logistic Regression":
        st.subheader("Feature Distribution by Class")
        cols = st.columns(n_cols)
        for i, feat in enumerate(features):
            with cols[i % n_cols]:
                fig = px.box(
                    subset, x=target, y=feat,
                    color=target,
                    color_discrete_sequence=px.colors.qualitative.Set2,
                    title=feat,
                )
                fig.update_layout(height=300, margin=dict(t=40, b=20), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
