import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from statsmodels.stats.outliers_influence import variance_inflation_factor
import scipy.stats as stats


def render_vif_table(X_df: pd.DataFrame):
    """Compute and display VIF table."""
    st.subheader("Multicollinearity Check — VIF")
    st.caption(
        "VIF (Variance Inflation Factor) measures how much a feature's variance is inflated by correlation "
        "with other features. VIF = 1 means no correlation; >5 is a warning; >10 is problematic."
    )

    if X_df.shape[1] < 2:
        st.info("VIF requires at least 2 features.")
        return

    vif_data = []
    X_arr = X_df.values
    for i, col in enumerate(X_df.columns):
        try:
            vif = variance_inflation_factor(X_arr, i)
        except Exception:
            vif = float("inf")
        vif_data.append({"Feature": col, "VIF": round(vif, 2)})

    vif_df = pd.DataFrame(vif_data)

    def _flag(v):
        if v == float("inf") or v > 10:
            return "🔴 Critical"
        elif v > 5:
            return "⚠️ High"
        return "✅ OK"

    vif_df["Status"] = vif_df["VIF"].apply(_flag)
    st.dataframe(vif_df, use_container_width=True)

    if any(vif_df["VIF"] == float("inf")):
        st.error("🔴 Perfect multicollinearity detected (VIF = ∞). Drop one of the perfectly correlated features.")
    elif any(vif_df["VIF"] > 10):
        st.warning("⚠️ One or more features have VIF > 10. Consider removing highly correlated predictors.")


def render_residual_plots(y_true: np.ndarray, y_pred: np.ndarray):
    """Render residual diagnostics for linear regression."""
    residuals = y_true - y_pred
    std_resid = residuals / (residuals.std() + 1e-9)

    col1, col2 = st.columns(2)

    # Residuals vs Fitted
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=y_pred, y=residuals, mode="markers",
            marker=dict(color="#4C72B0", opacity=0.6),
        ))
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        fig.update_layout(
            title="Residuals vs Fitted",
            xaxis_title="Fitted Values", yaxis_title="Residuals",
            height=350, margin=dict(t=40, b=30),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Q-Q Plot
    with col2:
        (osm, osr) = stats.probplot(residuals, dist="norm")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=osm[0], y=osm[1], mode="markers",
            marker=dict(color="#4C72B0", opacity=0.6), name="Residuals",
        ))
        slope, intercept = osr[0], osr[1]
        x_line = np.array([osm[0][0], osm[0][-1]])
        fig.add_trace(go.Scatter(
            x=x_line, y=slope * x_line + intercept,
            mode="lines", line=dict(color="red", dash="dash"), name="Normal",
        ))
        fig.update_layout(
            title="Q-Q Plot of Residuals",
            xaxis_title="Theoretical Quantiles", yaxis_title="Sample Quantiles",
            height=350, margin=dict(t=40, b=30), showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    # Scale-Location
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_pred, y=np.sqrt(np.abs(std_resid)), mode="markers",
        marker=dict(color="#4C72B0", opacity=0.6),
    ))
    fig.update_layout(
        title="Scale-Location (Spread vs Level)",
        xaxis_title="Fitted Values", yaxis_title="√|Standardised Residuals|",
        height=300, margin=dict(t=40, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "💡 **Reading residual plots:** Residuals vs Fitted should show no pattern (random scatter around zero). "
        "The Q-Q plot should follow the diagonal line (normality). "
        "Scale-Location should show roughly equal spread across fitted values (homoscedasticity)."
    )


def render_logistic_diagnostics(y_true: np.ndarray, y_prob: np.ndarray, log_loss_val: float):
    """Render logistic-specific diagnostics."""
    st.subheader("Goodness of Fit")

    col1, col2 = st.columns(2)
    col1.metric("Log-Loss (test set)", f"{log_loss_val:.4f}")

    # Hosmer-Lemeshow (manual, 10 groups)
    try:
        df_hl = pd.DataFrame({"prob": y_prob, "actual": y_true})
        df_hl["decile"] = pd.qcut(df_hl["prob"], q=10, duplicates="drop", labels=False)
        hl_table = df_hl.groupby("decile").agg(
            observed=("actual", "sum"),
            expected=("prob", "sum"),
            n=("actual", "count"),
        ).reset_index()
        hl_stat = (
            ((hl_table["observed"] - hl_table["expected"]) ** 2 /
             (hl_table["expected"] * (1 - hl_table["expected"] / hl_table["n"]) + 1e-9))
            .sum()
        )
        hl_df_val = len(hl_table) - 2
        hl_p = 1 - stats.chi2.cdf(hl_stat, df=hl_df_val)
        col2.metric("Hosmer-Lemeshow p-value", f"{hl_p:.4f}")

        if hl_p < 0.05:
            st.warning("⚠️ Hosmer-Lemeshow p < 0.05: model may not fit the data well across probability ranges.")
        else:
            st.success("✅ Hosmer-Lemeshow p ≥ 0.05: no evidence of poor fit across probability groups.")

        with st.expander("Hosmer-Lemeshow decile table"):
            st.dataframe(hl_table.round(2), use_container_width=True)
    except Exception as e:
        st.caption(f"Hosmer-Lemeshow test skipped: {e}")
