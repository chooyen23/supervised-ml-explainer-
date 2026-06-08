import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import statsmodels.api as sm

from modules.diagnostics import render_vif_table, render_residual_plots


@st.cache_resource
def train_linear(X_train, y_train, feature_names):
    model = LinearRegression()
    model.fit(X_train, y_train)

    # statsmodels OLS for p-values (on unscaled — pass scaled, still informative for coeff sign)
    X_sm = sm.add_constant(X_train)
    ols = sm.OLS(y_train, X_sm).fit()

    return model, ols


def render_linear_model(X_train, X_test, y_train, y_test, features, target, subset_df):
    """Render Step 4 (linear) + Step 5 (linear evaluation)."""
    st.header("🧮 Step 4: Train Linear Regression Model")

    st.info(
        "💡 **What's happening here:** The model learns the best-fit line (hyperplane) through the data "
        "by minimising the sum of squared residuals. Each coefficient tells us how much the target changes "
        "for a 1-unit change in a feature, holding everything else constant. "
        "**Why it matters:** Coefficients give interpretable, directional insights into feature relationships. "
        "**What to look for:** Sign and magnitude of coefficients, p-values (is the effect statistically significant?), "
        "and R² (how much variance does the model explain?)."
    )

    model, ols = train_linear(
        tuple(map(tuple, X_train)), tuple(y_train), tuple(features)
    )

    # Coefficient table
    st.subheader("Coefficients")
    coef_data = []
    pvalues = ols.pvalues[1:]  # skip intercept
    for i, feat in enumerate(features):
        beta = model.coef_[i]
        direction = "increase" if beta > 0 else "decrease"
        interp = (
            f"A 1-unit increase in {feat} is associated with a "
            f"{abs(beta):.4f} unit {direction} in {target}, "
            "holding all other variables constant."
        )
        coef_data.append({
            "Feature": feat,
            "Coefficient (β)": round(beta, 4),
            "p-value": round(pvalues[i], 4) if i < len(pvalues) else "—",
            "Significant (p<0.05)": "✅" if i < len(pvalues) and pvalues[i] < 0.05 else "❌",
            "Interpretation": interp,
        })

    coef_df = pd.DataFrame(coef_data)
    st.dataframe(coef_df, use_container_width=True)
    st.caption(f"**Intercept:** {model.intercept_:.4f} — the predicted value of {target} when all features are zero.")

    with st.expander("Full OLS Summary (statsmodels)"):
        st.text(ols.summary().as_text())

    # Metrics
    st.subheader("Model Performance (Test Set)")
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    n, p = X_test.shape
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    mae = mean_absolute_error(y_test, y_pred)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R²", f"{r2:.4f}")
    c2.metric("Adjusted R²", f"{adj_r2:.4f}")
    c3.metric("RMSE", f"{rmse:,.2f}")
    c4.metric("MAE", f"{mae:,.2f}")

    st.info(
        f"💡 **Interpreting R²:** The model explains **{r2*100:.1f}%** of the variance in {target}. "
        f"RMSE of {rmse:,.2f} means predictions are off by roughly that amount on average (in the same units as {target})."
    )

    # Assumptions
    st.subheader("Assumption Checks")
    X_df = pd.DataFrame(X_train, columns=features)
    render_vif_table(X_df)

    y_train_pred = model.predict(X_train)
    render_residual_plots(y_train, y_train_pred)

    # --- Step 5 Evaluations ---
    st.header("📊 Step 5: Evaluate Model")

    col1, col2 = st.columns(2)

    # Actual vs Predicted
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=y_test, y=y_pred, mode="markers",
            marker=dict(color="#4C72B0", opacity=0.6), name="Predictions",
        ))
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val], y=[min_val, max_val],
            mode="lines", line=dict(color="red", dash="dash"), name="Perfect Fit",
        ))
        fig.update_layout(
            title="Actual vs Predicted", xaxis_title=f"Actual {target}",
            yaxis_title=f"Predicted {target}", height=400, margin=dict(t=40, b=30),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Residuals histogram
    with col2:
        residuals = y_test - y_pred
        fig = px.histogram(
            x=residuals, nbins=30,
            color_discrete_sequence=["#4C72B0"],
            title="Residuals Distribution (Test Set)",
            labels={"x": "Residual"},
        )
        fig.add_vline(x=0, line_dash="dash", line_color="red")
        fig.update_layout(height=400, margin=dict(t=40, b=30))
        st.plotly_chart(fig, use_container_width=True)

    # Feature importance (standardised coefficients — already scaled)
    st.subheader("Feature Importance (Standardised Coefficients)")
    importance = pd.DataFrame({
        "Feature": features,
        "Importance": np.abs(model.coef_),
    }).sort_values("Importance", ascending=True)

    fig = px.bar(
        importance, x="Importance", y="Feature", orientation="h",
        color="Importance", color_continuous_scale="Blues",
        title="Relative Feature Importance",
    )
    fig.update_layout(height=max(250, 60 * len(features)), margin=dict(t=40, b=30), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "💡 Because features were standardised before training, the absolute coefficient values reflect "
        "relative importance — larger = stronger effect on the target."
    )

    return model, ols
