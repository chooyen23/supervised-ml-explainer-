import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, log_loss, accuracy_score, precision_score, recall_score,
)

from modules.diagnostics import render_vif_table, render_logistic_diagnostics


@st.cache_resource
def train_logistic(X_train, y_train):
    model = LogisticRegression(max_iter=1000, random_state=42)
    try:
        model.fit(X_train, y_train)
        converged = True
    except Exception:
        converged = False
    return model, converged


def render_logistic_model(X_train, X_test, y_train, y_test, features, target):
    """Render Step 4 (logistic) + Step 5 (logistic evaluation). Returns (model, threshold)."""
    st.header("🧮 Step 4: Train Logistic Regression Model")

    st.info(
        "💡 **What's happening here:** Logistic Regression models the probability that an observation "
        "belongs to class 1. It fits an S-shaped (sigmoid) curve to the data using maximum likelihood. "
        "**Why it matters:** Unlike linear regression, the output is always between 0 and 1 — interpretable "
        "as a probability. The threshold slider lets you control the trade-off between catching positives "
        "(recall) and avoiding false alarms (precision). "
        "**What to look for:** Odds ratios > 1 mean a feature increases the odds of class 1; "
        "< 1 means it decreases them."
    )

    model, converged = train_logistic(tuple(map(tuple, X_train)), tuple(y_train))

    if not converged:
        st.warning("⚠️ Model may not have fully converged. Try scaling your features or selecting fewer of them.")

    # Probabilities (computed once; predictions depend on threshold below)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Coefficient table
    st.subheader("Coefficients")
    coef_data = []
    for i, feat in enumerate(features):
        beta = model.coef_[0][i]
        odds_ratio = np.exp(beta)
        pct_change = (odds_ratio - 1) * 100
        direction = "increases" if pct_change > 0 else "decreases"
        interp = (
            f"A 1-unit increase in {feat} multiplies the odds of {target}=1 "
            f"by {odds_ratio:.3f} (i.e. {abs(pct_change):.1f}% {direction} in odds)."
        )
        coef_data.append({
            "Feature": feat,
            "Coefficient (β)": round(beta, 4),
            "Odds Ratio (exp β)": round(odds_ratio, 4),
            "% Change in Odds": f"{pct_change:+.1f}%",
            "Interpretation": interp,
        })

    coef_df = pd.DataFrame(coef_data)
    st.dataframe(coef_df, use_container_width=True)
    st.caption(
        f"**Intercept:** {model.intercept_[0]:.4f} — "
        "the log-odds of the outcome when all features are zero."
    )

    # --- Threshold slider ---
    st.subheader("Classification Threshold")
    threshold = st.slider(
        "Set threshold — observations with predicted probability ≥ threshold are classified as class 1",
        min_value=0.05, max_value=0.95,
        value=st.session_state.get("threshold", 0.5),
        step=0.05, key="threshold_slider",
    )
    st.session_state.threshold = threshold
    st.caption(
        f"**Current threshold: {threshold:.2f}** — "
        "lower threshold → more positives caught (higher recall, lower precision). "
        "Higher threshold → fewer false alarms (higher precision, lower recall)."
    )

    y_pred = (y_prob >= threshold).astype(int)

    # Metrics
    st.subheader("Model Performance (Test Set)")
    ll = log_loss(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    # Compare against default threshold (0.5) to show delta
    y_pred_default = (y_prob >= 0.5).astype(int)
    acc_ref = accuracy_score(y_test, y_pred_default)
    prec_ref = precision_score(y_test, y_pred_default, zero_division=0)
    rec_ref = recall_score(y_test, y_pred_default, zero_division=0)
    f1_ref = 2 * prec_ref * rec_ref / (prec_ref + rec_ref) if (prec_ref + rec_ref) > 0 else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{acc:.4f}", delta=f"{acc - acc_ref:+.4f}" if threshold != 0.5 else None)
    c2.metric("Precision", f"{prec:.4f}", delta=f"{prec - prec_ref:+.4f}" if threshold != 0.5 else None)
    c3.metric("Recall", f"{rec:.4f}", delta=f"{rec - rec_ref:+.4f}" if threshold != 0.5 else None)
    c4.metric("F1 Score", f"{f1:.4f}", delta=f"{f1 - f1_ref:+.4f}" if threshold != 0.5 else None)
    c5.metric("Log-Loss", f"{ll:.4f}")

    if threshold != 0.5:
        st.caption("↑↓ Deltas are relative to the default threshold of 0.50.")

    # Assumptions
    st.subheader("Assumption Checks")
    X_df = pd.DataFrame(X_train, columns=features)
    render_vif_table(X_df)
    render_logistic_diagnostics(y_test, y_prob, ll)

    # --- Step 5 ---
    st.header("📊 Step 5: Evaluate Model")

    # Confusion matrix
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        labels = ["TN", "FP", "FN", "TP"]
        z_text = [[f"TN\n{cm[0,0]}", f"FP\n{cm[0,1]}"],
                  [f"FN\n{cm[1,0]}", f"TP\n{cm[1,1]}"]]
        fig = go.Figure(go.Heatmap(
            z=cm, x=["Predicted 0", "Predicted 1"],
            y=["Actual 0", "Actual 1"],
            text=z_text, texttemplate="%{text}",
            colorscale="Blues", showscale=False,
        ))
        fig.update_layout(height=350, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    # Classification report
    with col2:
        st.subheader("Classification Report")
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        report_df = pd.DataFrame(report).T.round(3)
        st.dataframe(report_df, use_container_width=True)

    # ROC Curve
    col3, col4 = st.columns(2)
    with col3:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines", name=f"ROC (AUC = {roc_auc:.3f})",
            line=dict(color="#4C72B0", width=2),
        ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(color="grey", dash="dash"), name="Random",
        ))
        fig.update_layout(
            title=f"ROC Curve (AUC = {roc_auc:.3f})",
            xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
            height=380, margin=dict(t=40, b=30),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Precision-Recall Curve
    with col4:
        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=rec_curve, y=prec_curve, mode="lines",
            line=dict(color="#DD8452", width=2),
        ))
        fig.update_layout(
            title="Precision-Recall Curve",
            xaxis_title="Recall", yaxis_title="Precision",
            height=380, margin=dict(t=40, b=30),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Threshold impact chart
    st.subheader("Threshold Impact")
    thresholds = np.arange(0.1, 0.95, 0.05)
    impact_rows = []
    for t in thresholds:
        yp = (y_prob >= t).astype(int)
        impact_rows.append({
            "Threshold": round(t, 2),
            "Accuracy": accuracy_score(y_test, yp),
            "Precision": precision_score(y_test, yp, zero_division=0),
            "Recall": recall_score(y_test, yp, zero_division=0),
        })
    impact_df = pd.DataFrame(impact_rows)
    fig = px.line(
        impact_df.melt(id_vars="Threshold", var_name="Metric", value_name="Score"),
        x="Threshold", y="Score", color="Metric",
        title="Metric vs Classification Threshold",
        color_discrete_sequence=px.colors.qualitative.Set1,
    )
    fig.add_vline(x=threshold, line_dash="dash", line_color="black",
                  annotation_text=f"Current: {threshold:.2f}")
    fig.update_layout(height=380, margin=dict(t=40, b=30))
    st.plotly_chart(fig, use_container_width=True)

    # Decision boundary
    st.subheader("Decision Boundary")
    if len(features) >= 2:
        all_features = features
        if len(features) > 2:
            feat_options = features
            col_a, col_b = st.columns(2)
            f1 = col_a.selectbox("X-axis feature", feat_options, index=0, key="db_f1")
            f2 = col_b.selectbox("Y-axis feature", feat_options, index=1, key="db_f2")
        else:
            f1, f2 = features[0], features[1]

        _render_decision_boundary(model, X_train, features, f1, f2, target, threshold)

    st.info(
        "💡 **Business context:** ROC-AUC measures overall discrimination ability regardless of threshold. "
        "Precision matters when false positives are costly (e.g., fraud alerts). "
        "Recall matters when false negatives are costly (e.g., missing a disease). "
        "Choose your threshold based on the business cost of each error type."
    )

    return model, threshold


def _render_decision_boundary(model, X_train, all_features, f1, f2, target, threshold):
    fi1 = all_features.index(f1)
    fi2 = all_features.index(f2)

    x_min, x_max = X_train[:, fi1].min() - 1, X_train[:, fi1].max() + 1
    y_min, y_max = X_train[:, fi2].min() - 1, X_train[:, fi2].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))

    # Fill other features with mean
    grid_input = np.zeros((xx.ravel().shape[0], len(all_features)))
    means = X_train.mean(axis=0)
    for j in range(len(all_features)):
        grid_input[:, j] = means[j]
    grid_input[:, fi1] = xx.ravel()
    grid_input[:, fi2] = yy.ravel()

    Z = model.predict_proba(grid_input)[:, 1].reshape(xx.shape)

    fig = go.Figure()
    fig.add_trace(go.Contour(
        x=np.linspace(x_min, x_max, 200),
        y=np.linspace(y_min, y_max, 200),
        z=Z, colorscale="RdBu_r", opacity=0.7,
        contours=dict(start=0, end=1, size=0.05),
        showscale=True, colorbar=dict(title="P(class=1)"),
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="black", opacity=0.3)
    fig.update_layout(
        title=f"Decision Boundary: {f1} vs {f2}",
        xaxis_title=f1, yaxis_title=f2,
        height=420, margin=dict(t=40, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)
    if len(all_features) > 2:
        st.caption("Other features held at their training-set mean.")
