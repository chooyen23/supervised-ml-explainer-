import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import io
import statsmodels.api as sm


def render_predictor(algo, model, scaler, features, target, X_train, y_train, threshold=0.5):
    """Render Step 6: Predict New Data."""
    st.header("🎯 Step 6: Predict New Data")

    st.info(
        "💡 **What's happening here:** You can now use the trained model to predict outcomes for new, "
        "unseen data. Enter values for each feature and click Predict. "
        "**Why it matters:** This is the point of the whole exercise — applying a trained model to real decisions. "
        "**What to look for (limitations):** Predictions outside the training data range (extrapolation) "
        "are less reliable. The model captures patterns in historical data, not future causal relationships."
    )

    tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction (CSV)"])

    with tab1:
        st.subheader("Enter Feature Values")
        input_vals = {}
        cols = st.columns(min(3, len(features)))
        for i, feat in enumerate(features):
            with cols[i % len(cols)]:
                input_vals[feat] = st.number_input(feat, value=0.0, key=f"pred_{feat}")

        st.subheader("Input Summary")
        st.dataframe(pd.DataFrame([input_vals]), use_container_width=True)

        if st.button("Predict", type="primary"):
            raw = np.array([[input_vals[f] for f in features]])
            scaled = scaler.transform(raw)

            if algo == "Multiple Linear Regression":
                pred = model.predict(scaled)[0]
                st.success(f"**Predicted {target}:** {pred:,.4f}")

                # Confidence interval via statsmodels OLS prediction
                try:
                    X_sm = sm.add_constant(
                        np.vstack([
                            np.zeros((1, X_train.shape[1])),  # dummy for const stability
                            scaled
                        ])
                    )
                    ols_model = sm.OLS(
                        np.append(np.zeros(1), y_train[:1]),
                        sm.add_constant(
                            np.vstack([np.zeros((1, X_train.shape[1])), X_train[:1]])
                        )
                    )
                    # Use proper OLS for CI
                    X_sm_train = sm.add_constant(X_train)
                    ols_fit = sm.OLS(y_train, X_sm_train).fit()
                    pred_frame = ols_fit.get_prediction(sm.add_constant(scaled, has_constant="add"))
                    ci = pred_frame.conf_int(alpha=0.05)
                    st.info(f"💡 **95% Confidence Interval:** [{ci[0, 0]:,.2f}, {ci[0, 1]:,.2f}]")
                except Exception:
                    pass

            else:
                prob = model.predict_proba(scaled)[0, 1]
                label = int(prob >= threshold)
                st.success(f"**Predicted Class:** {label} | **Probability (class=1):** {prob:.4f}")

                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%"},
                    title={"text": f"P({target}=1)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#4C72B0"},
                        "steps": [
                            {"range": [0, threshold * 100], "color": "#d4efdf"},
                            {"range": [threshold * 100, 100], "color": "#fadbd8"},
                        ],
                        "threshold": {
                            "line": {"color": "black", "width": 3},
                            "thickness": 0.8,
                            "value": threshold * 100,
                        },
                    },
                ))
                fig.update_layout(height=300, margin=dict(t=20, b=20))
                st.plotly_chart(fig, use_container_width=True)
                st.caption(f"Red zone = classified as class 1 (threshold = {threshold:.2f})")

    with tab2:
        st.subheader("Upload a CSV for Batch Prediction")
        st.caption(f"CSV must have columns: {', '.join(features)}")

        batch_file = st.file_uploader("Upload CSV", type=["csv"], key="batch_upload")
        if batch_file:
            try:
                batch_df = pd.read_csv(batch_file)
                missing_cols = [f for f in features if f not in batch_df.columns]
                if missing_cols:
                    st.error(f"Missing columns: {missing_cols}")
                else:
                    raw_batch = batch_df[features].values
                    scaled_batch = scaler.transform(raw_batch)

                    if algo == "Multiple Linear Regression":
                        preds = model.predict(scaled_batch)
                        batch_df[f"predicted_{target}"] = preds.round(4)
                    else:
                        probs = model.predict_proba(scaled_batch)[:, 1]
                        labels = (probs >= threshold).astype(int)
                        batch_df["predicted_probability"] = probs.round(4)
                        batch_df[f"predicted_{target}"] = labels

                    st.dataframe(batch_df, use_container_width=True)

                    csv_bytes = batch_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download Predictions as CSV",
                        data=csv_bytes,
                        file_name="predictions.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(f"Error processing file: {e}")
