import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def render_variable_selection(df: pd.DataFrame):
    """Render Step 2: Variable Selection. Returns (algo, target, features, split_ratio) or Nones."""
    st.header("⚙️ Step 2: Configure Variables")

    st.info(
        "💡 **What's happening here:** We choose which column we want to predict (the target) "
        "and which columns to use as inputs (the features). We also decide how to split data "
        "into a training set and a test set. "
        "**Why it matters:** The model learns from training data; the test set simulates unseen data "
        "so we can evaluate real-world performance. "
        "**What to look for:** Make sure all selected features are numeric — the app does not handle "
        "categorical encoding."
    )

    algo = st.selectbox(
        "Algorithm",
        ["Multiple Linear Regression", "Logistic Regression"],
    )

    all_cols = df.columns.tolist()
    target = st.selectbox("Target variable (y)", all_cols)

    feature_options = [c for c in all_cols if c != target]
    features = st.multiselect(
        "Feature columns (X)",
        feature_options,
        default=feature_options,
    )

    split_ratio = st.slider(
        "Training set size (%)", min_value=50, max_value=90, value=80, step=5
    ) / 100

    if not features:
        st.error("Select at least one feature column.")
        return algo, None, None, split_ratio

    # Warn non-numeric features
    non_numeric = [f for f in features if not pd.api.types.is_numeric_dtype(df[f])]
    if non_numeric:
        st.error(
            f"Non-numeric columns selected: {non_numeric}. "
            "Please encode or remove them before proceeding."
        )
        return algo, None, None, split_ratio

    if not pd.api.types.is_numeric_dtype(df[target]):
        st.error(f"Target column '{target}' must be numeric.")
        return algo, None, None, split_ratio

    # Logistic: validate binary target
    if algo == "Logistic Regression":
        unique_vals = df[target].dropna().unique()
        if len(unique_vals) != 2:
            st.error(
                f"Logistic Regression requires a binary target. "
                f"'{target}' has {len(unique_vals)} unique values: {sorted(unique_vals)}"
            )
            return algo, None, None, split_ratio

    st.success(
        f"**Algorithm:** {algo} | **Target:** {target} | "
        f"**Features:** {len(features)} selected | "
        f"**Split:** {int(split_ratio*100)}% train / {int((1-split_ratio)*100)}% test"
    )

    return algo, target, features, split_ratio


def prepare_data(df: pd.DataFrame, features: list, target: str, split_ratio: float):
    """Split and scale data. Returns (X_train, X_test, y_train, y_test, scaler)."""
    subset = df[features + [target]].dropna()

    if len(subset) < 20:
        st.warning("⚠️ Fewer than 20 rows after removing missing values. Results may be unreliable.")

    X = subset[features].values
    y = subset[target].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=1 - split_ratio, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, subset
