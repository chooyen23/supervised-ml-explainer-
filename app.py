import streamlit as st
from modules.data_loader import render_data_loader
from modules.preprocessing import render_variable_selection, prepare_data
from modules.eda import render_eda
from modules.linear_model import render_linear_model
from modules.logistic_model import render_logistic_model
from modules.predictor import render_predictor

st.set_page_config(
    page_title="Supervised ML Explainer",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

STEPS = [
    "📁 Upload Data",
    "⚙️ Configure Variables",
    "🔍 Explore Data",
    "🧮 Train Model",
    "📊 Evaluate Model",
    "🎯 Predict",
]

# --- Sidebar ---
with st.sidebar:
    st.title("🤖 ML Explainer")
    st.caption("Supervised Machine Learning — Step by Step")
    st.divider()

    step = st.radio("Progress", STEPS, key="step_radio")
    current_step = STEPS.index(step)

    st.divider()
    st.caption(
        "This app walks through the full supervised ML pipeline: "
        "data upload → exploration → model training → evaluation → prediction."
    )

    st.divider()
    st.caption("© foocy 2026")

# --- Session State Initialisation ---
for key in ["df", "algo", "target", "features", "split_ratio",
            "X_train", "X_test", "y_train", "y_test", "scaler",
            "subset_df", "linear_model", "logistic_model", "threshold"]:
    if key not in st.session_state:
        st.session_state[key] = None

if st.session_state.threshold is None:
    st.session_state.threshold = 0.5

# ============================================================
# Step 1: Upload Data
# ============================================================
if current_step == 0:
    df = render_data_loader()
    if df is not None:
        st.session_state.df = df
        # Reset downstream state when new data is loaded
        for key in ["algo", "target", "features", "split_ratio",
                    "X_train", "X_test", "y_train", "y_test", "scaler",
                    "subset_df", "linear_model", "logistic_model"]:
            st.session_state[key] = None

        st.success("Data loaded. Proceed to ⚙️ Configure Variables in the sidebar.")

# ============================================================
# Step 2: Configure Variables
# ============================================================
elif current_step == 1:
    if st.session_state.df is None:
        st.warning("Please upload or select a dataset first (Step 1).")
    else:
        algo, target, features, split_ratio = render_variable_selection(st.session_state.df)
        st.session_state.algo = algo
        st.session_state.target = target
        st.session_state.features = features
        st.session_state.split_ratio = split_ratio

        if target and features:
            result = prepare_data(
                st.session_state.df, features, target, split_ratio
            )
            (st.session_state.X_train, st.session_state.X_test,
             st.session_state.y_train, st.session_state.y_test,
             st.session_state.scaler, st.session_state.subset_df) = result

            n_train = len(st.session_state.y_train)
            n_test = len(st.session_state.y_test)
            st.info(f"Data split: {n_train} training rows, {n_test} test rows.")
            st.success("Variables configured. Proceed to 🔍 Explore Data.")

# ============================================================
# Step 3: Explore Data
# ============================================================
elif current_step == 2:
    if st.session_state.df is None or st.session_state.features is None:
        st.warning("Complete Steps 1 and 2 first.")
    else:
        render_eda(
            st.session_state.df,
            st.session_state.features,
            st.session_state.target,
            st.session_state.algo,
        )

# ============================================================
# Steps 4 & 5: Train + Evaluate Model
# ============================================================
elif current_step in (3, 4):
    if st.session_state.X_train is None:
        st.warning("Complete Steps 1 and 2 first.")
    else:
        algo = st.session_state.algo
        features = st.session_state.features
        target = st.session_state.target

        if algo == "Multiple Linear Regression":
            model, ols = render_linear_model(
                st.session_state.X_train,
                st.session_state.X_test,
                st.session_state.y_train,
                st.session_state.y_test,
                features,
                target,
                st.session_state.subset_df,
            )
            st.session_state.linear_model = model

        else:
            model, threshold = render_logistic_model(
                st.session_state.X_train,
                st.session_state.X_test,
                st.session_state.y_train,
                st.session_state.y_test,
                features,
                target,
            )
            st.session_state.logistic_model = model
            st.session_state.threshold = threshold

# ============================================================
# Step 6: Predict
# ============================================================
elif current_step == 5:
    algo = st.session_state.algo
    scaler = st.session_state.scaler
    features = st.session_state.features
    target = st.session_state.target
    model = (
        st.session_state.linear_model
        if algo == "Multiple Linear Regression"
        else st.session_state.logistic_model
    )

    if model is None or scaler is None:
        st.warning("Train the model in Steps 4/5 before predicting.")
    else:
        render_predictor(
            algo=algo,
            model=model,
            scaler=scaler,
            features=features,
            target=target,
            X_train=st.session_state.X_train,
            y_train=st.session_state.y_train,
            threshold=st.session_state.threshold,
        )
