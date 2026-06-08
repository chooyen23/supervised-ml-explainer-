# CLAUDE.md — Supervised ML Explainer Webapp

## Project Overview

A **Streamlit-based educational web application** for demonstrating supervised machine learning
to educators and instructors. Covers two algorithms:

- **Multiple Linear Regression** — continuous target variable
- **Logistic Regression** — binary classification target variable

The app is **explanatory-first**: every step narrates what is happening and why, using
plain-English interpretations alongside visualisations. It is designed for classroom demo use.

---

## Project Structure

```
ml-explainer/
│
├── app.py                  # Main Streamlit entry point
├── requirements.txt        # Python dependencies
│
├── modules/
│   ├── __init__.py
│   ├── data_loader.py      # CSV upload and validation
│   ├── eda.py              # Descriptive stats + plots
│   ├── preprocessing.py    # Train/test split, scaling
│   ├── linear_model.py     # Multiple linear regression logic
│   ├── logistic_model.py   # Logistic regression logic
│   ├── diagnostics.py      # Assumptions checks (VIF, residuals, etc.)
│   ├── visualisations.py   # All chart rendering functions
│   └── predictor.py        # New-data prediction interface
│
├── sample_data/
│   ├── linear_sample.csv   # Sample dataset for linear regression demo
│   └── logistic_sample.csv # Sample dataset for logistic regression demo
│
└── CLAUDE.md               # This file
```

---

## Dependencies (`requirements.txt`)

```
streamlit>=1.35.0
pandas>=2.0.0
numpy>=1.26.0
scikit-learn>=1.4.0
matplotlib>=3.8.0
seaborn>=0.13.0
statsmodels>=0.14.0
plotly>=5.20.0
scipy>=1.12.0
```

---

## App Flow — Step by Step

The app uses a **sidebar stepper** to guide users through 6 phases.
Each phase renders in the main panel with a narrative header and explanation block.

### Step 1 — Upload Data (`data_loader.py`)

- Accept CSV file via `st.file_uploader`
- Validate: non-empty, at least 2 columns, no fully-null columns
- Show a preview of the first 10 rows with `st.dataframe`
- Show basic shape info: rows, columns, dtypes
- Display a colour-coded null-value heatmap (flag columns with >10% missing)
- **Narrative block**: explain what a clean dataset looks like and why it matters

### Step 2 — Variable Selection (`app.py` + `preprocessing.py`)

- Dropdown to select **algorithm**: Multiple Linear Regression or Logistic Regression
- Dropdown to select **target variable (y)** from column list
  - For logistic: validate that y has exactly 2 unique values; warn if not binary
- Multi-select to choose **feature columns (X)**
  - Exclude y automatically
  - Warn if categorical columns are included (not auto-encoded — instruct user to use numeric data)
- Slider to set **train/test split ratio** (default 80/20)
- **Narrative block**: explain the difference between features and target; explain what train/test split does

### Step 3 — Exploratory Data Analysis (`eda.py`, `visualisations.py`)

Run and display all of the following:

#### Descriptive Statistics
- `df.describe()` rendered as a styled table
- For logistic: class balance bar chart with percentage labels; flag imbalance if minority class < 30%

#### Univariate Plots
- Histogram for each selected feature (with KDE overlay)
- For logistic target: bar chart of class counts

#### Multivariate Plots
- **Pairplot** (seaborn) of all selected features + target, colour-coded by target for logistic
- **Correlation heatmap** of features (annotated with r values)

#### For Logistic Only
- Box plots of each feature grouped by target class

- **Narrative block**: guide the instructor on what to look for — skew, outliers, multicollinearity signals, class imbalance

### Step 4 — Model Configuration & Training

#### Multiple Linear Regression (`linear_model.py`)
- No threshold needed
- Fit `sklearn.linear_model.LinearRegression` + mirror with `statsmodels.OLS` for p-values
- Display:
  - Coefficient table: Feature | Coefficient | Interpretation (plain English)
  - Intercept value with explanation
  - R², Adjusted R², RMSE, MAE on test set
  - **Assumptions checks** (`diagnostics.py`):
    - VIF table for multicollinearity (flag VIF > 5 with ⚠️, > 10 with 🔴)
    - Residuals vs Fitted plot
    - Q-Q plot of residuals
    - Scale-Location plot
  - **Narrative block**: interpret each coefficient in plain English
    (e.g. "For every 1-unit increase in X, Y increases by β, holding all else constant")

#### Logistic Regression (`logistic_model.py`)
- **Threshold slider**: default 0.5, range 0.1–0.9, step 0.05
  - Re-evaluate predictions live when threshold changes (no full retraining)
- Fit `sklearn.linear_model.LogisticRegression`
- Display:
  - Coefficient table: Feature | Coefficient | Odds Ratio (exp(β)) | Interpretation
  - Intercept with explanation
  - **Assumptions checks** (`diagnostics.py`):
    - VIF table (same as linear)
    - Log-loss on test set
    - Hosmer-Lemeshow goodness-of-fit (via statsmodels or manual implementation)
  - **Narrative block**: explain odds ratios in plain English
    (e.g. "A 1-unit increase in X multiplies the odds of the outcome by OR")

### Step 5 — Model Evaluation & Visualisations (`visualisations.py`)

#### Multiple Linear Regression
- Actual vs Predicted scatter plot (test set)
- Residuals histogram
- Feature importance bar chart (standardised coefficients)

#### Logistic Regression
- **Confusion Matrix** — colour-coded heatmap with TP/TN/FP/FN labels
- **Classification report**: Precision, Recall, F1, Accuracy — rendered as styled table
- **ROC Curve** with AUC score annotated
- **Precision-Recall Curve**
- **Decision Boundary plot** (2D):
  - If exactly 2 features selected: show full 2D boundary mesh
  - If >2 features: allow user to pick 2 features to plot boundary, others held at mean
- Threshold impact chart: show how Accuracy, Precision, Recall change across thresholds (0.1–0.9)
- **Narrative block**: explain what each metric means for a business decision context

### Step 6 — Predict New Data (`predictor.py`)

- Dynamic form: one `st.number_input` per selected feature (labelled with column name)
- Show the entered values as a summary row before predicting
- On "Predict" button click:
  - **Linear**: show predicted value with confidence interval (from statsmodels OLS)
  - **Logistic**: show predicted probability + class label at selected threshold
    - Visualise probability as a gauge or progress bar
- Allow user to input multiple rows via a mini CSV upload (same columns as features)
  - Return predictions as a downloadable CSV
- **Narrative block**: reinforce what the prediction means and its limitations

---

## UI/UX Design Guidelines

- **Sidebar**: algorithm selector + step progress indicator (use `st.sidebar`)
- **Section headers**: use `st.header` with emoji for each step
  (e.g. `📁 Step 1: Upload Data`, `🔍 Step 3: Explore Data`)
- **Narrative blocks**: render using `st.info()` boxes with 💡 icon — keeps explanations
  visually distinct from results
- **Warnings**: use `st.warning()` for data quality issues (nulls, imbalance, high VIF)
- **Errors**: use `st.error()` with actionable fix instructions
- **Expandable sections**: wrap raw outputs (full OLS summary, raw dataframes) in
  `st.expander("Show full output")` to avoid overwhelming the screen
- **Colour scheme**: use Streamlit default theme; do not hardcode dark/light colours
- **Session state**: use `st.session_state` to persist uploaded data, variable selections,
  and trained model across reruns without requiring re-upload

---

## Narrative & Explanation Standards

Every step must include a `st.info()` block that covers:

1. **What is happening** — plain English description of the computation
2. **Why it matters** — business or academic relevance
3. **What to look for** — instructor cues for classroom discussion

Coefficient interpretations must always follow this template:

- **Linear**: "A 1-unit increase in `[feature]` is associated with a `[β]` unit
  `increase/decrease` in `[target]`, holding all other variables constant."
- **Logistic**: "A 1-unit increase in `[feature]` multiplies the odds of `[target=1]`
  by `[exp(β)]` (i.e. a `[%]` increase/decrease in odds)."

---

## Sample Datasets

Provide two built-in sample datasets selectable from the sidebar (in addition to CSV upload):

| Dataset | Algorithm | Description |
|---|---|---|
| `linear_sample.csv` | Multiple Linear Regression | House price prediction (size, rooms, age, distance) |
| `logistic_sample.csv` | Logistic Regression | Loan default prediction (income, credit score, debt ratio, employed) |

Generate these programmatically on first run if not present.

---

## Error Handling Rules

| Condition | Behaviour |
|---|---|
| CSV has non-numeric features selected | `st.error` — instruct to encode or remove |
| Target has >2 classes for logistic | `st.error` — must be binary |
| Fewer than 20 rows after cleaning | `st.warning` — results unreliable |
| Perfect multicollinearity (VIF = inf) | `st.error` — drop one of the correlated features |
| Model fails to converge (logistic) | `st.warning` — suggest increasing max_iter or scaling features |

---

## Development Notes for Claude Code

- Build **module by module** — start with `data_loader.py`, then `eda.py`, then models
- Each module should have a single public function called from `app.py`
  (e.g. `render_eda(df, features, target, algo)`)
- All plots must be rendered with **Plotly** (not matplotlib) for interactivity in Streamlit,
  except pairplot which uses seaborn — save to buffer and display with `st.image`
- Use `@st.cache_data` on data loading and `@st.cache_resource` on model training
- Test with both sample datasets before considering a module complete
- Prioritise **clarity of code over brevity** — this codebase may be read by students

---

## Out of Scope (Do Not Build)

- Multi-class classification
- Feature encoding / categorical handling
- Regularisation parameter tuning (Ridge, Lasso)
- Cross-validation (keep it simple for classroom demo)
- Authentication or user accounts
- Database persistence

---

## Suggested Build Order for Claude Code

1. `requirements.txt` + `app.py` skeleton with sidebar and session state
2. `data_loader.py` + Step 1 UI
3. `eda.py` + `visualisations.py` + Step 3 UI
4. `linear_model.py` + `diagnostics.py` + Step 4/5 UI (linear)
5. `logistic_model.py` + Step 4/5 UI (logistic) with threshold slider
6. `predictor.py` + Step 6 UI
7. Sample datasets generation script
8. End-to-end test with both sample datasets
