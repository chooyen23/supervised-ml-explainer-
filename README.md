# Supervised ML Explainer

An interactive Streamlit web app for demonstrating supervised machine learning to educators and students. Designed for classroom use — every step narrates what is happening, why it matters, and what to look for.

---

## Algorithms Covered

| Algorithm | Use Case | Target Variable |
|---|---|---|
| Multiple Linear Regression | Predict a continuous value | Numeric (e.g. price, score) |
| Logistic Regression | Predict a binary outcome | Binary (0/1) |

---

## App Flow

The app guides users through 6 steps via a sidebar navigator:

1. **Upload Data** — Upload a CSV or choose a built-in sample dataset. Validates for nulls and non-numeric columns.
2. **Configure Variables** — Select algorithm, target variable, feature columns, and train/test split ratio.
3. **Explore Data** — Descriptive statistics, histograms, correlation heatmap, pairplot, and class balance check.
4. **Train Model** — Fit the model, view coefficients with plain-English interpretations, and run assumption checks (VIF, residual plots, Hosmer-Lemeshow).
5. **Evaluate Model** — Metrics, visualisations (ROC, Precision-Recall, confusion matrix), and — for logistic regression — an interactive threshold slider that shows the impact on Accuracy, Precision, Recall, and F1 in real time.
6. **Predict** — Enter values manually or upload a CSV for batch predictions. Download results.

---

## Sample Datasets

Two built-in datasets are included (auto-generated on first run):

| Dataset | Algorithm | Description | Rows |
|---|---|---|---|
| House Prices | Linear Regression | Predict price from size, rooms, age, distance | 200 |
| Loan Default | Logistic Regression | Predict default from income, credit score, debt ratio, employment | 300 |

---

## Setup

**Requirements:** Python 3.10+

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## Project Structure

```
ml-explainer/
├── app.py                  # Main entry point and sidebar navigation
├── requirements.txt
├── modules/
│   ├── data_loader.py      # CSV upload, validation, null heatmap, sample data generation
│   ├── preprocessing.py    # Variable selection UI, train/test split, StandardScaler
│   ├── eda.py              # Descriptive stats, histograms, pairplot, correlation heatmap
│   ├── linear_model.py     # Linear regression training, coefficients, R², residual plots
│   ├── logistic_model.py   # Logistic regression, odds ratios, ROC, threshold slider
│   ├── diagnostics.py      # VIF table, Q-Q plot, Scale-Location, Hosmer-Lemeshow
│   └── predictor.py        # Single and batch prediction interface
└── sample_data/
    ├── linear_sample.csv
    └── logistic_sample.csv
```

---

## Dependencies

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

## Design Decisions

- **Explanatory-first:** Every step includes a narrative block explaining what is computed, why it matters, and what instructors should highlight.
- **Plotly for interactivity:** All charts except the seaborn pairplot use Plotly so they are zoomable and hoverable inside Streamlit.
- **No categorical encoding:** The app is intentionally scoped to numeric features to keep the pipeline transparent for beginners.
- **Threshold slider (logistic):** Positioned inline with metrics so students immediately see how Precision, Recall, and F1 change as the threshold moves.
- **Session state:** Uploaded data, variable selections, and trained models persist across reruns without requiring re-upload.

---

## Out of Scope

- Multi-class classification
- Feature encoding / categorical handling
- Regularisation tuning (Ridge, Lasso)
- Cross-validation
- Authentication or data persistence
