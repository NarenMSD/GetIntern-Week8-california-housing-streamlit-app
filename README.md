# California Real Estate Property Price Predictor — Live Streamlit ML Web App

> **Week 8 Capstone Milestone (from Week 7 Regression) — 8-Week Practical Data Science & Machine Learning Internship (GetIntern.in)**

An interactive regression web application built with **scikit-learn**, **joblib**, and **Streamlit**, deploying the **Random Forest Regressor** from Week 7 on the **California Housing** dataset (`Test R² = 0.8048`, `MAE = $32,768`).

---

## Live Application

- **Live Streamlit App:** `[Add your deployed https://<your-app-name>.streamlit.app URL here after deploying]`

### App Screenshot

> Replace `screenshot.png` below after capturing a screenshot of your deployed Streamlit app:

![Real Estate Price Predictor Streamlit App](screenshot.png)

---

## Project Overview

In **Week 7**, a baseline Linear Regression (`R² = 0.5758`) and a Random Forest Regressor (`R² = 0.8051`) were benchmarked on `20,640` California census block-group records across `8` numeric features. In **Week 8**, the Random Forest model is tuned slightly (`max_depth=18`, `min_samples_leaf=2`) and serialized with `joblib.dump(..., compress=3)` so `model.pkl` shrinks from `138 MB` to **`15.54 MB`** for effortless GitHub + Streamlit Community Cloud deployment while preserving **`0.8048`** Test R².

---

## Model Details & Performance

- **Algorithm:** `RandomForestRegressor(n_estimators=100, max_depth=18, min_samples_leaf=2, random_state=42)`
- **Dataset:** `sklearn.datasets.fetch_california_housing(as_frame=True)` (`16,512` train / `4,128` test)
- **Serialization:** `joblib.dump(model, "model.pkl", compress=3)` (`15.54 MB`)

| Metric | Value |
| :--- | :---: |
| **Train R²** | `0.9557` |
| **Test R²** | **`0.8048`** |
| **Train–Test Gap** | `0.1508` |
| **MAE ($100k / USD)** | `0.3277` (**`$32,768`**) |
| **RMSE ($100k)** | `0.5057` |

---

## Repository Structure

```text
.
├── Week8_Real_Estate_Deployment_Colab.ipynb   # Google Colab training, compression & serialization notebook
├── app.py                                     # Interactive Streamlit app (preset dropdown + 8 sliders)
├── model.pkl                                  # Compressed Random Forest model (joblib, 15.54 MB)
├── requirements.txt                           # Python dependencies for Streamlit Community Cloud
├── screenshot.png                             # Screenshot of live Streamlit interface (add after deploy)
└── README.md                                  # Portfolio documentation
```

---

## How to Run Locally

```bash
# 1. Clone this repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## Built With

- **Python** • **scikit-learn** • **joblib** • **pandas** • **Streamlit** • **Google Colab** • **Streamlit Community Cloud**
