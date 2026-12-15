# 🌴 FFB Quality Predictor

**Machine Learning-Based Prediction of FFB Rejection and Free Fatty Acid Levels in Palm Oil Supply Chain Logistics**

BSD3523 Machine Learning · Group Project · Team: _[team name]_

🔗 **Live app:** (https://ffb-quality-predictor.streamlit.app/)

---

## What it does

Estate managers enter a planned truck trip (block, mill, truck, timing, rainfall, expected mill queue).
The app predicts the **Free Fatty Acid (FFA %)** of the load when it reaches the mill, shows a
**rejection risk level**, and suggests which change (leaving earlier, a shorter queue, and so on) would lower FFA the most.

| Page | Content |
|---|---|
| Predict | Trip input form, predicted FFA %, rejection risk, what-if scenarios |
| Insights | Key EDA charts from the trip data |
| Model results | Evaluation metrics and predicted vs actual plot |
| About | Problem, ESG link, dataset, limitations |

## Repository structure

```
ffb-quality-app/
├── app.py                 # Streamlit app
├── features.py            # Shared feature engineering (used by app and training)
├── train_placeholder.py   # Trains the prototype model
├── data/                  # Source CSVs from the lecturer's dataset
├── models/
│   ├── ffa_model.joblib   # Trained FFA pipeline (preprocessing + model)
│   └── model_info.json    # Metrics shown on the Model results page
├── .streamlit/config.toml # App theme
└── requirements.txt
```

## Run locally

```bash
git clone https://github.com/Misznena77/Project-ML-.git
cd Project-ML-
pip install -r requirements.txt
python train_placeholder.py   # only needed if models/ffa_model.joblib is missing
streamlit run app.py
```

The app opens at http://localhost:8501.

## Deployment (Streamlit Community Cloud)

1. Push the repo to GitHub (the `main` branch).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, pick the repo, branch `main` and main file `app.py`.
4. Click **Deploy**. Streamlit Cloud installs everything in `requirements.txt`.

## Swapping in the final model

The ML Engineer's final model must be saved as a **full sklearn Pipeline** (preprocessing + model) with:

```python
joblib.dump(pipeline, "models/ffa_model.joblib")
```

It must accept a DataFrame with the columns listed in `features.FEATURES`. If a rejection classifier is
also exported as `models/reject_model.joblib`, the app shows its probability automatically.
Keep the `scikit-learn` version in `requirements.txt` the same as the one used for training.

## Dataset

Synthetic FFB collection logistics dataset (Pahang, Malaysia, Oct 2025 to Sep 2026):
9,748 trips, 60 blocks, 5 mills, 30 trucks. Source: https://github.com/ajueramli-boop/machinelearningGP

## Team

| Name | Role |
|---|---|
| Shakila | Team Leader |
| Hafiz | Data Engineer |
| Vasanth | Data Analyst |
| Iman Iskandar | Machine Learning Engineer |
| Aina Najiha | System Developer |
