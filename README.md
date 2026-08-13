# NSE Financial Outlook Dashboard

This Streamlit dashboard deploys the models selected in Research Question 4 of the modelling notebook:

- Ridge regression forecasts next-year return on assets (ROA).
- Logistic regression estimates the probability of a next-year negative-net-income proxy.

The notebook's random-forest alternatives did not meet its prespecified practical and statistical selection criteria, so they are not deployed.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. The dashboard reads the processed CSV from `data/processed/` and retrains the deterministic pipelines when the app starts.

## Deploy with Streamlit Community Cloud

1. Push this repository, including `app.py`, `src/`, `requirements.txt`, and `data/processed/`, to GitHub.
2. In Streamlit Community Cloud, select **Create app**, choose the repository and `main` branch, and set the main file path to `app.py`.
3. Deploy. Community Cloud installs the dependencies listed in `requirements.txt` automatically.

## Interpretation

Predictions are decision-support estimates from a small historical panel of 20 Kenyan listed companies. The classification model's target is a next-year loss proxy, not bankruptcy, default, or investment advice.