# Electricity Demand Forecast (PJM)

A Streamlit app that fetches live hourly electricity demand for the PJM region from the EIA API and forecasts the coming hours with the XGBoost model from the notebook.

## Files
- `app.py`: the Streamlit app
- `requirements.txt`: packages
- `.streamlit/config.toml`: light theme
- `xgb_model.pkl`: the trained model saved at the end of the notebook (add it next to `app.py`)

## How the real-time data is fetched
1. The app calls the EIA Open Data API (`electricity/rto/region-data`) for the hourly demand of PJM, for the last N days chosen in the sidebar.
2. Results are read page by page, 5,000 rows per request.
3. The values are cleaned with the same outlier rule as the notebook, then cached for 10 minutes. The "Refresh live data" button clears the cache.
4. The model predicts the past hours, to measure the error on live data, and the coming hours, to show the forecast.

## API key
Never put the key in the code. On Streamlit Community Cloud, open the app settings, go to Secrets and add:

```
EIA_API_KEY = "your key"
```

Locally, create `.streamlit/secrets.toml` with the same line, or type the key in the sidebar.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
