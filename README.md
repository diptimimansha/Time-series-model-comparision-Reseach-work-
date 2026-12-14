# HDFC Bank Stock Price Forecasting: ARIMA vs XGBoost vs LSTM

## 📌 Project Overview
This research project focuses on forecasting HDFC Bank's stock closing prices using three time-series forecasting models: **ARIMA, XGBoost, and LSTM**.

The study uses approximately 11 years of historical stock market data (January 2015 – January 2026), obtained from Yahoo Finance, to compare the predictive performance of traditional statistical, machine learning, and deep learning approaches.

## 🎯 Objectives
- Perform Exploratory Data Analysis (EDA) on historical HDFC Bank stock data.
- Analyse stock price trends, returns, trading volume, and volatility.
- Implement ARIMA, XGBoost, and LSTM forecasting models.
- Compare model performance using RMSE and MAE.
- Identify the most effective forecasting approach.

## 📊 Dataset
- **Company:** HDFC Bank Limited
- **Ticker:** HDFCBANK.NS
- **Source:** Yahoo Finance (yfinance)
- **Period:** January 2015 – January 2026
- **Observations:** 2,735 trading days
- **Features:** Open, High, Low, Close, and Volume

## 🛠️ Technologies Used
- Python
- Pandas, NumPy
- Matplotlib
- Scikit-learn
- Statsmodels, pmdarima
- XGBoost
- PyTorch
- Streamlit

## 🤖 Models Implemented
1. **ARIMA:** Statistical time-series forecasting.
2. **XGBoost:** Machine learning model using lag-based features.
3. **LSTM:** Deep learning model for capturing sequential patterns.

## 📈 Model Performance

| Model | RMSE (₹) | MAE (₹) |
|---|---:|---:|
| ARIMA | 120.73 | 110.41 |
| XGBoost | 26.97 | 21.86 |
| LSTM | **15.78** | **12.30** |

**Key Finding:** LSTM achieved the best forecasting performance, followed by XGBoost and ARIMA, based on the reported test-set results.

## 📉 Key Insights
- HDFC Bank demonstrated a long-term upward price trend.
- COVID-19 introduced significant volatility.
- LSTM captured price movements more effectively than the other models.
- XGBoost provided a computationally efficient alternative.
- ARIMA struggled to capture long-term non-linear price movements.

## 🚀 Interactive Dashboard
The project also includes a Streamlit application (`model_comparison.py`) that allows users to:
- Visualise historical stock prices.
- Run all three forecasting models.
- Compare actual and predicted prices.
- Evaluate RMSE and MAE.
- Analyse model residuals.

## 🔮 Future Scope
- Incorporate macroeconomic and fundamental indicators.
- Explore hybrid ARIMA-LSTM models.
- Extend forecasting to other banking stocks.
- Integrate news sentiment and alternative data.

*Disclaimer: This project is intended for academic and research purposes only. Stock price forecasts should not be considered financial advice.*
