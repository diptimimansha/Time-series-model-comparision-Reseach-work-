import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="HDFC Bank Stock Price Model Comparison",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🏦 HDFC Bank Stock Price Forecasting: Model Comparison")
st.markdown("---")

# Sidebar for controls
st.sidebar.header("⚙️ Model Configuration")

# Model parameters
st.sidebar.subheader("Training Parameters")
run_models = st.sidebar.button("🚀 Run Model Comparison", type="primary")

# Load HDFC Bank data
@st.cache_data
def load_data():
    try:
        data = pd.read_csv('HDFC_Bank_Stock_Data.csv', skiprows=4, names=['Date', 'Close', 'High', 'Low', 'Open', 'Volume'])
        data['Date'] = pd.to_datetime(data['Date'])
        data.set_index('Date', inplace=True)
        data = data[['Close']]  # Use Close price for forecasting
        data = data.dropna()
        return data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

data = load_data()

if data is None:
    st.stop()

# Display data overview
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("📊 Total Data Points", f"{len(data):,}")
with col2:
    st.metric("📅 Start Date", data.index.min().strftime('%Y-%m-%d'))
with col3:
    st.metric("📅 End Date", data.index.max().strftime('%Y-%m-%d'))

# Data visualization
st.subheader("📈 Historical Stock Price Data")
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(data.index, data['Close'], color='#1f77b4', linewidth=1.5, alpha=0.8)
ax.fill_between(data.index, data['Close'], alpha=0.1, color='#1f77b4')
ax.set_title('HDFC Bank Closing Prices', fontsize=14, fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Close Price (₹)')
ax.grid(True, alpha=0.3)
ax.tick_params(axis='x', rotation=45)
st.pyplot(fig, use_container_width=True)

# Split data into train and test
train_size = int(len(data) * 0.8)
train, test = data[:train_size], data[train_size:]

st.info(f"📊 Data split: {len(train)} training samples, {len(test)} test samples")

# Model functions
def arima_forecast(train, test):
    from statsmodels.tsa.arima.model import ARIMA
    import pmdarima as pm

    with st.spinner("Training ARIMA model..."):
        model = pm.auto_arima(train, seasonal=False, suppress_warnings=True)
        arima_model = ARIMA(train, order=model.order).fit()
        forecast = arima_model.forecast(steps=len(test))
    return forecast, arima_model

def create_features(data, lag=5):
    df = data.copy()
    for i in range(1, lag+1):
        df[f'lag_{i}'] = df['Close'].shift(i)
    df = df.dropna()
    X = df.drop('Close', axis=1)
    y = df['Close']
    return X, y

def xgboost_forecast(train, test, lag=5):
    from xgboost import XGBRegressor

    with st.spinner("Training XGBoost model..."):
        X_train, y_train = create_features(train, lag)
        X_test, y_test = create_features(pd.concat([train.tail(lag), test]), lag)
        X_test = X_test.tail(len(test))

        model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, verbosity=0)
        model.fit(X_train, y_train)
        forecast = model.predict(X_test)
    return forecast, model

def create_sequences(data, seq_length=10):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=1, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out

def lstm_forecast(train, test, seq_length=10, epochs=50, batch_size=32):

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train.values.reshape(-1, 1))
    test_scaled = scaler.transform(test.values.reshape(-1, 1))

    X_train, y_train = create_sequences(train_scaled, seq_length)
    X_test, y_test = create_sequences(np.concatenate([train_scaled[-seq_length:], test_scaled]), seq_length)
    X_test = X_test[-len(test):]

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = LSTMModel()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    progress_bar = st.progress(0)
    status_text = st.empty()

    with st.spinner("Training LSTM model..."):
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs.squeeze(), y_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            progress = (epoch + 1) / epochs
            progress_bar.progress(progress)
            status_text.text(f"Epoch {epoch + 1}/{epochs} - Loss: {total_loss/len(train_loader):.4f}")

    progress_bar.empty()
    status_text.empty()

    model.eval()
    with torch.no_grad():
        forecast = model(X_test).squeeze().numpy()

    forecast = scaler.inverse_transform(forecast.reshape(-1, 1)).flatten()
    return forecast, model

if run_models:
    with st.spinner("🔄 Training models and generating forecasts..."):
        # Run models
        arima_pred, arima_model = arima_forecast(train, test)
        xgb_pred, xgb_model = xgboost_forecast(train, test)
        lstm_pred, lstm_model = lstm_forecast(train, test)

        # Evaluate models
        def evaluate_model(actual, pred):
            if len(pred) == 0 or np.all(pred == 0):
                return float('inf'), float('inf')
            rmse = np.sqrt(mean_squared_error(actual, pred))
            mae = mean_absolute_error(actual, pred)
            return rmse, mae

        arima_rmse, arima_mae = evaluate_model(test.values.flatten(), arima_pred)
        xgb_rmse, xgb_mae = evaluate_model(test.values.flatten(), xgb_pred)
        lstm_rmse, lstm_mae = evaluate_model(test.values.flatten(), lstm_pred)

    st.success("✅ Model training completed!")

    # Results section
    st.header("📊 Model Performance Comparison")

    # Metrics table
    metrics_df = pd.DataFrame({
        'Model': ['ARIMA', 'XGBoost', 'LSTM'],
        'RMSE': [f"{arima_rmse:.2f}", f"{xgb_rmse:.2f}", f"{lstm_rmse:.2f}"],
        'MAE': [f"{arima_mae:.2f}", f"{xgb_mae:.2f}", f"{lstm_mae:.2f}"]
    })

    # Find best model
    rmses = [arima_rmse, xgb_rmse, lstm_rmse]
    best_idx = np.argmin(rmses)
    best_model = ['ARIMA', 'XGBoost', 'LSTM'][best_idx]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🏆 Best Model", best_model, "Lowest RMSE")
    with col2:
        st.metric("📊 Test Period", f"{len(test)} days")
    with col3:
        st.metric("🎯 Training Period", f"{len(train)} days")

    st.dataframe(metrics_df.style.highlight_min(axis=0, subset=['RMSE', 'MAE']), use_container_width=True)

    # Combined forecast plot
    st.subheader("🔍 Combined Forecast Comparison")
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(data.index, data['Close'], label='Actual', color='black', linewidth=2, alpha=0.8)
    ax.plot(test.index, arima_pred, label='ARIMA Forecast', color='#1f77b4', linewidth=2)
    ax.plot(test.index, xgb_pred, label='XGBoost Forecast', color='#2ca02c', linewidth=2)
    ax.plot(test.index, lstm_pred, label='LSTM Forecast', color='#d62728', linewidth=2)
    ax.set_title('HDFC Bank Stock Price Forecast Comparison', fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Close Price (₹)', fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=45)
    st.pyplot(fig, use_container_width=True)

    # Individual model plots
    st.subheader("📈 Individual Model Forecasts")

    tab1, tab2, tab3 = st.tabs(["ARIMA", "XGBoost", "LSTM"])

    with tab1:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(data.index, data['Close'], label='Actual', color='black', linewidth=1.5, alpha=0.7)
        ax.plot(test.index, arima_pred, label='ARIMA Forecast', color='#1f77b4', linewidth=2)
        ax.fill_between(test.index, arima_pred, alpha=0.2, color='#1f77b4')
        ax.set_title('ARIMA Model Forecast', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Close Price (₹)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig, use_container_width=True)

    with tab2:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(data.index, data['Close'], label='Actual', color='black', linewidth=1.5, alpha=0.7)
        ax.plot(test.index, xgb_pred, label='XGBoost Forecast', color='#2ca02c', linewidth=2)
        ax.fill_between(test.index, xgb_pred, alpha=0.2, color='#2ca02c')
        ax.set_title('XGBoost Model Forecast', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Close Price (₹)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig, use_container_width=True)

    with tab3:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(data.index, data['Close'], label='Actual', color='black', linewidth=1.5, alpha=0.7)
        ax.plot(test.index, lstm_pred, label='LSTM Forecast', color='#d62728', linewidth=2)
        ax.fill_between(test.index, lstm_pred, alpha=0.2, color='#d62728')
        ax.set_title('LSTM Model Forecast', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Close Price (₹)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig, use_container_width=True)

    # Residuals analysis
    st.subheader("🔬 Residuals Analysis")

    arima_residuals = test.values.flatten() - arima_pred
    xgb_residuals = test.values.flatten() - xgb_pred
    lstm_residuals = test.values.flatten() - lstm_pred

    col1, col2, col3 = st.columns(3)

    with col1:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(test.index, arima_residuals, color='#1f77b4', linewidth=1)
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.7)
        ax.fill_between(test.index, arima_residuals, alpha=0.1, color='#1f77b4')
        ax.set_title('ARIMA Residuals', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Residuals')
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig, use_container_width=True)

    with col2:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(test.index, xgb_residuals, color='#2ca02c', linewidth=1)
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.7)
        ax.fill_between(test.index, xgb_residuals, alpha=0.1, color='#2ca02c')
        ax.set_title('XGBoost Residuals', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Residuals')
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig, use_container_width=True)

    with col3:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(test.index, lstm_residuals, color='#d62728', linewidth=1)
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.7)
        ax.fill_between(test.index, lstm_residuals, alpha=0.1, color='#d62728')
        ax.set_title('LSTM Residuals', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Residuals')
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig, use_container_width=True)

else:
    st.info("👆 Click '🚀 Run Model Comparison' in the sidebar to start the analysis. This will train all three models (ARIMA, XGBoost, LSTM) and generate the comparison plots.")

st.markdown("---")
st.markdown("**💡 Tips:**")
st.markdown("- Model training may take 2-5 minutes depending on your system")
st.markdown("- All plots are interactive and can be zoomed/panned")
st.markdown("- Residuals show prediction errors (closer to zero is better)")
st.markdown("- The best model is automatically highlighted based on RMSE")

if __name__ == "__main__":
    import streamlit.web.cli as stcli
    stcli.main(["run", __file__])