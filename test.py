import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from datetime import timedelta, datetime
import seaborn as sns
import io
import warnings
warnings.filterwarnings("ignore")

# Set page configuration
st.set_page_config(page_title="Mymensingh Demand Forecasting", layout="wide")

# Title and description
st.title("Mymensingh Electricity Demand Forecasting (2025)")
st.markdown("""
Upload an Excel file to generate electricity demand forecasts using LSTM, GRU, ARIMA, SARIMA, and Prophet models.
Customize parameters and download results.
""")

# Sidebar for configurations
st.sidebar.header("Model Configuration")
scaler_type = st.sidebar.selectbox("Scaler Type", ["MinMaxScaler", "StandardScaler"], index=0)
seq_len = st.sidebar.slider("Sequence Length for LSTM/GRU", min_value=10, max_value=60, value=30, step=5)
epochs = st.sidebar.slider("Training Epochs for LSTM/GRU", min_value=10, max_value=100, value=50, step=10)
forecast_steps = 365  # Fixed to 365 days for 2025
hidden_dim = st.sidebar.slider("Hidden Dimensions for LSTM/GRU", min_value=32, max_value=128, value=64, step=16)
batch_size = st.sidebar.slider("Batch Size for LSTM/GRU", min_value=8, max_value=64, value=16, step=8)
arima_p = st.sidebar.slider("ARIMA p Parameter", min_value=1, max_value=7, value=5)
sarima_s = st.sidebar.slider("SARIMA Seasonal Period", min_value=1, max_value=30, value=7)
plot_theme = st.sidebar.selectbox("Plot Theme", ["default", "seaborn"], index=0)

# File uploader
uploaded_file = st.file_uploader("Upload Excel file", type=["xlsx"])

# Cache data processing
@st.cache_data
def load_and_preprocess_data(file):
    df = pd.read_excel(file)
    if not all(col in df.columns for col in ['Date', 'during (Day Peak)(MW)', 'during(Ev. Peak)(MW)']):
        raise ValueError("Excel file must contain 'Date', 'during (Day Peak)(MW)', and 'during(Ev. Peak)(MW)' columns")
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')
    if df['Date'].isna().any():
        raise ValueError("Invalid date format detected. Ensure dates are in DD-MM-YYYY format.")
    df['Total Demand (MW)'] = df['during (Day Peak)(MW)'] + df['during(Ev. Peak)(MW)']
    df_cleaned = df[['Date', 'Total Demand (MW)']].dropna().sort_values('Date')
    return df_cleaned

# Cache LSTM training with underscore for model and train_loader
@st.cache_resource
def train_lstm_model(_train_loader, _model, epochs, lr=0.001):
    optimizer = torch.optim.Adam(_model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    _model.train()
    for epoch in range(epochs):
        for xb, yb in _train_loader:
            optimizer.zero_grad()
            outputs = _model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()
    return _model

# Cache GRU training with underscore for model and train_loader
@st.cache_resource
def train_gru_model(_train_loader, _model, epochs, lr=0.001):
    optimizer = torch.optim.Adam(_model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    _model.train()
    for epoch in range(epochs):
        for xb, yb in _train_loader:
            optimizer.zero_grad()
            outputs = _model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()
    return _model

if uploaded_file is not None:
    try:
        # Load and preprocess data
        with st.spinner("Loading and preprocessing data..."):
            df_cleaned = load_and_preprocess_data(uploaded_file)

        # Split into training and validation sets
        train_size = int(0.8 * len(df_cleaned))
        train_df_cleaned = df_cleaned.iloc[:train_size]
        val_df_cleaned = df_cleaned.iloc[train_size:]

        # Select scaler
        scaler = MinMaxScaler() if scaler_type == "MinMaxScaler" else StandardScaler()
        scaled_train_demand = scaler.fit_transform(train_df_cleaned['Total Demand (MW)'].values.reshape(-1, 1))
        scaled_val_demand = scaler.transform(val_df_cleaned['Total Demand (MW)'].values.reshape(-1, 1))

        # Sequence creation for LSTM and GRU
        def create_sequences(arr, seq_len):
            xs, ys = [], []
            for i in range(len(arr) - seq_len):
                xs.append(arr[i:i + seq_len])
                ys.append(arr[i + seq_len])
            return np.array(xs), np.array(ys)

        X_train, y_train = create_sequences(scaled_train_demand, seq_len)
        X_train_tensor = torch.from_numpy(X_train).float()
        y_train_tensor = torch.from_numpy(y_train).float()
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        X_val, y_val = create_sequences(scaled_val_demand, seq_len)
        X_val_tensor = torch.from_numpy(X_val).float()
        y_val_tensor = torch.from_numpy(y_val).float()
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Define LSTM model
        class LSTMForecast(nn.Module):
            def __init__(self, input_dim=1, hidden_dim=64, num_layers=1):
                super().__init__()
                self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
                self.fc = nn.Linear(hidden_dim, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                last = out[:, -1, :]
                return self.fc(last)

        # Define GRU model
        class GRUForecast(nn.Module):
            def __init__(self, input_dim=1, hidden_dim=64, num_layers=1):
                super().__init__()
                self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
                self.fc = nn.Linear(hidden_dim, 1)

            def forward(self, x):
                out, _ = self.gru(x)
                last = out[:, -1, :]
                return self.fc(last)

        # Calculate metrics
        def calculate_metrics(y_true, y_pred):
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            return rmse, mae

        # Train and evaluate LSTM
        with st.spinner("Training LSTM model..."):
            model_lstm = LSTMForecast(input_dim=1, hidden_dim=hidden_dim, num_layers=1)
            model_lstm = train_lstm_model(train_loader, model_lstm, epochs)
            model_lstm.eval()
            lstm_predictions = []
            with torch.no_grad():
                for xb, _ in val_loader:
                    pred = model_lstm(xb).cpu().numpy()
                    lstm_predictions.extend(pred.flatten())
            lstm_predictions = scaler.inverse_transform(np.array(lstm_predictions).reshape(-1, 1))
            y_val_actual = scaler.inverse_transform(y_val)
            lstm_rmse, lstm_mae = calculate_metrics(y_val_actual, lstm_predictions)

        # LSTM forecast
        forecasts_lstm = []
        temp_scaled_data_lstm = np.copy(scaled_train_demand[-seq_len:])
        model_lstm.eval()
        with torch.no_grad():
            for _ in range(forecast_steps):
                seq_input = torch.from_numpy(temp_scaled_data_lstm[-seq_len:]).float().unsqueeze(0)
                pred_norm = model_lstm(seq_input).cpu().numpy()
                temp_scaled_data_lstm = np.vstack([temp_scaled_data_lstm, pred_norm])
                pred_actual = scaler.inverse_transform(pred_norm)[0, 0]
                forecasts_lstm.append(pred_actual)
        forecast_actual_lstm = np.array(forecasts_lstm)

        # Train and evaluate GRU
        with st.spinner("Training GRU model..."):
            model_gru = GRUForecast(input_dim=1, hidden_dim=hidden_dim, num_layers=1)
            model_gru = train_gru_model(train_loader, model_gru, epochs)
            model_gru.eval()
            gru_predictions = []
            with torch.no_grad():
                for xb, _ in val_loader:
                    pred = model_gru(xb).cpu().numpy()
                    gru_predictions.extend(pred.flatten())
            gru_predictions = scaler.inverse_transform(np.array(gru_predictions).reshape(-1, 1))
            gru_rmse, gru_mae = calculate_metrics(y_val_actual, gru_predictions)

        # GRU forecast
        forecasts_gru = []
        temp_scaled_data_gru = np.copy(scaled_train_demand[-seq_len:])
        model_gru.eval()
        with torch.no_grad():
            for _ in range(forecast_steps):
                seq_input = torch.from_numpy(temp_scaled_data_gru[-seq_len:]).float().unsqueeze(0)
                pred_norm = model_gru(seq_input).cpu().numpy()
                temp_scaled_data_gru = np.vstack([temp_scaled_data_gru, pred_norm])
                pred_actual = scaler.inverse_transform(pred_norm)[0, 0]
                forecasts_gru.append(pred_actual)
        forecast_actual_gru = np.array(forecasts_gru)

        # ARIMA forecast and evaluation
        with st.spinner("Training ARIMA model..."):
            arima_model = ARIMA(train_df_cleaned['Total Demand (MW)'].values, order=(arima_p, 1, 0))
            arima_fit = arima_model.fit()
            arima_val_pred = arima_fit.forecast(steps=len(val_df_cleaned))
            arima_rmse, arima_mae = calculate_metrics(val_df_cleaned['Total Demand (MW)'].values, arima_val_pred)

        forecast_actual_arima = arima_fit.forecast(steps=forecast_steps).reshape(-1, 1)

        # SARIMA forecast and evaluation
        with st.spinner("Training SARIMA model..."):
            sarima_model = SARIMAX(train_df_cleaned['Total Demand (MW)'].values, order=(1, 1, 0), seasonal_order=(1, 1, 1, sarima_s))
            sarima_fit = sarima_model.fit(disp=False)
            sarima_val_pred = sarima_fit.forecast(steps=len(val_df_cleaned))
            sarima_rmse, sarima_mae = calculate_metrics(val_df_cleaned['Total Demand (MW)'].values, sarima_val_pred)

        forecast_actual_sarima = sarima_fit.forecast(steps=forecast_steps).reshape(-1, 1)

        # Prophet forecast and evaluation
        with st.spinner("Training Prophet model..."):
            prophet_data = train_df_cleaned[['Date', 'Total Demand (MW)']].rename(columns={'Date': 'ds', 'Total Demand (MW)': 'y'})
            prophet_model = Prophet()
            prophet_model.fit(prophet_data)
            future_val = prophet_model.make_future_dataframe(periods=len(val_df_cleaned))
            prophet_val_pred = prophet_model.predict(future_val)['yhat'].values[-len(val_df_cleaned):]
            prophet_rmse, prophet_mae = calculate_metrics(val_df_cleaned['Total Demand (MW)'].values, prophet_val_pred)

        forecast_actual_prophet = prophet_model.make_future_dataframe(periods=forecast_steps)
        forecast_actual_prophet = prophet_model.predict(forecast_actual_prophet)['yhat'].values[-forecast_steps:]

        # Create future dates starting from 01-03-2025
        start_date = datetime(2025, 3, 1)
        future_dates = [start_date + timedelta(days=i) for i in range(forecast_steps)]

        # Display metrics
        st.subheader("Model Performance Metrics")
        metrics_df = pd.DataFrame({
            'Model': ['LSTM', 'GRU', 'ARIMA', 'SARIMA', 'Prophet'],
            'RMSE': [lstm_rmse, gru_rmse, arima_rmse, sarima_rmse, prophet_rmse],
            'MAE': [lstm_mae, gru_mae, arima_mae, sarima_mae, prophet_mae]
        })
        st.dataframe(metrics_df.style.format({"RMSE": "{:.2f}", "MAE": "{:.2f}"}))

        # Plotting
        st.subheader("Forecast Visualizations")
        if plot_theme == "seaborn":
            plt.style.use('seaborn')
        fig, axes = plt.subplots(5, 1, figsize=(12, 25))
        models = ['LSTM', 'GRU', 'ARIMA', 'SARIMA', 'Prophet']
        forecasts = [forecast_actual_lstm, forecast_actual_gru, forecast_actual_arima.flatten(),
                     forecast_actual_sarima.flatten(), forecast_actual_prophet]
        colors = ['red', 'green', 'orange', 'purple', 'cyan']
        for i, (model, forecast, color) in enumerate(zip(models, forecasts, colors)):
            axes[i].plot(train_df_cleaned['Date'], train_df_cleaned['Total Demand (MW)'], label='Train', color='gray', alpha=0.6)
            axes[i].plot(val_df_cleaned['Date'], val_df_cleaned['Total Demand (MW)'], label='Validation', color='blue', alpha=0.6)
            axes[i].plot(future_dates, forecast, label=f'{model} Forecast 2025', color=color)
            axes[i].set_title(f'{model} Forecast (Validation RMSE: {metrics_df.iloc[i]["RMSE"]:.2f}, MAE: {metrics_df.iloc[i]["MAE"]:.2f})')
            axes[i].set_xlabel('Date')
            axes[i].set_ylabel('Demand (MW)')
            axes[i].grid(True)
            axes[i].legend()
        plt.tight_layout()
        st.pyplot(fig)

        # Download forecasts
        forecast_df = pd.DataFrame({
            'Date': future_dates,
            'LSTM_Forecast': forecast_actual_lstm,
            'GRU_Forecast': forecast_actual_gru,
            'ARIMA_Forecast': forecast_actual_arima.flatten(),
            'SARIMA_Forecast': forecast_actual_sarima.flatten(),
            'Prophet_Forecast': forecast_actual_prophet
        })
        csv = forecast_df.to_csv(index=False)
        st.download_button(
            label="Download 2025 Forecasts as CSV",
            data=csv,
            file_name="2025_mymensingh_demand_forecasts.csv",
            mime="text/csv"
        )

        # Download plots as PNG
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        buf.seek(0)
        st.download_button(
            label="Download Plots as PNG",
            data=buf,
            file_name="forecast_plots_2025.png",
            mime="image/png"
        )

        # Forecast Summary with Date Selector
        st.subheader("Forecast Summary")
        st.write(f"Forecasted for {forecast_steps} days starting from {future_dates[0].strftime('%d-%m-%Y')}")
        
        # Date input for selecting a specific forecast date
        selected_date = st.date_input(
            "Select a date for forecast comparison",
            min_value=future_dates[0],
            max_value=future_dates[-1],
            value=future_dates[0]
        )
        
        if st.button("Show Forecast for Selected Date"):
            # Convert selected date to index
            selected_date = pd.to_datetime(selected_date)
            date_index = (selected_date - future_dates[0]).days
            if 0 <= date_index < forecast_steps:
                # Get forecast values for the selected date
                forecast_values = {
                    'LSTM': forecast_actual_lstm[date_index],
                    'GRU': forecast_actual_gru[date_index],
                    'ARIMA': forecast_actual_arima[date_index].flatten()[0],
                    'SARIMA': forecast_actual_sarima[date_index].flatten()[0],
                    'Prophet': forecast_actual_prophet[date_index]
                }

                # Display forecast values
                st.write(f"Forecasted Demand (MW) for {selected_date.strftime('%d-%m-%Y')}:")
                for model, value in forecast_values.items():
                    st.write(f"- {model}: {value:.2f}")

                # Create bar plot for the selected date
                fig_bar_date = plt.figure(figsize=(10, 4))
                sns.barplot(x=list(forecast_values.keys()), y=list(forecast_values.values()))
                plt.title(f"Forecasted Demand Comparison on {selected_date.strftime('%d-%m-%Y')}")
                plt.xlabel("Model")
                plt.ylabel("Demand (MW)")
                plt.grid(True)
                st.pyplot(fig_bar_date)
            else:
                st.error("Selected date is out of the forecast range. Please choose a date between 01-03-2025 and 28-02-2026.")

        # Model comparison bar plot for validation metrics
        st.subheader("Model Performance Comparison")
        fig_bar = plt.figure(figsize=(10, 4))
        sns.barplot(data=metrics_df.melt(id_vars="Model", value_vars=["RMSE", "MAE"]), x="Model", y="value", hue="variable")
        plt.title("Model Performance (RMSE and MAE)")
        st.pyplot(fig_bar)

        # Data preview
        if st.checkbox("Show Raw Data Preview"):
            st.write("Uploaded Data (First 5 rows):")
            st.dataframe(df_cleaned.head())

        # Success notification
        st.success("Forecasting completed successfully!")

    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        st.write("Please ensure the Excel file has the correct format and try again.")

else:
    st.info("Please upload an Excel file to start forecasting.")