import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from datetime import timedelta
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

# Define dataset paths for each division
DATASET_PATHS = {
    "Barisal": r"E:\xxx\updated_2022-2024_Barisal_Area_Total_Sorted_Date_Fixed.xlsx",
    "Chittagong": r"E:\xxx\updated_2022-2024_Chattogram_Area_Total_Sorted_Date_Fixed.xlsx",
    "Cumilla": r"E:\xxx\updated_2022-2024_Cumilla_Area_Total_Sorted_Date_Fixed.xlsx",
    "Dhaka": r"E:\xxx\updated_2022-2024_Dhaka_Area_Total_Sorted_Date_Fixed.xlsx",
    "Khulna": r"E:\xxx\updated_2022-2024_Khulna_Area_Total_Sorted_Date_Fixed.xlsx",
    "Mymensingh": r"E:\xxx\updated_2022-2024_Mymensingh_Area_Total_Sorted_Date_Fixed.xlsx",
    "Rajshahi": r"E:\xxx\updated_2022-2024_Rajshahi_Area_Total_Sorted_Date_Fixed.xlsx",
    "Rangpur": r"E:\xxx\updated_2022-2024_Rangpur_Area_Total_Sorted_Date_Fixed.xlsx",
    "Sylhet": r"E:\xxx\updated_2022-2024_Sylhet_Area_Total_Sorted_Date_Fixed.xlsx"
}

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

# Define Transformer model
class TransformerForecast(nn.Module):
    def __init__(self, input_dim=1, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, seq_len=30):
        super().__init__()
        self.input_fc = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 1)
        self.seq_len = seq_len

    def forward(self, x):
        x = self.input_fc(x)
        out = self.transformer_encoder(x)
        last = out[:, -1, :]
        return self.fc(last)

# Sequence creation for LSTM, GRU, and Transformer
SEQ_LEN = 30
def create_sequences(arr, seq_len=30):
    xs, ys = [], []
    for i in range(len(arr) - seq_len):
        xs.append(arr[i:i + seq_len])
        ys.append(arr[i + seq_len])
    return np.array(xs), np.array(ys)

# ARIMA forecast function
def ARIMA_forecast(data, steps=365):
    try:
        model = ARIMA(data, order=(5, 1, 0))
        model_fit = model.fit()
        forecast = model_fit.forecast(steps=steps)
        return forecast.reshape(-1, 1)
    except Exception as e:
        print(f"ARIMA model failed: {str(e)}")
        return np.zeros((steps, 1))

# SARIMA forecast function
def SARIMA_forecast(data, steps=365):
    try:
        model = SARIMAX(data, order=(1, 1, 0), seasonal_order=(1, 1, 1, 7))
        model_fit = model.fit(disp=False)
        forecast = model_fit.forecast(steps=steps)
        return forecast.reshape(-1, 1)
    except Exception as e:
        print(f"SARIMA model failed: {str(e)}")
        return np.zeros((steps, 1))

# Prophet forecast function
def Prophet_forecast(df, periods=365):
    try:
        prophet_data = df[['Date', 'Total Demand (MW)']].rename(columns={'Date': 'ds', 'Total Demand (MW)': 'y'})
        model = Prophet()
        model.fit(prophet_data)
        future = model.make_future_dataframe(periods=periods)
        forecast = model.predict(future)
        return forecast[['yhat', 'yhat_lower', 'yhat_upper']].values[-periods:]
    except Exception as e:
        print(f"Prophet model failed: {str(e)}")
        return np.zeros((periods, 3))

# Function to process each file and calculate GER and CEF
def process_file(file_path):
    try:
        df = pd.read_excel(file_path)
        # Add the 'demand' column as the sum of Day Peak and Evening Peak values
        df['demand'] = df['during (Day Peak)(MW)'] + df['during(Ev. Peak)(MW)']
        # Calculate Renewable Energy and Total Energy Generation
        df['Renewable Energy (MW)'] = df['for Fuel(Limitation)(MW)'] + df['for plant. S/D(M/C Problem)(MW)']
        df['Total Energy Generation (MW)'] = (
            df['On yesterday(Day Peak)(MW)'] + 
            df['yesterday(Ev. Peak)(MW)'] + 
            df['during (Day Peak)(MW)'] + 
            df['during(Ev. Peak)(MW)']
        )
        # Calculate Green Energy Ratio (GER)
        df['GER'] = (df['Renewable Energy (MW)'] / df['Total Energy Generation (MW)']) * 100
        average_ger = df['GER'].mean()
        # CEF Calculation
        baseline_ef = 400
        df['Emission Factor (kg CO2e/MWh)'] = baseline_ef + (df['for Fuel(Limitation)(MW)'] / df['demand']) * 200
        df['Emission Factor (kg CO2e/MWh)'] = df['Emission Factor (kg CO2e/MWh)'].clip(lower=400, upper=800)
        df['CEF (kg CO2e/MWh)'] = df['Emission Factor (kg CO2e/MWh)'].replace([np.inf, -np.inf], np.nan).fillna(baseline_ef)
        average_cef = df['CEF (kg CO2e/MWh)'].mean()
        return average_ger, average_cef
    except Exception as e:
        print(f"Error in process_file: {str(e)}")
        return None, None

# Data validation function
def validate_data(df):
    required_columns = ['Date', 'during (Day Peak)(MW)', 'during(Ev. Peak)(MW)', 
                       'for Fuel(Limitation)(MW)', 'for plant. S/D(M/C Problem)(MW)',
                       'On yesterday(Day Peak)(MW)', 'yesterday(Ev. Peak)(MW)']
    if not all(col in df.columns for col in required_columns):
        print("Missing required columns")
        return False
    if df[required_columns].isnull().any().any():
        print("Data contains missing values")
        return False
    return True

# Data preprocessing function
def preprocess_data(df, handle_missing='interpolate'):
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')
    df['Total Demand (MW)'] = df['during (Day Peak)(MW)'] + df['during(Ev. Peak)(MW)']
    df_cleaned = df[['Date', 'Total Demand (MW)']].dropna().sort_values('Date')
    if handle_missing == 'interpolate':
        df_cleaned = df_cleaned.interpolate(method='linear')
    return df_cleaned

# Calculate metrics
def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2}

# Process data and generate forecasts
def process_data_and_forecast(division, file_path, models, forecast_steps):
    if not os.path.exists(file_path):
        print(f"Dataset file for {division} not found at {file_path}")
        return None, None, None, None, None, None, None, None

    try:
        df = pd.read_excel(file_path)
    except Exception as e:
        print(f"Error reading file for {division}: {str(e)}")
        return None, None, None, None, None, None, None, None

    if not validate_data(df):
        return None, None, None, None, None, None, None, None

    # Calculate GER and CEF
    average_ger, average_cef = process_file(file_path)

    # Preprocess data
    df_cleaned = preprocess_data(df, handle_missing='interpolate')
    print(f"Processed data for {division}: {len(df_cleaned)} rows")

    # Split data
    train_size = int(0.8 * len(df_cleaned))
    train_df_cleaned = df_cleaned.iloc[:train_size]
    val_df_cleaned = df_cleaned.iloc[train_size:]

    # Scale data
    scaler = MinMaxScaler()
    scaled_train_demand = scaler.fit_transform(train_df_cleaned['Total Demand (MW)'].values.reshape(-1, 1))
    scaled_val_demand = scaler.transform(val_df_cleaned['Total Demand (MW)'].values.reshape(-1, 1))

    # Initialize results
    forecast_df = pd.DataFrame({'Date': [df_cleaned['Date'].max() + timedelta(days=i) for i in range(1, forecast_steps + 1)]})
    metrics = {}
    val_predictions = {}

    # LSTM
    if 'LSTM' in models:
        X_train, y_train = create_sequences(scaled_train_demand, SEQ_LEN)
        if len(X_train) > 0:
            X_train_tensor = torch.from_numpy(X_train).float()
            y_train_tensor = torch.from_numpy(y_train).float()
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
            model_lstm = LSTMForecast(input_dim=1, hidden_dim=64, num_layers=1)
            optimizer_lstm = torch.optim.Adam(model_lstm.parameters(), lr=0.001)
            criterion = nn.MSELoss()
            model_lstm.train()
            for epoch in range(100):
                for xb, yb in train_loader:
                    optimizer_lstm.zero_grad()
                    outputs = model_lstm(xb)
                    loss = criterion(outputs, yb)
                    loss.backward()
                    optimizer_lstm.step()
            forecasts_lstm = []
            temp_scaled_data_lstm = np.copy(scaled_train_demand[-SEQ_LEN:])
            model_lstm.eval()
            with torch.no_grad():
                for _ in range(forecast_steps):
                    seq_input = torch.from_numpy(temp_scaled_data_lstm[-SEQ_LEN:]).float().unsqueeze(0)
                    pred_norm = model_lstm(seq_input).cpu().numpy()
                    temp_scaled_data_lstm = np.vstack([temp_scaled_data_lstm, pred_norm])
                    pred_actual = scaler.inverse_transform(pred_norm)[0, 0]
                    forecasts_lstm.append(pred_actual)
            forecast_df['LSTM_Forecast'] = forecasts_lstm
            # Validation predictions
            X_val, y_val = create_sequences(scaled_val_demand, SEQ_LEN)
            if len(X_val) > 0:
                X_val_tensor = torch.from_numpy(X_val).float()
                val_dataset = TensorDataset(X_val_tensor, torch.from_numpy(y_val).float())
                val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
                lstm_predictions = []
                with torch.no_grad():
                    for xb, _ in val_loader:
                        pred = model_lstm(xb).cpu().numpy()
                        lstm_predictions.extend(pred.flatten())
                lstm_predictions = scaler.inverse_transform(np.array(lstm_predictions).reshape(-1, 1))
                y_val_actual = scaler.inverse_transform(y_val)
                metrics['LSTM'] = calculate_metrics(y_val_actual, lstm_predictions)
                val_predictions['LSTM'] = lstm_predictions.flatten()[:len(val_df_cleaned)]
        print(f"Completed LSTM for {division}")

    # GRU
    if 'GRU' in models:
        X_train, y_train = create_sequences(scaled_train_demand, SEQ_LEN)
        if len(X_train) > 0:
            X_train_tensor = torch.from_numpy(X_train).float()
            y_train_tensor = torch.from_numpy(y_train).float()
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
            model_gru = GRUForecast(input_dim=1, hidden_dim=64, num_layers=1)
            optimizer_gru = torch.optim.Adam(model_gru.parameters(), lr=0.001)
            model_gru.train()
            for epoch in range(100):
                for xb, yb in train_loader:
                    optimizer_gru.zero_grad()
                    outputs = model_gru(xb)
                    loss = criterion(outputs, yb)
                    loss.backward()
                    optimizer_gru.step()
            forecasts_gru = []
            temp_scaled_data_gru = np.copy(scaled_train_demand[-SEQ_LEN:])
            model_gru.eval()
            with torch.no_grad():
                for _ in range(forecast_steps):
                    seq_input = torch.from_numpy(temp_scaled_data_gru[-SEQ_LEN:]).float().unsqueeze(0)
                    pred_norm = model_gru(seq_input).cpu().numpy()
                    temp_scaled_data_gru = np.vstack([temp_scaled_data_gru, pred_norm])
                    pred_actual = scaler.inverse_transform(pred_norm)[0, 0]
                    forecasts_gru.append(pred_actual)
            forecast_df['GRU_Forecast'] = forecasts_gru
            # Validation predictions
            X_val, y_val = create_sequences(scaled_val_demand, SEQ_LEN)
            if len(X_val) > 0:
                X_val_tensor = torch.from_numpy(X_val).float()
                val_dataset = TensorDataset(X_val_tensor, torch.from_numpy(y_val).float())
                val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
                gru_predictions = []
                with torch.no_grad():
                    for xb, _ in val_loader:
                        pred = model_gru(xb).cpu().numpy()
                        gru_predictions.extend(pred.flatten())
                gru_predictions = scaler.inverse_transform(np.array(gru_predictions).reshape(-1, 1))
                y_val_actual = scaler.inverse_transform(y_val)
                metrics['GRU'] = calculate_metrics(y_val_actual, gru_predictions)
                val_predictions['GRU'] = gru_predictions.flatten()[:len(val_df_cleaned)]
        print(f"Completed GRU for {division}")

    # Transformer
    if 'Transformer' in models:
        X_train, y_train = create_sequences(scaled_train_demand, SEQ_LEN)
        if len(X_train) > 0:
            X_train_tensor = torch.from_numpy(X_train).float()
            y_train_tensor = torch.from_numpy(y_train).float()
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
            model_transformer = TransformerForecast(input_dim=1, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, seq_len=SEQ_LEN)
            optimizer_transformer = torch.optim.Adam(model_transformer.parameters(), lr=0.001)
            criterion = nn.MSELoss()
            model_transformer.train()
            for epoch in range(100):
                for xb, yb in train_loader:
                    optimizer_transformer.zero_grad()
                    outputs = model_transformer(xb)
                    loss = criterion(outputs, yb)
                    loss.backward()
                    optimizer_transformer.step()
            forecasts_transformer = []
            temp_scaled_data_transformer = np.copy(scaled_train_demand[-SEQ_LEN:])
            model_transformer.eval()
            with torch.no_grad():
                for _ in range(forecast_steps):
                    seq_input = torch.from_numpy(temp_scaled_data_transformer[-SEQ_LEN:]).float().unsqueeze(0)
                    pred_norm = model_transformer(seq_input).cpu().numpy()
                    temp_scaled_data_transformer = np.vstack([temp_scaled_data_transformer, pred_norm])
                    pred_actual = scaler.inverse_transform(pred_norm)[0, 0]
                    forecasts_transformer.append(pred_actual)
            forecast_df['Transformer_Forecast'] = forecasts_transformer
            # Validation predictions
            X_val, y_val = create_sequences(scaled_val_demand, SEQ_LEN)
            if len(X_val) > 0:
                X_val_tensor = torch.from_numpy(X_val).float()
                val_dataset = TensorDataset(X_val_tensor, torch.from_numpy(y_val).float())
                val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
                transformer_predictions = []
                with torch.no_grad():
                    for xb, _ in val_loader:
                        pred = model_transformer(xb).cpu().numpy()
                        transformer_predictions.extend(pred.flatten())
                transformer_predictions = scaler.inverse_transform(np.array(transformer_predictions).reshape(-1, 1))
                y_val_actual = scaler.inverse_transform(y_val)
                metrics['Transformer'] = calculate_metrics(y_val_actual, transformer_predictions)
                val_predictions['Transformer'] = transformer_predictions.flatten()[:len(val_df_cleaned)]
        print(f"Completed Transformer for {division}")

    # ARIMA
    if 'ARIMA' in models:
        forecast_df['ARIMA_Forecast'] = ARIMA_forecast(train_df_cleaned['Total Demand (MW)'].values, steps=forecast_steps)
        arima_model = ARIMA(train_df_cleaned['Total Demand (MW)'].values, order=(5, 1, 0))
        arima_fit = arima_model.fit()
        arima_val_pred = arima_fit.forecast(steps=len(val_df_cleaned))
        metrics['ARIMA'] = calculate_metrics(val_df_cleaned['Total Demand (MW)'].values, arima_val_pred)
        val_predictions['ARIMA'] = arima_val_pred
        print(f"Completed ARIMA for {division}")

    # SARIMA
    if 'SARIMA' in models:
        forecast_df['SARIMA_Forecast'] = SARIMA_forecast(train_df_cleaned['Total Demand (MW)'].values, steps=forecast_steps)
        sarima_model = SARIMAX(train_df_cleaned['Total Demand (MW)'].values, order=(1, 1, 0), seasonal_order=(1, 1, 1, 7))
        sarima_fit = sarima_model.fit(disp=False)
        sarima_val_pred = sarima_fit.forecast(steps=len(val_df_cleaned))
        metrics['SARIMA'] = calculate_metrics(val_df_cleaned['Total Demand (MW)'].values, sarima_val_pred)
        val_predictions['SARIMA'] = sarima_val_pred
        print(f"Completed SARIMA for {division}")

    # Prophet
    if 'Prophet' in models:
        prophet_forecast = Prophet_forecast(train_df_cleaned, periods=forecast_steps)
        forecast_df['Prophet_Forecast'] = prophet_forecast[:, 0]
        forecast_df['Prophet_Lower'] = prophet_forecast[:, 1]
        forecast_df['Prophet_Upper'] = prophet_forecast[:, 2]
        prophet_data = train_df_cleaned[['Date', 'Total Demand (MW)']].rename(columns={'Date': 'ds', 'Total Demand (MW)': 'y'})
        prophet_model = Prophet()
        prophet_model.fit(prophet_data)
        future_val = prophet_model.make_future_dataframe(periods=len(val_df_cleaned))
        prophet_val_pred = prophet_model.predict(future_val)['yhat'].values[-len(val_df_cleaned):]
        metrics['Prophet'] = calculate_metrics(val_df_cleaned['Total Demand (MW)'].values, prophet_val_pred)
        val_predictions['Prophet'] = prophet_val_pred
        print(f"Completed Prophet for {division}")

    return df_cleaned, train_df_cleaned, val_df_cleaned, forecast_df, metrics, val_predictions, average_ger, average_cef

# Main execution
if __name__ == "__main__":
    divisions = list(DATASET_PATHS.keys())
    models = ["LSTM", "GRU", "Transformer", "ARIMA", "SARIMA", "Prophet"]
    forecast_steps = 365
    results = {}

    for division in divisions:
        print(f"Processing {division}...")
        df_cleaned, train_df_cleaned, val_df_cleaned, forecast_df, metrics, val_predictions, average_ger, average_cef = process_data_and_forecast(
            division, DATASET_PATHS[division], models, forecast_steps
        )
        if df_cleaned is not None:
            results[division] = {
                'df_cleaned': df_cleaned,
                'train_df_cleaned': train_df_cleaned,
                'val_df_cleaned': val_df_cleaned,
                'forecast_df': forecast_df,
                'metrics': metrics,
                'val_predictions': val_predictions,
                'average_ger': average_ger,
                'average_cef': average_cef
            }

    # Save results to testresult.pkl
    output_path = r"E:\xxx\1testresult.pkl"
    try:
        with open(output_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"Results saved to {output_path}")
    except Exception as e:
        print(f"Error saving results to {output_path}: {str(e)}")