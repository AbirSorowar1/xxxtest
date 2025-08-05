import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
from datetime import timedelta, datetime
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import warnings
warnings.filterwarnings("ignore")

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

# Sequence creation for LSTM and GRU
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
        st.error(f"ARIMA model failed: {str(e)}")
        return np.zeros((steps, 1))

# SARIMA forecast function
def SARIMA_forecast(data, steps=365):
    try:
        model = SARIMAX(data, order=(1, 1, 0), seasonal_order=(1, 1, 1, 7))
        model_fit = model.fit(disp=False)
        forecast = model_fit.forecast(steps=steps)
        return forecast.reshape(-1, 1)
    except Exception as e:
        st.error(f"SARIMA model failed: {str(e)}")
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
        st.error(f"Prophet model failed: {str(e)}")
        return np.zeros((periods, 3))

# Data validation function
def validate_data(df):
    required_columns = ['Date', 'during (Day Peak)(MW)', 'during(Ev. Peak)(MW)']
    if not all(col in df.columns for col in required_columns):
        st.error("Uploaded file must contain 'Date', 'during (Day Peak)(MW)', and 'during(Ev. Peak)(MW)' columns.")
        return False
    if df[required_columns].isnull().any().any():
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

# Process data and generate forecasts
def process_data_and_forecast(file, division, models, forecast_steps, progress_bar):
    df = pd.read_excel(file)
    if not validate_data(df):
        return None, None, None, None, None, None

    # Preprocess data
    handle_missing = st.session_state.get('handle_missing', 'interpolate')
    df_cleaned = preprocess_data(df, handle_missing)
    progress_bar.progress(10)

    # Split data
    train_size = int(0.8 * len(df_cleaned))
    train_df_cleaned = df_cleaned.iloc[:train_size]
    val_df_cleaned = df_cleaned.iloc[train_size:]

    # Scale data
    scaler = MinMaxScaler()
    scaled_train_demand = scaler.fit_transform(train_df_cleaned['Total Demand (MW)'].values.reshape(-1, 1))
    scaled_val_demand = scaler.transform(val_df_cleaned['Total Demand (MW)'].values.reshape(-1, 1))
    progress_bar.progress(20)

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
            for epoch in range(50):
                for xb, yb in train_loader:
                    optimizer_lstm.zero_grad()
                    outputs = model_lstm(xb)
                    loss = criterion(outputs, yb)
                    loss.backward()
                    optimizer_lstm.step()
            progress_bar.progress(40)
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
                metrics['LSTM'] = mean_absolute_error(y_val_actual, lstm_predictions)
                val_predictions['LSTM'] = lstm_predictions.flatten()[:len(val_df_cleaned)]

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
            for epoch in range(50):
                for xb, yb in train_loader:
                    optimizer_gru.zero_grad()
                    outputs = model_gru(xb)
                    loss = criterion(outputs, yb)
                    loss.backward()
                    optimizer_gru.step()
            progress_bar.progress(60)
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
                metrics['GRU'] = mean_absolute_error(y_val_actual, gru_predictions)
                val_predictions['GRU'] = gru_predictions.flatten()[:len(val_df_cleaned)]

    # ARIMA
    if 'ARIMA' in models:
        forecast_df['ARIMA_Forecast'] = ARIMA_forecast(train_df_cleaned['Total Demand (MW)'].values, steps=forecast_steps)
        arima_model = ARIMA(train_df_cleaned['Total Demand (MW)'].values, order=(5, 1, 0))
        arima_fit = arima_model.fit()
        arima_val_pred = arima_fit.forecast(steps=len(val_df_cleaned))
        metrics['ARIMA'] = mean_absolute_error(val_df_cleaned['Total Demand (MW)'].values, arima_val_pred)
        val_predictions['ARIMA'] = arima_val_pred
        progress_bar.progress(80)

    # SARIMA
    if 'SARIMA' in models:
        forecast_df['SARIMA_Forecast'] = SARIMA_forecast(train_df_cleaned['Total Demand (MW)'].values, steps=forecast_steps)
        sarima_model = SARIMAX(train_df_cleaned['Total Demand (MW)'].values, order=(1, 1, 0), seasonal_order=(1, 1, 1, 7))
        sarima_fit = sarima_model.fit(disp=False)
        sarima_val_pred = sarima_fit.forecast(steps=len(val_df_cleaned))
        metrics['SARIMA'] = mean_absolute_error(val_df_cleaned['Total Demand (MW)'].values, sarima_val_pred)
        val_predictions['SARIMA'] = sarima_val_pred
        progress_bar.progress(90)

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
        metrics['Prophet'] = mean_absolute_error(val_df_cleaned['Total Demand (MW)'].values, prophet_val_pred)
        val_predictions['Prophet'] = prophet_val_pred
        progress_bar.progress(100)

    return df_cleaned, train_df_cleaned, val_df_cleaned, forecast_df, metrics, val_predictions

# Generate PDF report
def generate_pdf_report(division, forecast_df, metrics):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    c.setFont("Helvetica", 12)
    c.drawString(100, 750, f"Demand Forecast Report for {division}")
    c.drawString(100, 730, "2025 Forecast Summary")
    y = 700
    for model, mae in metrics.items():
        c.drawString(100, y, f"{model} MAE: {mae:.2f}")
        y -= 20
    c.drawString(100, y, "Sample Forecast Data:")
    y -= 20
    for _, row in forecast_df.head(5).iterrows():
        c.drawString(100, y, f"{row['Date'].strftime('%Y-%m-%d')}: {', '.join([f'{k}: {v:.2f}' for k, v in row.items() if k != 'Date'])}")
        y -= 20
    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer

# Streamlit app
st.set_page_config(page_title="Demand Forecasting App", layout="wide")
st.title("Demand Forecasting for 9 Divisions in Bangladesh")

# Theme toggle
theme = st.sidebar.selectbox("Theme", ["Light", "Dark"])
plotly_template = "plotly_white" if theme == "Light" else "plotly_dark"

# Apply custom CSS for theme
if theme == "Dark":
    st.markdown("""
        <style>
        .stApp {
            background-color: #1E1E1E;
            color: #FFFFFF;
        }
        </style>
    """, unsafe_allow_html=True)

# Initialize session state for storing data
if 'division_data' not in st.session_state:
    st.session_state.division_data = {}

# Division selection
divisions = [
    "Dhaka", "Chittagong", "Rajshahi", "Khulna", "Barisal",
    "Sylhet", "Rangpur", "Mymensingh", "Comilla"
]
st.sidebar.subheader("Division Selection")
selected_divisions = st.sidebar.multiselect("Select Divisions", divisions, default=["Mymensingh"])

# Model selection
st.sidebar.subheader("Model Selection")
models = st.sidebar.multiselect("Select Models", ["LSTM", "GRU", "ARIMA", "SARIMA", "Prophet"], default=["LSTM", "GRU", "ARIMA", "SARIMA", "Prophet"])

# Forecast horizon
forecast_steps = st.sidebar.number_input("Forecast Horizon (days)", min_value=30, max_value=730, value=365, step=1)

# Data preprocessing options
st.sidebar.subheader("Data Preprocessing")
handle_missing = st.sidebar.selectbox("Handle Missing Values", ["Interpolate", "Drop"], key='handle_missing')

# Plot customization
st.sidebar.subheader("Plot Customization")
plot_colors = {
    'LSTM': st.sidebar.color_picker("LSTM Color", "#FF0000"),
    'GRU': st.sidebar.color_picker("GRU Color", "#00FF00"),
    'ARIMA': st.sidebar.color_picker("ARIMA Color", "#FFA500"),
    'SARIMA': st.sidebar.color_picker("SARIMA Color", "#800080"),
    'Prophet': st.sidebar.color_picker("Prophet Color", "#00FFFF")
}

# File uploader for each selected division
st.sidebar.subheader("Upload Data")
for division in selected_divisions:
    uploaded_file = st.sidebar.file_uploader(f"Upload Excel for {division}", type=["xlsx"], key=f"file_{division}")
    if uploaded_file:
        progress_bar = st.progress(0)
        try:
            df_cleaned, train_df_cleaned, val_df_cleaned, forecast_df, metrics, val_predictions = process_data_and_forecast(
                uploaded_file, division, models, forecast_steps, progress_bar
            )
            if df_cleaned is not None:
                st.session_state.division_data[division] = {
                    'df_cleaned': df_cleaned,
                    'train_df_cleaned': train_df_cleaned,
                    'val_df_cleaned': val_df_cleaned,
                    'forecast_df': forecast_df,
                    'metrics': metrics,
                    'val_predictions': val_predictions
                }
        except Exception as e:
            st.error(f"Error processing {division} data: {str(e)}")
        progress_bar.empty()

# Data exploration
if st.session_state.division_data:
    st.subheader("Data Exploration")
    selected_division = st.selectbox("Select Division for Exploration", selected_divisions)
    data = st.session_state.division_data[selected_division]['df_cleaned']
    st.write("Data Summary Statistics")
    st.write(data['Total Demand (MW)'].describe())
    
    # Historical data plot
    st.subheader("Historical Data")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Total Demand (MW)'], mode='lines', name='Historical Demand'))
    fig.update_layout(title="Historical Demand", xaxis_title="Date", yaxis_title="Demand (MW)", template=plotly_template)
    st.plotly_chart(fig)

    # Seasonality analysis (Prophet)
    if 'Prophet' in models:
        st.subheader("Seasonality Analysis")
        prophet_data = data[['Date', 'Total Demand (MW)']].rename(columns={'Date': 'ds', 'Total Demand (MW)': 'y'})
        model = Prophet()
        model.fit(prophet_data)
        future = model.make_future_dataframe(periods=0)
        forecast = model.predict(future)
        fig = model.plot_components(forecast)
        st.pyplot(fig)

# Date range selection
if st.session_state.division_data:
    st.subheader("Select Date Range for Visualization")
    min_date = min([st.session_state.division_data[div]['df_cleaned']['Date'].min() for div in selected_divisions])
    max_date = max([st.session_state.division_data[div]['forecast_df']['Date'].max() for div in selected_divisions])
    # Convert pandas.Timestamp to datetime.datetime
    min_date = min_date.to_pydatetime()
    max_date = max_date.to_pydatetime()
    date_range = st.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    # Convert date_input output to datetime for filtering
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        start_date = pd.Timestamp(start_date)
        end_date = pd.Timestamp(end_date)
    else:
        start_date, end_date = pd.Timestamp(min_date), pd.Timestamp(max_date)

# Aggregation options
st.sidebar.subheader("Aggregation")
aggregation = st.sidebar.selectbox("Aggregate Forecasts", ["Daily", "Weekly", "Monthly"])

# Display forecasts
for division in selected_divisions:
    if division in st.session_state.division_data:
        data = st.session_state.division_data[division]
        df_cleaned = data['df_cleaned']
        train_df_cleaned = data['train_df_cleaned']
        val_df_cleaned = data['val_df_cleaned']
        forecast_df = data['forecast_df']
        metrics = data['metrics']
        val_predictions = data['val_predictions']

        # Aggregate forecasts
        agg_forecast_df = forecast_df.copy()
        if aggregation == "Weekly":
            agg_forecast_df = agg_forecast_df.resample('W', on='Date').mean().reset_index()
        elif aggregation == "Monthly":
            agg_forecast_df = agg_forecast_df.resample('M', on='Date').mean().reset_index()

        # Filter by date range
        mask = (agg_forecast_df['Date'] >= start_date) & (agg_forecast_df['Date'] <= end_date)
        agg_forecast_df = agg_forecast_df[mask]

        # Display forecast table
        st.subheader(f"2025 Forecast for {division} ({aggregation})")
        st.dataframe(agg_forecast_df, use_container_width=True)

        # Model performance comparison
        st.subheader(f"Model Performance (MAE) for {division}")
        metrics_df = pd.DataFrame(list(metrics.items()), columns=['Model', 'MAE'])
        st.table(metrics_df)

        # Individual model plots
        for model in models:
            st.subheader(f"{model} Forecast for {division}")
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=train_df_cleaned['Date'], y=train_df_cleaned['Total Demand (MW)'],
                mode='lines', name='Train', line=dict(color='gray', dash='dash')
            ))
            fig.add_trace(go.Scatter(
                x=val_df_cleaned['Date'], y=val_df_cleaned['Total Demand (MW)'],
                mode='lines', name='Validation', line=dict(color='blue')
            ))
            if model in val_predictions:
                fig.add_trace(go.Scatter(
                    x=val_df_cleaned['Date'][-len(val_predictions[model]):], y=val_predictions[model],
                    mode='lines', name=f'{model} Validation', line=dict(color=plot_colors[model], dash='dot')
                ))
            fig.add_trace(go.Scatter(
                x=agg_forecast_df['Date'], y=agg_forecast_df[f'{model}_Forecast'],
                mode='lines', name=f'{model} Forecast', line=dict(color=plot_colors[model])
            ))
            if model == 'Prophet' and 'Prophet_Lower' in agg_forecast_df:
                fig.add_trace(go.Scatter(
                    x=agg_forecast_df['Date'], y=agg_forecast_df['Prophet_Lower'],
                    mode='lines', name='Prophet Lower', line=dict(color=plot_colors[model], dash='dash'), opacity=0.3
                ))
                fig.add_trace(go.Scatter(
                    x=agg_forecast_df['Date'], y=agg_forecast_df['Prophet_Upper'],
                    mode='lines', name='Prophet Upper', line=dict(color=plot_colors[model], dash='dash'), opacity=0.3
                ))
            fig.update_layout(
                title=f"{model} Forecast for {division} ({aggregation})",
                xaxis_title="Date",
                yaxis_title="Demand (MW)",
                showlegend=True,
                template=plotly_template,
                hovermode='x unified'
            )
            st.plotly_chart(fig)

        # Model summary bar chart (Total MW Demand for 2025)
        st.subheader(f"Model Summary (Total MW Demand for 2025) for {division}")
        total_demands = {}
        for model in models:
            if f'{model}_Forecast' in forecast_df:
                total_demand = forecast_df[f'{model}_Forecast'].sum()
                total_demands[model] = total_demand
        fig = go.Figure()
        for model in total_demands:
            fig.add_trace(go.Bar(
                x=[model],
                y=[total_demands[model]],
                name=model,
                marker_color=plot_colors[model]
            ))
        fig.update_layout(
            title=f"Total Forecasted MW Demand for 2025 ({division})",
            xaxis_title="Model",
            yaxis_title="Total Demand (MW)",
            showlegend=True,
            template=plotly_template
        )
        st.plotly_chart(fig)

        # Multi-division comparison plot
        if len(selected_divisions) > 1:
            st.subheader("Multi-Division Forecast Comparison")
            fig = go.Figure()
            for div in selected_divisions:
                if div in st.session_state.division_data:
                    div_forecast = st.session_state.division_data[div]['forecast_df']
                    if aggregation != "Daily":
                        div_forecast = div_forecast.resample('W' if aggregation == "Weekly" else 'M', on='Date').mean().reset_index()
                    mask = (div_forecast['Date'] >= start_date) & (div_forecast['Date'] <= end_date)
                    div_forecast = div_forecast[mask]
                    for model in models:
                        if f'{model}_Forecast' in div_forecast:
                            fig.add_trace(go.Scatter(
                                x=div_forecast['Date'], y=div_forecast[f'{model}_Forecast'],
                                mode='lines', name=f'{div} {model}', line=dict(color=plot_colors[model])
                            ))
            fig.update_layout(
                title="Multi-Division Forecast Comparison",
                xaxis_title="Date",
                yaxis_title="Demand (MW)",
                showlegend=True,
                template=plotly_template,
                hovermode='x unified'
            )
            st.plotly_chart(fig)

        # Download forecast data and report
        csv = forecast_df.to_csv(index=False)
        st.download_button(
            label=f"Download {division} Forecast Data",
            data=csv,
            file_name=f"2025_{division}_demand_forecasts.csv",
            mime="text/csv"
        )
        pdf_buffer = generate_pdf_report(division, forecast_df, metrics)
        st.download_button(
            label=f"Download {division} Forecast Report (PDF)",
            data=pdf_buffer,
            file_name=f"2025_{division}_forecast_report.pdf",
            mime="application/pdf"
        )