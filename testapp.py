import streamlit as st
import pandas as pd
import pickle
from datetime import timedelta
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from prophet import Prophet
import warnings
warnings.filterwarnings("ignore")

# Generate PDF report
def generate_pdf_report(division, forecast_df, metrics):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    c.setFont("Helvetica", 12)
    c.drawString(100, 750, f"Demand Forecast Report for {division}")
    c.drawString(100, 730, "2025 Forecast Summary")
    y = 700
    for model, metric_dict in metrics.items():
        c.drawString(100, y, f"{model} - MAE: {metric_dict['MAE']:.2f}, RMSE: {metric_dict['RMSE']:.2f}, R2: {metric_dict['R2']:.2f}")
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

# Load precomputed results
def load_results():
    try:
        with open('testresult.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error("testresult.pkl not found. Please run testprecompute.py first.")
        return None
    except Exception as e:
        st.error(f"Error loading testresult.pkl: {e}")
        return None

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

# Load precomputed results
division_data = load_results()
if division_data is None:
    st.stop()

# Division selection
divisions = list(division_data.keys())
st.sidebar.subheader("Division Selection")
selected_divisions = st.sidebar.multiselect("Select Divisions", divisions, default=["Mymensingh"])

# Model selection
st.sidebar.subheader("Model Selection")
models = st.sidebar.multiselect("Select Models", ["LSTM", "GRU", "Transformer", "ARIMA", "SARIMA", "Prophet"], default=["LSTM", "GRU", "Transformer", "ARIMA", "SARIMA", "Prophet"])

# Forecast horizon (for display filtering, not computation)
forecast_steps = st.sidebar.number_input("Forecast Horizon (days)", min_value=30, max_value=730, value=365, step=1)

# Plot customization
st.sidebar.subheader("Plot Customization")
plot_colors = {
    'LSTM': st.sidebar.color_picker("LSTM Color", "#FF0000"),
    'GRU': st.sidebar.color_picker("GRU Color", "#00FF00"),
    'Transformer': st.sidebar.color_picker("Transformer Color", "#FF00FF"),
    'ARIMA': st.sidebar.color_picker("ARIMA Color", "#FFA500"),
    'SARIMA': st.sidebar.color_picker("SARIMA Color", "#800080"),
    'Prophet': st.sidebar.color_picker("Prophet Color", "#00FFFF")
}

# Data exploration
if division_data:
    st.subheader("Data Exploration")
    selected_division = st.selectbox("Select Division for Exploration", selected_divisions)
    data = division_data[selected_division]['df_cleaned']
    st.write("Data Summary Statistics")
    st.write(data['Total Demand (MW)'].describe())
    
    # Historical data plot
    st.subheader("Historical Data")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Total Demand (MW)'], mode='lines', name='Historical Demand'))
    fig.update_layout(title="Historical Data", xaxis_title="Date", yaxis_title="Demand (MW)", template=plotly_template)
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
if division_data:
    st.subheader("Select Date Range for Visualization")
    min_date = min([division_data[div]['df_cleaned']['Date'].min() for div in selected_divisions])
    max_date = max([division_data[div]['forecast_df']['Date'].max() for div in selected_divisions])
    min_date = min_date.to_pydatetime()
    max_date = max_date.to_pydatetime()
    date_range = st.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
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
    if division in division_data:
        data = division_data[division]
        df_cleaned = data['df_cleaned']
        train_df_cleaned = data['train_df_cleaned']
        val_df_cleaned = data['val_df_cleaned']
        forecast_df = data['forecast_df']
        metrics = data['metrics']
        val_predictions = data['val_predictions']

        # Filter forecast_df by selected models
        forecast_df = forecast_df[['Date'] + [f'{model}_Forecast' for model in models if f'{model}_Forecast' in forecast_df] +
                                 (['Prophet_Lower', 'Prophet_Upper'] if 'Prophet' in models and 'Prophet_Lower' in forecast_df else [])]

        # Truncate forecast to selected horizon
        forecast_df = forecast_df.iloc[:forecast_steps]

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
        st.subheader(f"Model Performance for {division}")
        metrics_df = pd.DataFrame([(model, metrics[model]['MAE'], metrics[model]['RMSE'], metrics[model]['R2']) 
                                  for model in ['LSTM', 'GRU', 'Transformer'] if model in metrics], 
                                  columns=['Model', 'MAE', 'RMSE', 'R2'])
        st.table(metrics_df)

        # Individual model plots
        for model in models:
            if f'{model}_Forecast' in agg_forecast_df:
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
                if div in division_data:
                    div_forecast = division_data[div]['forecast_df'][['Date'] + [f'{model}_Forecast' for model in models if f'{model}_Forecast' in division_data[div]['forecast_df']]]
                    div_forecast = div_forecast.iloc[:forecast_steps]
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