import streamlit as st
import pandas as pd
import plotly.graph_objs as go
import numpy as np
import pickle
from datetime import timedelta
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from prophet import Prophet
from plotly.subplots import make_subplots
import warnings
import os

warnings.filterwarnings("ignore")

# Set page config as the first Streamlit command
st.set_page_config(page_title="Demand Forecasting App", layout="wide")

# Set white background and black text with custom CSS
st.markdown("""
    <style>
    .stApp {
        background-color: #FFFFFF;
        color: #000000;
    }
    h1, h2, h3, h4, h5, h6, p, div, span, label, table, th, td {
        color: #000000 !important;
    }
    .stTable table, .stTable th, .stTable td {
        color: #000000 !important;
        background-color: #FFFFFF !important;
        border-color: #000000 !important;
    }
    .stDataFrame div, .stDataFrame span {
        color: #000000 !important;
    }
    </style>
""", unsafe_allow_html=True)

# Generate PDF report
def generate_pdf_report(division, forecast_df, metrics, average_ger, average_cef):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    c.setFont("Helvetica", 12)
    c.setFillColorRGB(0, 0, 0)  # Black text
    c.drawString(100, 750, f"Demand Forecast Report for {division}")
    c.drawString(100, 730, "2025 Forecast Summary")
    y = 700
    for model, metric_dict in metrics.items():
        c.drawString(100, y, f"{model} - MAE: {metric_dict['MAE']:.2f}, RMSE: {metric_dict['RMSE']:.2f}, R2: {metric_dict['R2']:.2f}")
        y -= 20
    c.drawString(100, y, f"Average GER (%): {average_ger:.2f}")
    y -= 20
    c.drawString(100, y, f"Average CEF (kg CO2e/MWh): {average_cef:.2f}")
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
    pickle_path = os.path.join(os.getcwd(), '1testresult.pkl')
    try:
        with open(pickle_path, 'rb') as f:
            data = pickle.load(f)
        required_keys = ['df_cleaned', 'train_df_cleaned', 'val_df_cleaned', 'forecast_df', 'metrics', 'val_predictions', 'average_ger', 'average_cef']
        for division in data:
            for key in required_keys:
                if key not in data[division]:
                    st.error(f"Missing key '{key}' for division '{division}' in 1testresult.pkl")
                    return None
        return data
    except FileNotFoundError:
        st.error(f"1testresult.pkl not found at {pickle_path}. Please run 1precompute.py first.")
        return None
    except Exception as e:
        st.error(f"Error loading 1testresult.pkl: {str(e)}")
        return None

# Streamlit app title
st.title("Forecasting Sustainable Energy Consumption And Green Energy Demand In Bangladesh Dashboard")

# Sidebar for controls
st.sidebar.subheader("Division Selection")
division_data = load_results()
if division_data is None:
    st.stop()
divisions = list(division_data.keys())
selected_divisions = st.sidebar.multiselect("Select Divisions", divisions, default=["Mymensingh"])

st.sidebar.subheader("Model Selection")
models = st.sidebar.multiselect("Select Models", ["LSTM", "GRU", "Transformer", "ARIMA", "SARIMA", "Prophet"], default=["LSTM", "GRU", "Transformer", "ARIMA", "SARIMA", "Prophet"])

st.sidebar.subheader("Forecast Horizon")
forecast_steps = st.sidebar.number_input("Forecast Horizon (days)", min_value=30, max_value=730, value=365, step=1)

st.sidebar.subheader("Plot Customization")
plot_colors = {
    'LSTM': st.sidebar.color_picker("LSTM Color", "#FF0000"),
    'GRU': st.sidebar.color_picker("GRU Color", "#00FF00"),
    'Transformer': st.sidebar.color_picker("Transformer Color", "#FF00FF"),
    'ARIMA': st.sidebar.color_picker("ARIMA Color", "#FFA500"),
    'SARIMA': st.sidebar.color_picker("SARIMA Color", "#800080"),
    'Prophet': st.sidebar.color_picker("Prophet Color", "#00FFFF")
}

st.sidebar.subheader("Aggregation")
aggregation = st.sidebar.selectbox("Aggregate Forecasts", ["Daily", "Weekly", "Monthly"])

# Data Exploration
if division_data:
    st.subheader("Data Exploration")
    col1, col2 = st.columns(2)
    with col1:
        st.write("Select Division for Exploration")
        selected_division = st.selectbox("Division", selected_divisions, key="data_exploration_division")
        data = division_data[selected_division]['df_cleaned']
        st.write("Data Summary Statistics")
        st.write(data['Total Demand (MW)'].describe())
    with col2:
        st.write("Average Metrics")
        st.write(f"Average GER (%): {division_data[selected_division]['average_ger']:.2f}")
        st.write(f"Average CEF (kg CO2e/MWh): {division_data[selected_division]['average_cef']:.2f}")

    # Historical Data Plot
    st.subheader("Historical Data")
    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data['Date'], y=data['Total Demand (MW)'], mode='lines', name='Historical Demand', line=dict(color='#000000')))
        fig.update_layout(
            title="Historical Data",
            xaxis_title="Date",
            yaxis_title="Demand (MW)",
            template="plotly_white",
            font=dict(color="#000000")
        )
        st.plotly_chart(fig, use_container_width=True)

    # Seasonality Analysis (Prophet)
    if 'Prophet' in models:
        with col2:
            st.write("Seasonality Analysis")
            prophet_data = data[['Date', 'Total Demand (MW)']].rename(columns={'Date': 'ds', 'Total Demand (MW)': 'y'})
            try:
                model = Prophet()
                model.fit(prophet_data)
                future = model.make_future_dataframe(periods=0)
                forecast = model.predict(future)
                fig = model.plot_components(forecast)
                st.pyplot(fig)
            except Exception as e:
                st.error(f"Error in Prophet seasonality analysis: {str(e)}")

    # GER and CEF Radial Gauge Charts
    st.subheader("GER and CEF Radial Gauge Charts")
    for i in range(0, len(selected_divisions), 2):
        col1, col2 = st.columns(2)
        for j, division in enumerate(selected_divisions[i:i+2]):
            container = col1 if j % 2 == 0 else col2
            with container:
                st.write(f"Radial Gauge Charts for {division}")
                ger_value = division_data[division]['average_ger']
                cef_value = division_data[division]['average_cef']
                if ger_value is None or np.isnan(ger_value):
                    st.warning(f"Invalid GER value for {division}. Setting to 0.")
                    ger_value = 0
                if cef_value is None or np.isnan(cef_value):
                    st.warning(f"Invalid CEF value for {division}. Setting to 400.")
                    cef_value = 400
                fig = make_subplots(
                    rows=1, cols=2,
                    specs=[[{'type': 'indicator'}, {'type': 'indicator'}]],
                    subplot_titles=[f"GER (%) for {division}", f"CEF (kg CO2e/MWh) for {division}"]
                )
                fig.add_trace(
                    go.Indicator(
                        mode="gauge+number",
                        value=ger_value,
                        gauge={
                            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#000000"},
                            'bar': {'color': "#00FF00"},
                            'steps': [
                                {'range': [0, 50], 'color': "#FF9999"},
                                {'range': [50, 75], 'color': "#FFFF99"},
                                {'range': [75, 100], 'color': "#99FF99"}
                            ],
                            'threshold': {
                                'line': {'color': "#000000", 'width': 4},
                                'thickness': 0.75,
                                'value': ger_value
                            }
                        }
                    ),
                    row=1, col=1
                )
                fig.add_trace(
                    go.Indicator(
                        mode="gauge+number",
                        value=cef_value,
                        gauge={
                            'axis': {'range': [400, 800], 'tickwidth': 1, 'tickcolor': "#000000"},
                            'bar': {'color': "#FF0000"},
                            'steps': [
                                {'range': [400, 533], 'color': "#99FF99"},
                                {'range': [533, 666], 'color': "#FFFF99"},
                                {'range': [666, 800], 'color': "#FF9999"}
                            ],
                            'threshold': {
                                'line': {'color': "#000000", 'width': 4},
                                'thickness': 0.75,
                                'value': cef_value
                            }
                        }
                    ),
                    row=1, col=2
                )
                fig.update_layout(
                    height=400,
                    margin=dict(l=20, r=20, t=50, b=20),
                    template="plotly_white",
                    font=dict(color="#000000")
                )
                st.plotly_chart(fig, use_container_width=True)

# Date Range Selection
if division_data:
    st.subheader("Select Date Range for Visualization")
    col1, col2 = st.columns(2)
    with col1:
        try:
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
        except Exception as e:
            st.error(f"Error in date range selection: {str(e)}")
            st.stop()

# Display Forecasts
for division in selected_divisions:
    if division in division_data:
        data = division_data[division]
        df_cleaned = data['df_cleaned']
        train_df_cleaned = data['train_df_cleaned']
        val_df_cleaned = data['val_df_cleaned']
        forecast_df = data['forecast_df']
        metrics = data['metrics']
        val_predictions = data['val_predictions']
        average_ger = data['average_ger']
        average_cef = data['average_cef']

        forecast_df = forecast_df[['Date'] + [f'{model}_Forecast' for model in models if f'{model}_Forecast' in forecast_df] +
                                 (['Prophet_Lower', 'Prophet_Upper'] if 'Prophet' in models and 'Prophet_Lower' in forecast_df else [])]
        forecast_df = forecast_df.iloc[:forecast_steps]
        agg_forecast_df = forecast_df.copy()
        try:
            if aggregation == "Weekly":
                agg_forecast_df = agg_forecast_df.resample('W', on='Date').mean().reset_index()
            elif aggregation == "Monthly":
                agg_forecast_df = agg_forecast_df.resample('M', on='Date').mean().reset_index()
        except Exception as e:
            st.error(f"Error in aggregating forecasts for {division}: {str(e)}")
            continue
        mask = (agg_forecast_df['Date'] >= start_date) & (agg_forecast_df['Date'] <= end_date)
        agg_forecast_df = agg_forecast_df[mask]

        # Forecast Table and Model Performance
        st.subheader(f"2025 Forecast for {division} ({aggregation})")
        col1, col2 = st.columns(2)
        with col1:
            st.write("Forecast Data")
            st.dataframe(agg_forecast_df, use_container_width=True)
        with col2:
            st.write("Model Performance")
            metrics_df = pd.DataFrame([(model, metrics[model]['MAE'], metrics[model]['RMSE'], metrics[model]['R2'])
                                      for model in ['LSTM', 'GRU', 'Transformer'] if model in metrics],
                                      columns=['Model', 'MAE', 'RMSE', 'R2'])
            st.table(metrics_df)

        # Individual Model Plots
        for i in range(0, len(models), 2):
            col1, col2 = st.columns(2)
            for j, model in enumerate(models[i:i+2]):
                if f'{model}_Forecast' in agg_forecast_df:
                    container = col1 if j % 2 == 0 else col2
                    with container:
                        st.write(f"{model} Forecast")
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=train_df_cleaned['Date'], y=train_df_cleaned['Total Demand (MW)'],
                            mode='lines', name='Train', line=dict(color='#808080', dash='dash')
                        ))
                        fig.add_trace(go.Scatter(
                            x=val_df_cleaned['Date'], y=val_df_cleaned['Total Demand (MW)'],
                            mode='lines', name='Validation', line=dict(color='#0000FF')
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
                            template="plotly_white",
                            font=dict(color="#000000"),
                            hovermode='x unified'
                        )
                        st.plotly_chart(fig, use_container_width=True)

        # Model Summary Bar Chart
        st.subheader(f"Model Summary (Total MW Demand for 2025) for {division}")
        total_demands = {model: forecast_df[f'{model}_Forecast'].sum() for model in models if f'{model}_Forecast' in forecast_df}
        col1, col2 = st.columns(2)
        with col1:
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
                template="plotly_white",
                font=dict(color="#000000")
            )
            st.plotly_chart(fig, use_container_width=True)

        # Multi-Division Comparison Plot
        if len(selected_divisions) > 1:
            st.subheader("Multi-Division Forecast Comparison")
            col1, col2 = st.columns(2)
            with col1:
                fig = go.Figure()
                for div in selected_divisions:
                    if div in division_data:
                        div_forecast = division_data[div]['forecast_df'][['Date'] + [f'{model}_Forecast' for model in models if f'{model}_Forecast' in division_data[div]['forecast_df']]]
                        div_forecast = div_forecast.iloc[:forecast_steps]
                        if aggregation != "Daily":
                            try:
                                div_forecast = div_forecast.resample('W' if aggregation == "Weekly" else 'M', on='Date').mean().reset_index()
                            except Exception as e:
                                st.error(f"Error in aggregating multi-division forecast for {div}: {str(e)}")
                                continue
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
                    template="plotly_white",
                    font=dict(color="#000000"),
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)

        # Download Buttons
        with col2:
            csv = forecast_df.to_csv(index=False)
            st.download_button(
                label=f"Download {division} Forecast Data",
                data=csv,
                file_name=f"2025_{division}_demand_forecasts.csv",
                mime="text/csv"
            )
            pdf_buffer = generate_pdf_report(division, forecast_df, metrics, average_ger, average_cef)
            st.download_button(
                label=f"Download {division} Forecast Report (PDF)",
                data=pdf_buffer,
                file_name=f"2025_{division}_forecast_report.pdf",
                mime="application/pdf"
            )