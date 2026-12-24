from datetime import timedelta
import os

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

import mlflow
from mlflow.tracking import MlflowClient


HISTORICAL_DATA_PATH = "/app/data/energy_data.csv"
FORECAST_DATA_PATH = "/app/data/processed/latest_forecast.csv"
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT_NAME = "Energy_Demand_Forecasting_Prophet"
MWH_PER_GWH = 1000
ACCENT = "#F2B135"
NEUTRAL = "#4D5662"


st.set_page_config(
    page_title="Energy Demand Forecast",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] {
        background-color: #0E1117;
    }
    [data-testid="stHeader"] {
        background-color: rgba(0,0,0,0);
    }
    [data-testid="stSidebar"] {
        background-color: #161B22;
        border-right: 1px solid #30363D;
    }
    .metric-card-container {
        background-color: #161B22;
        border: 1px solid #30363D;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        height: 140px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .metric-label {
        font-size: 14px;
        color: #8B949E;
        margin-bottom: 5px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #E6EDF3;
    }
    .metric-delta {
        font-size: 14px;
        color: #9198A1;
    }
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
        color: #E6EDF3;
    }
    .stDataFrame {
        border: 1px solid #30363D;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)



@st.cache_data(ttl=3600)
def load_combined_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and combine historical and forecast data.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: Historical and forecast dataframes.
    """
    df_hist = pd.DataFrame(columns=['ds', 'y', 'type'])
    df_forecast = pd.DataFrame(columns=['ds', 'yhat', 'type'])

    if os.path.exists(HISTORICAL_DATA_PATH):
        try:
            df_temp = pd.read_csv(HISTORICAL_DATA_PATH)
            df_temp.columns = df_temp.columns.str.lower().str.strip()
            
            if 'year' in df_temp.columns and 'week' in df_temp.columns:
                df_temp['ds'] = pd.to_datetime(
                    df_temp['year'].astype(str) + '-' + df_temp['week'].astype(str).str.zfill(2) + '-1',
                    format='%G-%V-%u',
                    errors='coerce'
                )
            
            map_cols = {
                'val_cargaenergiahomwmed': 'y', 
                'carga': 'y', 
                'load': 'y'
            }
            df_temp.rename(columns=map_cols, inplace=True)

            if 'ds' in df_temp.columns and 'y' in df_temp.columns:
                df_temp = df_temp.dropna(subset=['ds'])
                df_temp['type'] = 'Historical'
                df_temp = df_temp.sort_values('ds')
                df_hist = df_temp[['ds', 'y', 'type']].copy()
                df_hist['y'] /= MWH_PER_GWH
            else:
                st.error(f"CSV Structure Error. Found columns: {list(df_temp.columns)}")

        except Exception as e:
            st.error(f"Error processing historical data: {e}")
    
    if os.path.exists(FORECAST_DATA_PATH):
        try:
            df_forecast = pd.read_csv(FORECAST_DATA_PATH)
            df_forecast['ds'] = pd.to_datetime(df_forecast['ds'])
            df_forecast['type'] = 'Forecast'
            df_forecast[['yhat', 'yhat_lower', 'yhat_upper']] /= MWH_PER_GWH

        except Exception as e:
            st.error(f"Error reading forecast file: {e}")

    return df_hist, df_forecast


def get_mlflow_metadata() -> mlflow.entities.Run | None:
    """Retrieve the latest MLflow run metadata for the Prophet model.
        Returns:
        mlflow.entities.Run | None: Latest run or None if not found.
    """
    try:
        mlflow.set_tracking_uri(MLFLOW_URI)
        client = MlflowClient()
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        
        if experiment:
            runs = client.search_runs(
                experiment_ids=[experiment.experiment_id],
                filter_string="tags.model_type = 'Prophet'",
                order_by=["attribute.start_time DESC"],
                max_results=1
            )
            return runs[0] if runs else None
    except Exception:
        return None


def display_kpi_card(label, value, subtext=None, color_bar=NEUTRAL):
    st.markdown(f"""
    <div class="metric-card-container" style="border-left: 4px solid {color_bar};">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-delta">{subtext if subtext else ''}</div>
    </div>
    """, unsafe_allow_html=True)

df_hist, df_forecast = load_combined_data()

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3103/3103446.png", width=50)
    st.title("Controls")
    st.markdown("---")
    
    if not df_hist.empty:
        min_date = df_hist['ds'].min().date()
        max_date = (df_forecast['ds'].max() if not df_forecast.empty else df_hist['ds'].max()).date()
        
        start_date = st.date_input("Start Date", value=max_date - timedelta(days=365), min_value=min_date, max_value=max_date)
        end_date = st.date_input("End Date", value=max_date, min_value=min_date, max_value=max_date)
    else:
        start_date, end_date = None, None

    st.markdown("### Visualization Layers")
    show_confidence = st.toggle("Show Prediction Interval (80%)", value=True)
    show_history = st.toggle("Show Historical Data", value=True)
    
    st.markdown("---")
    st.caption("Load: ONS. Weather: Open-Meteo. Model: Prophet.")

col_title, col_status = st.columns([3, 1])
with col_title:
    st.title("Brazilian Power Load")
    st.markdown("#### Weekly energy, history and next week")

latest_run = get_mlflow_metadata()

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

metrics = latest_run.data.metrics if latest_run else {}


def percent(name):
    return f"{metrics[name]:.1f}%" if name in metrics else "--"


with kpi1:
    if not df_forecast.empty:
        week = df_forecast['ds'].iloc[-1]
        display_kpi_card("Next week", f"{df_forecast['yhat'].iloc[-1]:,.0f} GWh", f"From {week:%b %d, %Y}", ACCENT)
    else:
        display_kpi_card("Next week", "--", "Run next_week_forecast", ACCENT)

with kpi2:
    display_kpi_card("Model error", percent("backtest_mape"), "MAPE, weeks not used in training")

with kpi3:
    display_kpi_card("Error of a simple rule", percent("rule_last_complete_week_mape"), "Repeating the last complete week")

with kpi4:
    params = latest_run.data.params if latest_run else {}
    display_kpi_card("Trained on", f"{params['weeks']} weeks" if "weeks" in params else "--",
                     f"Up to {params['last_week']}" if "last_week" in params else "Run train_energy_demand_prophet")

st.markdown("###") 

if df_hist.empty and df_forecast.empty:
    st.warning("Waiting for data pipeline...")
else:
    mask_hist = (df_hist['ds'].dt.date >= start_date) & (df_hist['ds'].dt.date <= end_date)
    df_hist_filtered = df_hist.loc[mask_hist]
    
    mask_forecast = (df_forecast['ds'].dt.date >= start_date)
    df_forecast_filtered = df_forecast.loc[mask_forecast]

    fig = go.Figure()

    if show_history and not df_hist_filtered.empty:
        fig.add_trace(go.Scatter(
            x=df_hist_filtered['ds'], 
            y=df_hist_filtered['y'],
            mode='lines',
            name='Actual load',
            line=dict(color='#9198A1', width=2.5),
            hovertemplate='%{y:,.0f} GWh<extra>History</extra>'
        ))

    if not df_forecast_filtered.empty:
        interval = dict(
            type='data',
            symmetric=False,
            array=df_forecast_filtered['yhat_upper'] - df_forecast_filtered['yhat'],
            arrayminus=df_forecast_filtered['yhat'] - df_forecast_filtered['yhat_lower'],
            thickness=2,
            width=8,
        )
        fig.add_trace(go.Scatter(
            x=df_forecast_filtered['ds'],
            y=df_forecast_filtered['yhat'],
            mode='lines+markers',
            name='Forecast',
            line=dict(color=ACCENT, width=3),
            marker=dict(size=12, color=ACCENT),
            error_y=interval if show_confidence else None,
            hovertemplate='%{y:,.0f} GWh<extra>Forecast</extra>'
        ))

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#E6EDF3', family="Inter, sans-serif"),
        height=550,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis=dict(
            showgrid=True, 
            gridcolor='#30363D',
            showline=True,
            linecolor='#30363D',
            rangeslider=dict(visible=False)
        ),
        yaxis=dict(
            showgrid=True, 
            gridcolor='#30363D', 
            zeroline=False,
            title="GWh per week"
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor='rgba(0,0,0,0)'
        ),
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("###")
    
    with st.container():
        col_data, col_actions = st.columns([4, 1])
        with col_data:
            if not df_forecast.empty:
                display_df = df_forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
                display_df.columns = ['Date', 'Forecast (GWh)', 'Lower Bound', 'Upper Bound']
                st.dataframe(
                    display_df.head(100), 
                    hide_index=True, 
                    use_container_width=True,
                    height=300
                )
            else:
                st.info("No forecast data available.")
        
        with col_actions:
            st.markdown("#### Actions")
            if not df_forecast.empty:
                csv = df_forecast.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name='forecast_export.csv',
                    mime='text/csv',
                    use_container_width=True
                )
