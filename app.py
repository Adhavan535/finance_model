"""
ML Finance Model Web Application
Easy-to-use interface for processing financial datasets with all classification models.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import KaggleDataLoader
from preprocessor import FinancialDataPreprocessor
from feature_engineer import FinancialFeatureEngineer
from models import FinanceMLModel
from evaluator import FinanceModelEvaluator
from visualizer import FinanceVisualizer
from utils import setup_logging, Timer, suppress_warnings

# Setup
suppress_warnings()

def main():
    st.set_page_config(
        page_title="ML Finance Model",
        page_icon=":chart_with_upwards_trend:",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("ML Finance Model - Easy Processing Application")
    st.markdown("Process any Kaggle financial dataset with all classification models")
    
    # Sidebar
    st.sidebar.header("Configuration")
    
    # Data Source Selection
    st.sidebar.subheader("Data Source")
    data_source = st.sidebar.selectbox(
        "Choose Data Source",
        ["Sample Data", "Upload CSV", "Kaggle Dataset"]
    )
    
    # Model Selection
    st.sidebar.subheader("Model Configuration")
    model_types = st.sidebar.multiselect(
        "Select Models to Train",
        ["Random Forest", "XGBoost", "LightGBM", "SVM", "Neural Network", "Logistic Regression", "Gradient Boosting"],
        default=["Random Forest", "XGBoost", "LightGBM"]
    )
    
    # Task Type
    task_type = st.sidebar.selectbox(
        "Task Type",
        ["Classification", "Regression"]
    )
    
    # Period Type
    period_type = st.sidebar.selectbox(
        "Time Period",
        ["Daily", "Weekly", "Monthly", "Yearly"]
    )
    
    # Main content area
    if data_source == "Sample Data":
        st.header("Sample Financial Data")
        st.info("Using generated sample data for demonstration")
        
        if st.button("Generate Sample Data"):
            with st.spinner("Generating sample financial data..."):
                data = generate_sample_data()
                st.session_state.data = data
                st.success(f"Generated {data.shape[0]} days of financial data")
                
                # Display data preview
                st.subheader("Data Preview")
                st.dataframe(data.head())
                
                # Display basic statistics
                st.subheader("Data Statistics")
                st.dataframe(data.describe())
                
                # Visualize data
                visualize_raw_data(data)
    
    elif data_source == "Upload CSV":
        st.header("Upload Financial Data")
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            with st.spinner("Loading and preprocessing data..."):
                data = pd.read_csv(uploaded_file)
                st.session_state.data = data
                st.success(f"Loaded data with shape: {data.shape}")
                
                # Display data preview
                st.subheader("Data Preview")
                st.dataframe(data.head())
                
                # Data info
                st.subheader("Data Information")
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"Shape: {data.shape}")
                    st.write(f"Columns: {list(data.columns)}")
                with col2:
                    st.write(f"Missing values: {data.isnull().sum().sum()}")
                    st.write(f"Data types: {data.dtypes.value_counts()}")
    
    elif data_source == "Kaggle Dataset":
        st.header("Kaggle Dataset")
        kaggle_dataset = st.text_input("Enter Kaggle dataset name (e.g., 'username/dataset-name')")
        
        if st.button("Load Kaggle Dataset"):
            if kaggle_dataset:
                with st.spinner("Loading Kaggle dataset..."):
                    try:
                        loader = KaggleDataLoader()
                        data = loader.load_dataset(kaggle_dataset, auto_preprocess=True)
                        st.session_state.data = data
                        st.success(f"Loaded dataset: {data.shape}")
                        
                        # Display data preview
                        st.subheader("Data Preview")
                        st.dataframe(data.head())
                        
                    except Exception as e:
                        st.error(f"Error loading dataset: {str(e)}")
                        st.info("Please ensure Kaggle API is configured correctly")
            else:
                st.warning("Please enter a Kaggle dataset name")
    
    # Feature Engineering Section
    if 'data' in st.session_state:
        st.header("Feature Engineering")
        
        if st.button("Engineer Features"):
            with st.spinner("Engineering features..."):
                data = st.session_state.data
                
                # Auto-detect OHLCV columns
                ohlcv_columns = detect_ohlcv_columns(data)
                
                # Feature engineering
                feature_engineer = FinancialFeatureEngineer()
                data_featured = feature_engineer.engineer_features(
                    data, ohlcv_columns=ohlcv_columns, period_type=period_type.lower()
                )
                
                st.session_state.featured_data = data_featured
                st.success(f"Created {data_featured.shape[1]} features from {data.shape[1]} columns")
                
                # Display feature info
                st.subheader("Feature Information")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Features", data_featured.shape[1])
                with col2:
                    st.metric("Numeric Features", len(data_featured.select_dtypes(include=[np.number]).columns))
                with col3:
                    st.metric("Original Features", data.shape[1])
                
                # Feature importance preview
                if 'Close' in data_featured.columns:
                    correlations = data_featured.corr()['Close'].abs().sort_values(ascending=False)
                    st.subheader("Top Correlated Features")
                    st.dataframe(correlations.head(10))
    
    # Model Training Section
    if 'featured_data' in st.session_state:
        st.header("Model Training & Evaluation")
        
        # Target selection
        data = st.session_state.featured_data
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        
        target_column = st.selectbox("Select Target Column", numeric_cols)
        
        if st.button("Train Models"):
            if not model_types:
                st.warning("Please select at least one model to train")
            else:
                with st.spinner("Training models..."):
                    # Preprocessing
                    preprocessor = FinancialDataPreprocessor()
                    features, target = preprocessor.preprocess(
                        data, target_column=target_column, period_type=period_type.lower()
                    )
                    
                    # Create classification target if needed
                    if task_type == "Classification":
                        target = create_classification_target(target)
                        st.info(f"Created classification target with {target.nunique()} classes")
                    
                    # Split data
                    splits = preprocessor.create_train_test_split(features, target)
                    
                    # Train models
                    model = FinanceMLModel()
                    results = {}
                    
                    progress_bar = st.progress(0)
                    for i, model_type in enumerate(model_types):
                        try:
                            st.write(f"Training {model_type}...")
                            
                            # Map model types to actual model names
                            model_mapping = {
                                "Random Forest": "random_forest",
                                "XGBoost": "xgboost", 
                                "LightGBM": "lightgbm",
                                "SVM": "svr_rbf",
                                "Neural Network": "lstm",
                                "Logistic Regression": "logistic_regression",
                                "Gradient Boosting": "gradient_boosting"
                            }
                            
                            if model_type == "Neural Network":
                                # Special handling for LSTM
                                lstm_results = model.train_lstm_model(
                                    splits['X_train'], splits['y_train'],
                                    splits['X_val'], splits['y_val'],
                                    epochs=20, batch_size=32
                                )
                                results[model_type] = lstm_results
                            else:
                                # Train individual model
                                actual_model_name = model_mapping.get(model_type, model_type.lower())
                                single_results = model.train(
                                    splits['X_train'], splits['y_train'],
                                    splits['X_val'], splits['y_val'],
                                    task_type='classification' if task_type == "Classification" else 'regression'
                                )
                                if actual_model_name in single_results:
                                    results[model_type] = single_results[actual_model_name]
                            
                            progress_bar.progress((i + 1) / len(model_types))
                            
                        except Exception as e:
                            st.error(f"Error training {model_type}: {str(e)}")
                    
                    st.session_state.results = results
                    st.session_state.splits = splits
                    st.success(f"Successfully trained {len(results)} models")
    
    # Results Section
    if 'results' in st.session_state:
        st.header("Model Results & Comparison")
        
        results = st.session_state.results
        splits = st.session_state.splits
        
        # Create comparison table
        comparison_data = []
        for model_name, result in results.items():
            if 'val_metrics' in result:
                metrics = result['val_metrics']
                comparison_data.append({
                    'Model': model_name,
                    'RMSE': metrics.get('rmse', 0),
                    'MAE': metrics.get('mae', 0),
                    'R²': metrics.get('r2', 0),
                    'Accuracy': metrics.get('accuracy', 0),
                    'F1': metrics.get('f1', 0)
                })
        
        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data)
            st.subheader("Model Comparison")
            st.dataframe(comparison_df.round(4))
            
            # Visualize comparison
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=["RMSE", "MAE", "R²", "Accuracy"],
                specs=[[{"type": "bar"}, {"type": "bar"}],
                       [{"type": "bar"}, {"type": "bar"}]]
            )
            
            fig.add_trace(go.Bar(x=comparison_df['Model'], y=comparison_df['RMSE'], name='RMSE'), row=1, col=1)
            fig.add_trace(go.Bar(x=comparison_df['Model'], y=comparison_df['MAE'], name='MAE'), row=1, col=2)
            fig.add_trace(go.Bar(x=comparison_df['Model'], y=comparison_df['R²'], name='R²'), row=2, col=1)
            fig.add_trace(go.Bar(x=comparison_df['Model'], y=comparison_df['Accuracy'], name='Accuracy'), row=2, col=2)
            
            fig.update_layout(height=600, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
            # Best model
            if task_type == "Regression":
                best_model = comparison_df.loc[comparison_df['RMSE'].idxmin(), 'Model']
            else:
                best_model = comparison_df.loc[comparison_df['Accuracy'].idxmax(), 'Model']
            
            st.success(f"Best Model: {best_model}")
    
    # Download Section
    if 'results' in st.session_state:
        st.header("Download Results")
        
        # Download results as CSV
        if comparison_data:
            results_df = pd.DataFrame(comparison_data)
            csv = results_df.to_csv(index=False)
            st.download_button(
                label="Download Model Comparison",
                data=csv,
                file_name="model_comparison.csv",
                mime="text/csv"
            )

def generate_sample_data():
    """Generate sample financial data."""
    dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
    n_days = len(dates)
    
    np.random.seed(42)
    initial_price = 100
    returns = np.random.normal(0.001, 0.02, n_days)
    prices = [initial_price]
    
    for ret in returns[1:]:
        prices.append(prices[-1] * (1 + ret))
    
    data = pd.DataFrame(index=dates)
    data['Close'] = prices
    data['Open'] = data['Close'].shift(1) * (1 + np.random.normal(0, 0.005, n_days))
    data['High'] = np.maximum(data['Open'], data['Close']) * (1 + np.abs(np.random.normal(0, 0.01, n_days)))
    data['Low'] = np.minimum(data['Open'], data['Close']) * (1 - np.abs(np.random.normal(0, 0.01, n_days)))
    data['Volume'] = np.random.lognormal(10, 1, n_days)
    
    data = data.ffill().dropna()
    return data

def detect_ohlcv_columns(data):
    """Auto-detect OHLCV columns."""
    ohlcv_mapping = {
        'open': ['Open', 'open', 'open_price'],
        'high': ['High', 'high', 'high_price'],
        'low': ['Low', 'low', 'low_price'],
        'close': ['Close', 'close', 'Price', 'price'],
        'volume': ['Volume', 'volume', 'vol']
    }
    
    detected = {}
    for key, possible_names in ohlcv_mapping.items():
        for name in possible_names:
            if name in data.columns:
                detected[key] = name
                break
    
    return detected

def create_classification_target(target):
    """Create classification target from regression target."""
    # Convert to binary classification (up/down)
    if isinstance(target, pd.Series):
        target_class = (target.diff() > 0).astype(int).fillna(0)
    else:
        target_class = pd.Series(np.diff(target) > 0, dtype=int).fillna(0)
    
    return target_class

def visualize_raw_data(data):
    """Visualize raw financial data."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=["Price Chart", "Volume", "Returns Distribution", "Price Statistics"],
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"type": "histogram"}, {"type": "bar"}]]
    )
    
    # Price chart
    fig.add_trace(go.Scatter(x=data.index, y=data['Close'], name='Close Price'), row=1, col=1)
    
    # Volume
    if 'Volume' in data.columns:
        fig.add_trace(go.Scatter(x=data.index, y=data['Volume'], name='Volume'), row=1, col=2)
    
    # Returns distribution
    returns = data['Close'].pct_change().dropna()
    fig.add_trace(go.Histogram(x=returns, name='Returns'), row=2, col=1)
    
    # Price statistics
    stats = data['Close'].describe()
    fig.add_trace(go.Bar(x=stats.index, y=stats.values, name='Statistics'), row=2, col=2)
    
    fig.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()
