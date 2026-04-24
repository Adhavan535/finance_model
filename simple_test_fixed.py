"""
Simple test for the ML Finance Model framework.
This test uses basic libraries to demonstrate the framework without complex dependencies.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

def create_sample_data():
    """Create sample financial data for testing."""
    print("Creating sample financial data...")
    
    # Generate dates
    dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
    n_days = len(dates)
    
    # Generate realistic price data
    np.random.seed(42)
    initial_price = 100
    
    # Create price series with trend and volatility
    returns = np.random.normal(0.001, 0.02, n_days)  # Daily returns
    prices = [initial_price]
    
    for ret in returns[1:]:
        prices.append(prices[-1] * (1 + ret))
    
    # Create OHLCV data
    data = pd.DataFrame(index=dates)
    data['Close'] = prices
    data['Open'] = data['Close'].shift(1) * (1 + np.random.normal(0, 0.005, n_days))
    data['High'] = np.maximum(data['Open'], data['Close']) * (1 + np.abs(np.random.normal(0, 0.01, n_days)))
    data['Low'] = np.minimum(data['Open'], data['Close']) * (1 - np.abs(np.random.normal(0, 0.01, n_days)))
    data['Volume'] = np.random.lognormal(10, 1, n_days)
    
    # Add target (next day's close)
    data['Target'] = data['Close'].shift(-1)
    
    # Clean data
    data = data.ffill().dropna()
    
    print(f"Generated data shape: {data.shape}")
    print(f"Date range: {data.index.min()} to {data.index.max()}")
    print(f"Columns: {list(data.columns)}")
    
    return data

def basic_feature_engineering(data):
    """Basic feature engineering without external libraries."""
    print("Performing basic feature engineering...")
    
    df = data.copy()
    
    # Price-based features
    df['price_change'] = df['Close'].pct_change()
    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # Moving averages
    for period in [5, 10, 20]:
        df[f'ma_{period}'] = df['Close'].rolling(period).mean()
        df[f'price_to_ma_{period}'] = df['Close'] / df[f'ma_{period}']
    
    # Volatility
    df['volatility_5'] = df['Close'].rolling(5).std()
    df['volatility_20'] = df['Close'].rolling(20).std()
    df['volatility_ratio'] = df['volatility_5'] / df['volatility_20']
    
    # Volume features
    df['volume_ma_10'] = df['Volume'].rolling(10).mean()
    df['volume_ratio'] = df['Volume'] / df['volume_ma_10']
    
    # Time features
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month
    df['quarter'] = df.index.quarter
    
    # Lag features
    for lag in [1, 2, 3, 5]:
        df[f'close_lag_{lag}'] = df['Close'].shift(lag)
    
    # Clean up
    df = df.dropna()
    
    print(f"Features created: {df.shape[1]}")
    return df

def simple_preprocessing(df):
    """Simple data preprocessing."""
    print("Preprocessing data...")
    
    # Handle missing values
    df = df.ffill().bfill()
    
    # Remove outliers using IQR method
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
    
    # Simple scaling (min-max)
    for col in numeric_cols:
        min_val = df[col].min()
        max_val = df[col].max()
        if max_val != min_val:
            df[col] = (df[col] - min_val) / (max_val - min_val)
    
    return df

def train_simple_model(X_train, y_train, X_test, y_test):
    """Train a simple linear regression model."""
    print("Training simple linear regression model...")
    
    # Simple linear regression using numpy
    # Add intercept term
    X_train_with_intercept = np.column_stack([np.ones(len(X_train)), X_train])
    X_test_with_intercept = np.column_stack([np.ones(len(X_test)), X_test])
    
    # Calculate coefficients using normal equation
    try:
        coefficients = np.linalg.inv(X_train_with_intercept.T @ X_train_with_intercept) @ X_train_with_intercept.T @ y_train
        
        # Make predictions
        y_pred = X_test_with_intercept @ coefficients
        
        # Calculate metrics
        mse = np.mean((y_test - y_pred) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y_test - y_pred))
        
        # R-squared
        ss_res = np.sum((y_test - y_pred) ** 2)
        ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        # Direction accuracy
        true_direction = np.diff(y_test) > 0
        pred_direction = np.diff(y_pred) > 0
        direction_accuracy = np.mean(true_direction == pred_direction) * 100
        
        print(f"Model Performance:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  R²: {r2:.4f}")
        print(f"  Direction Accuracy: {direction_accuracy:.2f}%")
        
        return y_pred, {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'direction_accuracy': direction_accuracy
        }
        
    except np.linalg.LinAlgError:
        print("Linear algebra error - using simple mean prediction")
        y_pred = np.full(len(y_test), np.mean(y_train))
        return y_pred, {'rmse': np.std(y_test), 'mae': np.mean(np.abs(y_test - np.mean(y_test))), 'r2': 0}

def create_visualizations(y_test, y_pred, data):
    """Create basic visualizations."""
    print("Creating visualizations...")
    
    # Create results directory
    results_dir = "examples/results/simple_test"
    os.makedirs(results_dir, exist_ok=True)
    
    # 1. Time series plot
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Original price data
    axes[0, 0].plot(data.index[-len(y_test):], data['Close'].iloc[-len(y_test):], label='Actual Price', linewidth=2)
    axes[0, 0].set_title('Actual Price (Test Period)')
    axes[0, 0].set_ylabel('Price')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Predictions vs actual
    axes[0, 1].plot(y_test.values, label='Actual', linewidth=2, alpha=0.8)
    axes[0, 1].plot(y_pred, label='Predicted', linewidth=2, alpha=0.8)
    axes[0, 1].set_title('Predictions vs Actual')
    axes[0, 1].set_ylabel('Price')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Scatter plot
    axes[1, 0].scatter(y_test, y_pred, alpha=0.6)
    axes[1, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[1, 0].set_xlabel('Actual Values')
    axes[1, 0].set_ylabel('Predicted Values')
    axes[1, 0].set_title('Predictions vs Actual Scatter')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Residuals
    residuals = y_test - y_pred
    axes[1, 1].plot(residuals.values, alpha=0.7)
    axes[1, 1].axhline(y=0, color='r', linestyle='--')
    axes[1, 1].set_xlabel('Time')
    axes[1, 1].set_ylabel('Residuals')
    axes[1, 1].set_title('Residuals Over Time')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{results_dir}/predictions_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Visualizations saved to {results_dir}/")

def main():
    """Main test function."""
    print("=== ML Finance Model - Simple Test ===\n")
    
    try:
        # 1. Create sample data
        data = create_sample_data()
        
        # 2. Feature engineering
        data_featured = basic_feature_engineering(data)
        
        # 3. Preprocessing
        data_processed = simple_preprocessing(data_featured)
        
        # 4. Train-test split (time-based)
        train_size = int(0.8 * len(data_processed))
        train_data = data_processed.iloc[:train_size]
        test_data = data_processed.iloc[train_size:]
        
        # Separate features and target
        feature_cols = [col for col in data_processed.columns if col not in ['Target', 'Close']]
        X_train = train_data[feature_cols].values
        y_train = train_data['Target'].values
        X_test = test_data[feature_cols].values
        y_test = test_data['Target'].values
        
        print(f"\nData split:")
        print(f"Train: {X_train.shape}")
        print(f"Test: {X_test.shape}")
        print(f"Features: {len(feature_cols)}")
        
        # 5. Train model
        y_pred, metrics = train_simple_model(X_train, y_train, X_test, y_test)
        
        # 6. Create visualizations
        create_visualizations(y_test, y_pred, data)
        
        # 7. Summary
        print("\n=== TEST SUMMARY ===")
        print(f"Dataset: {data.shape[0]} days of financial data")
        print(f"Features: {len(feature_cols)} engineered features")
        print(f"Model: Simple Linear Regression")
        print(f"Test RMSE: {metrics['rmse']:.4f}")
        print(f"Test R²: {metrics['r2']:.4f}")
        print(f"Direction Accuracy: {metrics['direction_accuracy']:.2f}%")
        
        print(f"\nSimple test completed successfully!")
        print(f"Check examples/results/simple_test/ for visualizations.")
        
        return True
        
    except Exception as e:
        print(f"Error in simple test: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\nSimple test completed successfully!")
    else:
        print("\nSimple test failed. Please check the error messages above.")
