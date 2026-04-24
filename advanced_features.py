"""
Advanced features example for the ML Finance Model framework.
Demonstrates LSTM training, ensemble methods, and advanced evaluation.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import pandas as pd
import numpy as np
from data_loader import KaggleDataLoader
from preprocessor import FinancialDataPreprocessor
from feature_engineer import FinancialFeatureEngineer
from models import FinanceMLModel
from evaluator import FinanceModelEvaluator
from visualizer import FinanceVisualizer
from utils import setup_logging, Timer, suppress_warnings

def advanced_lstm_example():
    """Demonstrate LSTM model training for time series forecasting."""
    
    print("=== Advanced LSTM Example ===\n")
    
    # Generate sample data
    print("1. Generating sample time series data...")
    with Timer("Data Generation"):
        dates = pd.date_range(start='2018-01-01', end='2023-12-31', freq='D')
        n_days = len(dates)
        
        # Create more complex price patterns
        np.random.seed(42)
        t = np.arange(n_days)
        
        # Add trend, seasonality, and noise
        trend = 0.001 * t
        seasonal = 5 * np.sin(2 * np.pi * t / 365.25) + 2 * np.sin(2 * np.pi * t / 30)
        noise = np.random.normal(0, 2, n_days)
        
        prices = 100 + trend + seasonal + noise
        
        # Create OHLCV data
        data = pd.DataFrame(index=dates)
        data['Close'] = prices
        data['Open'] = data['Close'].shift(1) * (1 + np.random.normal(0, 0.005, n_days))
        data['High'] = np.maximum(data['Open'], data['Close']) * (1 + np.abs(np.random.normal(0, 0.01, n_days)))
        data['Low'] = np.minimum(data['Open'], data['Close']) * (1 - np.abs(np.random.normal(0, 0.01, n_days)))
        data['Volume'] = np.random.lognormal(10, 1, n_days)
        
        # Add technical indicators as features
        data['SMA_20'] = data['Close'].rolling(20).mean()
        data['RSI'] = 100 - (100 / (1 + data['Close'].diff().clip(lower=0).rolling(14).mean() / 
                                         abs(data['Close'].diff().clip(upper=0)).rolling(14).mean()))
        
        data = data.dropna()
        
    print(f"Generated data shape: {data.shape}")
    
    # 2. Preprocessing for LSTM
    print("2. Preprocessing data for LSTM...")
    with Timer("LSTM Preprocessing"):
        preprocessor = FinancialDataPreprocessor(scaler_type='minmax', handle_outliers=True)
        
        # Define target
        data['Target'] = data['Close'].shift(-5)  # Predict 5 days ahead
        data = data.dropna()
        
        target_column = 'Target'
        features, target = preprocessor.preprocess(data, target_column=target_column, period_type='daily')
        
        # Create splits
        splits = preprocessor.create_train_test_split(features, target, test_size=0.2, validation_size=0.1)
        
    print(f"LSTM features shape: {features.shape}")
    
    # 3. Train LSTM Model
    print("3. Training LSTM model...")
    with Timer("LSTM Training"):
        model = FinanceMLModel()
        
        lstm_results = model.train_lstm_model(
            splits['X_train'], splits['y_train'],
            splits['X_val'], splits['y_val'],
            sequence_length=30,
            epochs=50,
            batch_size=32
        )
        
    print(f"LSTM Training RMSE: {lstm_results['train_metrics']['rmse']:.4f}")
    print(f"LSTM Validation RMSE: {lstm_results['val_metrics']['rmse']:.4f}")
    
    # 4. Compare with traditional models
    print("4. Training traditional models for comparison...")
    with Timer("Traditional Models"):
        traditional_results = model.train(
            splits['X_train'], splits['y_train'],
            splits['X_val'], splits['y_val'],
            task_type='regression'
        )
    
    # 5. Ensemble predictions
    print("5. Creating ensemble predictions...")
    with Timer("Ensemble"):
        # Get predictions from all models
        X_test_processed = preprocessor._scale_features(splits['X_test'])
        
        # LSTM predictions
        lstm_pred = lstm_results['model'].predict(
            model._prepare_sequences(X_test_processed, pd.Series([0]*len(X_test_processed)), 30)[0]
        ).flatten()
        
        # Traditional model predictions
        best_traditional = model.get_best_model()
        traditional_pred = model.predict(X_test_processed[best_traditional])
        
        # Ensemble (weighted average)
        ensemble_pred = 0.6 * lstm_pred + 0.4 * traditional_pred
        
    # 6. Comprehensive evaluation
    print("6. Comprehensive evaluation...")
    with Timer("Evaluation"):
        evaluator = FinanceModelEvaluator()
        
        # Evaluate all models
        lstm_eval = evaluator.evaluate_model(splits['y_test'], lstm_pred, task_type='regression')
        traditional_eval = evaluator.evaluate_model(splits['y_test'], traditional_pred, task_type='regression')
        ensemble_eval = evaluator.evaluate_model(splits['y_test'], ensemble_pred, task_type='regression')
        
        # Backtest ensemble
        ensemble_backtest = evaluator.backtest_strategy(splits['y_test'], ensemble_pred, initial_capital=10000)
        
    # 7. Results comparison
    print("\n=== MODEL COMPARISON ===")
    models_comparison = {
        'LSTM': lstm_eval,
        'Traditional': traditional_eval,
        'Ensemble': ensemble_eval
    }
    
    comparison_df = pd.DataFrame({
        model: {'RMSE': eval_results['rmse'], 'R²': eval_results['r2'], 'MAE': eval_results['mae']}
        for model, eval_results in models_comparison.items()
    }).T
    
    print(comparison_df.round(4))
    
    print(f"\nEnsemble Backtest Results:")
    for metric, value in ensemble_backtest['metrics'].items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.4f}")
    
    # 8. Advanced visualizations
    print("\n7. Creating advanced visualizations...")
    with Timer("Advanced Visualizations"):
        visualizer = FinanceVisualizer()
        
        # Multi-model prediction comparison
        fig1 = visualizer.plot_time_series(
            pd.DataFrame({
                'Actual': splits['y_test'],
                'LSTM': lstm_pred,
                'Traditional': traditional_pred,
                'Ensemble': ensemble_pred
            }),
            columns=['Actual', 'LSTM', 'Traditional', 'Ensemble'],
            title="Model Predictions Comparison"
        )
        
        # LSTM training history
        fig2, ax = plt.subplots(figsize=(12, 6))
        ax.plot(lstm_results['history']['loss'], label='Training Loss')
        ax.plot(lstm_results['history']['val_loss'], label='Validation Loss')
        ax.set_title('LSTM Training History')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Ensemble backtest
        fig3 = visualizer.plot_backtest_results(ensemble_backtest, title="Ensemble Strategy Backtest")
        
        # Model comparison chart
        fig4 = visualizer.plot_model_comparison(comparison_df.reset_index(), metric='rmse', 
                                              title="Model RMSE Comparison")
    
    # 9. Save results
    print("\n8. Saving advanced results...")
    results_dir = "examples/results/advanced_lstm"
    os.makedirs(results_dir, exist_ok=True)
    
    # Save models
    model.save_model('lstm', f"{results_dir}/lstm_model.h5")
    model.save_model(best_traditional, f"{results_dir}/traditional_model.pkl")
    
    # Save results
    evaluator.save_evaluation_results(
        f"{results_dir}/advanced_results.json",
        {
            'lstm_results': lstm_eval,
            'traditional_results': traditional_eval,
            'ensemble_results': ensemble_eval,
            'backtest_results': ensemble_backtest,
            'model_comparison': comparison_df.to_dict()
        }
    )
    
    # Save plots
    visualizer.save_plot(fig1, f"{results_dir}/model_comparison.png")
    visualizer.save_plot(fig2, f"{results_dir}/lstm_training_history.png")
    visualizer.save_plot(fig3, f"{results_dir}/ensemble_backtest.png")
    visualizer.save_plot(fig4, f"{results_dir}/rmse_comparison.png")
    
    print(f"Advanced results saved to {results_dir}/")
    
    return {
        'lstm_results': lstm_results,
        'traditional_results': traditional_results,
        'ensemble_results': ensemble_eval,
        'backtest_results': ensemble_backtest,
        'comparison_df': comparison_df
    }

def rolling_window_analysis():
    """Demonstrate rolling window evaluation for model stability."""
    
    print("\n=== Rolling Window Analysis ===\n")
    
    # Generate longer time series
    print("1. Generating extended time series...")
    dates = pd.date_range(start='2015-01-01', end='2023-12-31', freq='D')
    n_days = len(dates)
    
    np.random.seed(42)
    trend = 0.0005 * np.arange(n_days)
    seasonal = 3 * np.sin(2 * np.pi * np.arange(n_days) / 365.25)
    noise = np.random.normal(0, 1.5, n_days)
    
    prices = 50 + trend + seasonal + noise
    
    data = pd.DataFrame(index=dates, data={'Price': prices})
    data['Returns'] = data['Price'].pct_change()
    data = data.dropna()
    
    # 2. Train model
    print("2. Training model for rolling analysis...")
    preprocessor = FinancialDataPreprocessor()
    features, target = preprocessor.preprocess(data, target_column='Price', period_type='daily')
    
    splits = preprocessor.create_train_test_split(features, target, test_size=0.3)
    
    model = FinanceMLModel()
    results = model.train(splits['X_train'], splits['y_train'], splits['X_val'], splits['y_val'])
    
    # 3. Rolling window evaluation
    print("3. Performing rolling window evaluation...")
    with Timer("Rolling Evaluation"):
        evaluator = FinanceModelEvaluator()
        
        # Make predictions
        best_model = model.get_best_model()
        X_test_processed = preprocessor._scale_features(splits['X_test'])
        y_pred = model.predict(X_test_processed[best_model])
        
        # Rolling evaluation
        rolling_results = evaluator.rolling_window_evaluation(
            splits['y_test'], y_pred, window_size=60
        )
        
    # 4. Visualize rolling metrics
    print("4. Visualizing rolling metrics...")
    visualizer = FinanceVisualizer()
    
    fig1 = visualizer.plot_rolling_metrics(
        rolling_results, 
        metrics=['rmse', 'mae', 'r2'],
        title="Rolling Window Performance Metrics"
    )
    
    # Save results
    results_dir = "examples/results/rolling_analysis"
    os.makedirs(results_dir, exist_ok=True)
    
    rolling_results.to_csv(f"{results_dir}/rolling_metrics.csv")
    visualizer.save_plot(fig1, f"{results_dir}/rolling_metrics.png")
    
    print(f"Rolling analysis saved to {results_dir}/")
    
    return rolling_results

def main():
    """Main function for advanced features demonstration."""
    
    # Setup
    setup_logging(log_level='INFO')
    suppress_warnings()
    
    print("=== ML Finance Model - Advanced Features Demo ===\n")
    
    try:
        # LSTM and ensemble example
        lstm_results = advanced_lstm_example()
        
        # Rolling window analysis
        rolling_results = rolling_window_analysis()
        
        print("\n=== ADVANCED DEMO COMPLETED ===")
        print("Features demonstrated:")
        print("1. LSTM neural network training")
        print("2. Ensemble model combinations")
        print("3. Advanced evaluation metrics")
        print("4. Rolling window analysis")
        print("5. Comprehensive backtesting")
        print("6. Advanced visualizations")
        
        print(f"\nCheck examples/results/ directory for all outputs:")
        print("- advanced_lstm/: LSTM and ensemble results")
        print("- rolling_analysis/: Rolling window analysis")
        
    except Exception as e:
        print(f"Error in advanced demo: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    main()
