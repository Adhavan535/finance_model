"""
Basic usage example for the ML Finance Model framework.
This example demonstrates how to load data, preprocess, train models, and evaluate results.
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

def main():
    """Main function to demonstrate the ML Finance Model workflow."""
    
    # Setup
    setup_logging(log_level='INFO')
    suppress_warnings()
    
    print("=== ML Finance Model - Basic Usage Example ===\n")
    
    # 1. Generate sample financial data (simulating Kaggle dataset)
    print("1. Generating sample financial data...")
    with Timer("Data Generation"):
        dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
        n_days = len(dates)
        
        # Simulate stock price data
        np.random.seed(42)
        initial_price = 100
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
        
        # Add some fundamental data
        data['PE_Ratio'] = 15 + np.random.normal(0, 3, n_days)
        data['Market_Cap'] = data['Close'] * data['Volume'] * 1000
        
        # Clean up data
        data = data.fillna(method='ffill').dropna()
        
    print(f"Generated data shape: {data.shape}")
    print(f"Date range: {data.index.min()} to {data.index.max()}")
    print(f"Columns: {list(data.columns)}\n")
    
    # 2. Data Preprocessing
    print("2. Preprocessing data...")
    with Timer("Preprocessing"):
        preprocessor = FinancialDataPreprocessor(scaler_type='standard', handle_outliers=True)
        
        # Define target (next day's closing price)
        data['Target'] = data['Close'].shift(-1)
        data = data.dropna()
        
        # Split features and target
        target_column = 'Target'
        
        # Preprocess
        features, target = preprocessor.preprocess(data, target_column=target_column, period_type='daily')
        
        # Create train/test split
        splits = preprocessor.create_train_test_split(features, target, test_size=0.2, validation_size=0.1)
        
    print(f"Features shape: {features.shape}")
    print(f"Train: {splits['X_train'].shape}, Val: {splits['X_val'].shape}, Test: {splits['X_test'].shape}\n")
    
    # 3. Feature Engineering
    print("3. Engineering features...")
    with Timer("Feature Engineering"):
        feature_engineer = FinancialFeatureEngineer()
        
        # Define OHLCV columns
        ohlcv_columns = {
            'open': 'Open',
            'high': 'High', 
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume'
        }
        
        # Add features to training data
        X_train_engineered = feature_engineer.engineer_features(
            pd.concat([splits['X_train'], splits['y_train']], axis=1),
            ohlcv_columns=ohlcv_columns,
            period_type='daily'
        )
        
        # Remove target from features
        X_train_engineered = X_train_engineered.drop(columns=['Target'])
        
        # Feature selection
        X_train_selected = feature_engineer.select_features(X_train_engineered, method='correlation', threshold=0.95)
        
    print(f"Engineered features: {X_train_engineered.shape[1]}")
    print(f"Selected features: {X_train_selected.shape[1]}\n")
    
    # 4. Model Training
    print("4. Training ML models...")
    with Timer("Model Training"):
        model = FinanceMLModel(model_type='ensemble')
        
        # Train models
        results = model.train(
            X_train_selected, 
            splits['y_train'],
            splits['X_val'], 
            splits['y_val'],
            task_type='regression'
        )
        
        # Get model summary
        summary = model.get_model_summary()
        best_model = summary['best_model']
        
    print(f"Trained {len(results)} models")
    print(f"Best model: {best_model}")
    
    # Display top models performance
    print("\nTop 3 Model Performance:")
    for i, (model_name, result) in enumerate(sorted(results.items(), 
                                                  key=lambda x: x[1]['val_metrics']['rmse'])[:3]):
        rmse = result['val_metrics']['rmse']
        r2 = result['val_metrics']['r2']
        print(f"{i+1}. {model_name}: RMSE={rmse:.4f}, R²={r2:.4f}")
    print()
    
    # 5. Model Evaluation
    print("5. Evaluating models...")
    with Timer("Evaluation"):
        evaluator = FinanceModelEvaluator()
        
        # Make predictions with best model
        X_test_processed = preprocessor._scale_features(splits['X_test'])
        y_pred = model.predict(X_test_processed[model_name])
        
        # Evaluate
        evaluation_results = evaluator.evaluate_model(
            splits['y_test'], 
            y_pred,
            task_type='regression'
        )
        
        # Backtesting
        backtest_results = evaluator.backtest_strategy(
            splits['y_test'],
            y_pred,
            initial_capital=10000
        )
        
    print("Evaluation Results:")
    for metric, value in evaluation_results.items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.4f}")
    
    print("\nBacktest Results:")
    for metric, value in backtest_results['metrics'].items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.4f}")
    print()
    
    # 6. Visualization
    print("6. Creating visualizations...")
    with Timer("Visualization"):
        visualizer = FinanceVisualizer()
        
        # Plot predictions vs actual
        fig1 = visualizer.plot_predictions_vs_actual(
            splits['y_test'], 
            y_pred,
            title="Model Predictions vs Actual Prices"
        )
        
        # Plot feature importance
        if best_model in model.feature_importance:
            fig2 = visualizer.plot_feature_importance(
                model.feature_importance[best_model],
                top_n=15,
                title=f"Feature Importance - {best_model}"
            )
        
        # Plot backtest results
        fig3 = visualizer.plot_backtest_results(
            backtest_results,
            title="Trading Strategy Backtest"
        )
        
        # Plot residuals
        fig4 = visualizer.plot_residuals(
            splits['y_test'],
            y_pred,
            title="Residual Analysis"
        )
    
    print("Visualizations created successfully!")
    
    # 7. Save results
    print("\n7. Saving results...")
    results_dir = "examples/results"
    os.makedirs(results_dir, exist_ok=True)
    
    # Save model
    model.save_model(best_model, f"{results_dir}/best_model.pkl")
    
    # Save evaluation results
    evaluator.save_evaluation_results(
        f"{results_dir}/evaluation_results.json",
        {
            'evaluation': evaluation_results,
            'backtest': backtest_results,
            'model_summary': summary
        }
    )
    
    # Save plots
    visualizer.save_plot(fig1, f"{results_dir}/predictions_vs_actual.png")
    visualizer.save_plot(fig2, f"{results_dir}/feature_importance.png")
    visualizer.save_plot(fig3, f"{results_dir}/backtest_results.png")
    visualizer.save_plot(fig4, f"{results_dir}/residual_analysis.png")
    
    print(f"Results saved to {results_dir}/")
    
    # Summary
    print("\n=== SUMMARY ===")
    print(f"Dataset: {data.shape[0]} days of financial data")
    print(f"Features: {X_train_selected.shape[1]} engineered features")
    print(f"Models: {len(results)} models trained")
    print(f"Best Model: {best_model}")
    print(f"Test RMSE: {evaluation_results['rmse']:.4f}")
    print(f"Test R²: {evaluation_results['r2']:.4f}")
    print(f"Direction Accuracy: {evaluation_results.get('direction_accuracy', 'N/A'):.2f}%")
    print(f"Backtest Total Return: {backtest_results['metrics']['total_return']:.2f}%")
    print(f"Backtest Sharpe Ratio: {backtest_results['metrics']['sharpe_ratio']:.4f}")
    print(f"Backtest Max Drawdown: {backtest_results['metrics']['max_drawdown']:.2f}%")
    
    print("\nExample completed successfully! Check the 'examples/results' directory for saved outputs.")

if __name__ == "__main__":
    main()
