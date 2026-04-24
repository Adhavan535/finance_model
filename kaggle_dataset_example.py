"""
Example of using the ML Finance Model with a real Kaggle dataset.
This example shows how to load, process, and analyze financial data from Kaggle.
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

def analyze_kaggle_dataset(dataset_name, target_column=None, period_type='daily'):
    """
    Analyze a Kaggle financial dataset.
    
    Args:
        dataset_name: Kaggle dataset identifier
        target_column: Name of target column for prediction
        period_type: Type of time period ('daily', 'weekly', 'monthly', 'yearly')
    """
    
    print(f"=== Analyzing Kaggle Dataset: {dataset_name} ===\n")
    
    # 1. Load Dataset
    print("1. Loading dataset from Kaggle...")
    with Timer("Data Loading"):
        loader = KaggleDataLoader()
        
        try:
            data = loader.load_dataset(dataset_name, auto_preprocess=True)
            dataset_info = loader.get_dataset_info(data)
            
            print(f"Dataset loaded successfully!")
            print(f"Shape: {dataset_info['shape']}")
            print(f"Columns: {dataset_info['columns']}")
            print(f"Date range: {dataset_info.get('date_range', 'N/A')}")
            print(f"Missing values: {sum(dataset_info['missing_values'].values())}")
            
        except Exception as e:
            print(f"Error loading dataset: {str(e)}")
            print("Please ensure:")
            print("1. You have configured Kaggle API credentials")
            print("2. The dataset name is correct")
            print("3. You have internet connection")
            return None
    
    print()
    
    # 2. Data Validation and Preprocessing
    print("2. Validating and preprocessing data...")
    with Timer("Preprocessing"):
        preprocessor = FinancialDataPreprocessor(scaler_type='standard', handle_outliers=True)
        
        # Auto-detect target if not specified
        if target_column is None:
            # Try to find a suitable target column
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            
            # Common target columns for financial data
            potential_targets = ['Close', 'Price', 'Target', 'Return', 'Adj Close', 'close', 'price']
            for col in potential_targets:
                if col in numeric_cols:
                    target_column = col
                    break
            
            # If still not found, use last numeric column
            if target_column is None and len(numeric_cols) > 0:
                target_column = numeric_cols[-1]
        
        if target_column is None:
            print("No suitable target column found. Please specify target_column parameter.")
            return None
        
        print(f"Using target column: {target_column}")
        
        # Preprocess
        features, target = preprocessor.preprocess(data, target_column=target_column, period_type=period_type)
        
        # Create train/test split
        splits = preprocessor.create_train_test_split(features, target, test_size=0.2, validation_size=0.1)
        
    print(f"Features shape: {features.shape}")
    print(f"Target: {target_column}")
    print(f"Train: {splits['X_train'].shape}, Val: {splits['X_val'].shape}, Test: {splits['X_test'].shape}\n")
    
    # 3. Feature Engineering
    print("3. Engineering features...")
    with Timer("Feature Engineering"):
        feature_engineer = FinancialFeatureEngineer()
        
        # Try to detect OHLCV columns
        ohlcv_columns = {}
        col_mapping = {
            'open': ['Open', 'open', 'open_price'],
            'high': ['High', 'high', 'high_price'],
            'low': ['Low', 'low', 'low_price'],
            'close': ['Close', 'close', 'Price', 'price', 'Adj Close', 'adj_close'],
            'volume': ['Volume', 'volume', 'vol']
        }
        
        for key, possible_names in col_mapping.items():
            for name in possible_names:
                if name in data.columns:
                    ohlcv_columns[key] = name
                    break
        
        print(f"Detected OHLCV columns: {ohlcv_columns}")
        
        # Add features to training data
        combined_train = pd.concat([splits['X_train'], splits['y_train']], axis=1)
        X_train_engineered = feature_engineer.engineer_features(
            combined_train,
            ohlcv_columns=ohlcv_columns if ohlcv_columns else None,
            period_type=period_type
        )
        
        # Remove target from features
        X_train_engineered = X_train_engineered.drop(columns=[target_column])
        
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
        y_pred = model.predict(X_test_processed[best_model])
        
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
        
        # Plot original data
        fig1 = visualizer.plot_time_series(
            data, 
            columns=[target_column] if target_column in data.columns else list(data.select_dtypes(include=[np.number]).columns[:3]],
            title=f"Original Data - {dataset_name}"
        )
        
        # Plot predictions vs actual
        fig2 = visualizer.plot_predictions_vs_actual(
            splits['y_test'], 
            y_pred,
            title="Model Predictions vs Actual"
        )
        
        # Plot feature importance
        if best_model in model.feature_importance:
            fig3 = visualizer.plot_feature_importance(
                model.feature_importance[best_model],
                top_n=15,
                title=f"Feature Importance - {best_model}"
            )
        
        # Plot backtest results
        fig4 = visualizer.plot_backtest_results(
            backtest_results,
            title="Trading Strategy Backtest"
        )
    
    print("Visualizations created successfully!")
    
    # 7. Save results
    print("\n7. Saving results...")
    results_dir = f"examples/results/{dataset_name.replace('/', '_')}"
    os.makedirs(results_dir, exist_ok=True)
    
    # Save model
    model.save_model(best_model, f"{results_dir}/best_model.pkl")
    
    # Save evaluation results
    evaluator.save_evaluation_results(
        f"{results_dir}/evaluation_results.json",
        {
            'dataset_info': dataset_info,
            'evaluation': evaluation_results,
            'backtest': backtest_results,
            'model_summary': summary
        }
    )
    
    # Save processed data
    splits['X_train'].to_csv(f"{results_dir}/X_train.csv")
    splits['X_test'].to_csv(f"{results_dir}/X_test.csv")
    splits['y_train'].to_csv(f"{results_dir}/y_train.csv")
    splits['y_test'].to_csv(f"{results_dir}/y_test.csv")
    
    # Save plots
    visualizer.save_plot(fig1, f"{results_dir}/original_data.png")
    visualizer.save_plot(fig2, f"{results_dir}/predictions_vs_actual.png")
    if best_model in model.feature_importance:
        visualizer.save_plot(fig3, f"{results_dir}/feature_importance.png")
    visualizer.save_plot(fig4, f"{results_dir}/backtest_results.png")
    
    print(f"Results saved to {results_dir}/")
    
    # Summary
    print("\n=== SUMMARY ===")
    print(f"Dataset: {dataset_name}")
    print(f"Data shape: {dataset_info['shape']}")
    print(f"Target: {target_column}")
    print(f"Features: {X_train_selected.shape[1]} engineered features")
    print(f"Models: {len(results)} models trained")
    print(f"Best Model: {best_model}")
    print(f"Test RMSE: {evaluation_results['rmse']:.4f}")
    print(f"Test R²: {evaluation_results['r2']:.4f}")
    print(f"Direction Accuracy: {evaluation_results.get('direction_accuracy', 'N/A'):.2f}%")
    print(f"Backtest Total Return: {backtest_results['metrics']['total_return']:.2f}%")
    print(f"Backtest Sharpe Ratio: {backtest_results['metrics']['sharpe_ratio']:.4f}")
    print(f"Backtest Max Drawdown: {backtest_results['metrics']['max_drawdown']:.2f}%")
    
    return {
        'dataset_info': dataset_info,
        'evaluation_results': evaluation_results,
        'backtest_results': backtest_results,
        'model_summary': summary,
        'results_dir': results_dir
    }

def main():
    """Main function with example datasets."""
    
    # Setup
    setup_logging(log_level='INFO')
    suppress_warnings()
    
    print("=== ML Finance Model - Kaggle Dataset Examples ===\n")
    
    # Example datasets to try
    example_datasets = [
        # Stock market datasets
        'dsilvestre23/stock-market-prediction-nn',
        'jacksoncrow/stock-market-dataset',
        'cameronjmcbee/stocks-spx-hist',
        
        # Forex datasets
        'dsilvestre23/forex-trading-dataset',
        
        # Cryptocurrency datasets
        'mczielinski/bitcoin-historical-data',
        
        # Economic indicators
        'freddykr/financial-indicators',
    ]
    
    print("Available example datasets:")
    for i, dataset in enumerate(example_datasets, 1):
        print(f"{i}. {dataset}")
    
    print("\nNote: You need to configure Kaggle API credentials first:")
    print("1. Go to https://www.kaggle.com/account")
    print("2. Create new API token")
    print("3. Save kaggle.json to ~/.kaggle/ (or set KAGGLE_CONFIG_DIR)")
    print()
    
    # Try to analyze first available dataset
    print("Attempting to analyze first dataset...")
    
    try:
        results = analyze_kaggle_dataset(
            example_datasets[0],  # Try first dataset
            target_column=None,   # Auto-detect
            period_type='daily'
        )
        
        if results:
            print("\nAnalysis completed successfully!")
            print(f"Check {results['results_dir']} for detailed results.")
        else:
            print("\nAnalysis failed. Please check Kaggle API configuration.")
            
    except Exception as e:
        print(f"\nError during analysis: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Ensure Kaggle API is properly configured")
        print("2. Check internet connection")
        print("3. Verify dataset name is correct")
        print("4. Try with a different dataset")
        
        # Fallback to sample data
        print("\nFalling back to sample data demonstration...")
        from basic_usage import main as sample_main
        sample_main()

if __name__ == "__main__":
    main()
