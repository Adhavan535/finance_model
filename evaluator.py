import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import logging

logger = logging.getLogger(__name__)

class FinanceModelEvaluator:
    """
    Comprehensive evaluation framework for financial ML models.
    Includes backtesting, performance metrics, and risk analysis.
    """
    
    def __init__(self):
        self.evaluation_results = {}
        self.backtest_results = {}
        
    def evaluate_model(self, y_true: pd.Series, y_pred: np.ndarray, 
                      task_type: str = 'regression', 
                      benchmark: Optional[pd.Series] = None) -> Dict[str, Any]:
        """
        Comprehensive model evaluation.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            task_type: 'regression' or 'classification'
            benchmark: Optional benchmark predictions for comparison
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info(f"Evaluating {task_type} model...")
        
        if task_type == 'regression':
            metrics = self._regression_evaluation(y_true, y_pred, benchmark)
        else:
            metrics = self._classification_evaluation(y_true, y_pred, benchmark)
        
        # Add financial-specific metrics
        if task_type == 'regression':
            metrics.update(self._financial_regression_metrics(y_true, y_pred))
        
        return metrics
    
    def _regression_evaluation(self, y_true: pd.Series, y_pred: np.ndarray, 
                              benchmark: Optional[pd.Series] = None) -> Dict[str, float]:
        """Comprehensive regression evaluation."""
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100,
            'mean_error': np.mean(y_true - y_pred),
            'std_error': np.std(y_true - y_pred)
        }
        
        # Direction accuracy (important for financial predictions)
        if len(y_true) > 1:
            true_direction = np.diff(y_true) > 0
            pred_direction = np.diff(y_pred) > 0
            metrics['direction_accuracy'] = np.mean(true_direction == pred_direction) * 100
        
        # Benchmark comparison
        if benchmark is not None:
            benchmark_rmse = np.sqrt(mean_squared_error(y_true, benchmark))
            metrics['benchmark_rmse'] = benchmark_rmse
            metrics['improvement_over_benchmark'] = ((benchmark_rmse - metrics['rmse']) / benchmark_rmse) * 100
        
        return metrics
    
    def _classification_evaluation(self, y_true: pd.Series, y_pred: np.ndarray,
                                 benchmark: Optional[pd.Series] = None) -> Dict[str, float]:
        """Comprehensive classification evaluation."""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1': f1_score(y_true, y_pred, average='weighted')
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Per-class metrics
        unique_classes = np.unique(y_true)
        for i, class_label in enumerate(unique_classes):
            if i < len(cm):
                tp = cm[i, i]
                fp = cm[:, i].sum() - tp
                fn = cm[i, :].sum() - tp
                tn = cm.sum() - tp - fp - fn
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1_class = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                metrics[f'class_{class_label}_precision'] = precision
                metrics[f'class_{class_label}_recall'] = recall
                metrics[f'class_{class_label}_f1'] = f1_class
        
        return metrics
    
    def _financial_regression_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Financial-specific regression metrics."""
        metrics = {}
        
        # Cumulative returns
        true_returns = y_true.pct_change().dropna()
        pred_returns = pd.Series(y_pred).pct_change().dropna()
        
        if len(true_returns) > 0 and len(pred_returns) > 0:
            # Sharpe ratio (assuming risk-free rate = 0)
            metrics['true_sharpe'] = true_returns.mean() / true_returns.std() if true_returns.std() > 0 else 0
            metrics['pred_sharpe'] = pred_returns.mean() / pred_returns.std() if pred_returns.std() > 0 else 0
            
            # Maximum drawdown
            metrics['true_max_drawdown'] = self._calculate_max_drawdown(y_true)
            metrics['pred_max_drawdown'] = self._calculate_max_drawdown(pd.Series(y_pred))
            
            # Volatility
            metrics['true_volatility'] = true_returns.std() * np.sqrt(252)  # Annualized
            metrics['pred_volatility'] = pred_returns.std() * np.sqrt(252)
        
        return metrics
    
    def _calculate_max_drawdown(self, prices: pd.Series) -> float:
        """Calculate maximum drawdown."""
        peak = prices.expanding().max()
        drawdown = (prices - peak) / peak
        return drawdown.min()
    
    def backtest_strategy(self, y_true: pd.Series, y_pred: np.ndarray,
                         initial_capital: float = 10000, 
                         transaction_cost: float = 0.001) -> Dict[str, Any]:
        """
        Backtest a trading strategy based on model predictions.
        
        Args:
            y_true: True price values
            y_pred: Predicted price values
            initial_capital: Starting capital
            transaction_cost: Transaction cost as percentage
            
        Returns:
            Backtesting results
        """
        logger.info("Running backtest...")
        
        # Generate trading signals based on predictions
        signals = self._generate_trading_signals(y_pred)
        
        # Calculate returns
        returns = self._calculate_strategy_returns(y_true, signals, transaction_cost)
        
        # Calculate equity curve
        equity_curve = self._calculate_equity_curve(returns, initial_capital)
        
        # Calculate performance metrics
        metrics = self._calculate_backtest_metrics(equity_curve, returns, initial_capital)
        
        # Store results
        backtest_results = {
            'equity_curve': equity_curve,
            'returns': returns,
            'signals': signals,
            'metrics': metrics
        }
        
        self.backtest_results = backtest_results
        
        return backtest_results
    
    def _generate_trading_signals(self, y_pred: np.ndarray) -> pd.Series:
        """Generate trading signals from predictions."""
        # Simple momentum strategy: buy when predicted price increases
        pred_series = pd.Series(y_pred)
        price_changes = pred_series.diff()
        
        # Generate signals: 1 = buy, -1 = sell, 0 = hold
        signals = pd.Series(0, index=pred_series.index)
        signals[price_changes > 0] = 1  # Buy signal
        signals[price_changes < 0] = -1  # Sell signal
        
        return signals
    
    def _calculate_strategy_returns(self, y_true: pd.Series, signals: pd.Series, 
                                  transaction_cost: float) -> pd.Series:
        """Calculate strategy returns with transaction costs."""
        # Calculate price returns
        price_returns = y_true.pct_change()
        
        # Apply signals to returns
        strategy_returns = signals.shift(1) * price_returns  # Shift signals to avoid look-ahead bias
        
        # Subtract transaction costs
        signal_changes = signals.diff().abs()
        transaction_costs = signal_changes * transaction_cost
        strategy_returns = strategy_returns - transaction_costs
        
        return strategy_returns.fillna(0)
    
    def _calculate_equity_curve(self, returns: pd.Series, initial_capital: float) -> pd.Series:
        """Calculate equity curve from returns."""
        equity = (1 + returns).cumprod() * initial_capital
        return equity
    
    def _calculate_backtest_metrics(self, equity_curve: pd.Series, returns: pd.Series,
                                   initial_capital: float) -> Dict[str, float]:
        """Calculate comprehensive backtest metrics."""
        metrics = {}
        
        # Total return
        metrics['total_return'] = (equity_curve.iloc[-1] / initial_capital - 1) * 100
        
        # Annualized return
        days = len(equity_curve)
        years = days / 252  # Assuming 252 trading days per year
        metrics['annualized_return'] = ((equity_curve.iloc[-1] / initial_capital) ** (1/years) - 1) * 100
        
        # Sharpe ratio
        if returns.std() > 0:
            metrics['sharpe_ratio'] = returns.mean() / returns.std() * np.sqrt(252)
        else:
            metrics['sharpe_ratio'] = 0
        
        # Maximum drawdown
        metrics['max_drawdown'] = self._calculate_max_drawdown(equity_curve) * 100
        
        # Win rate
        metrics['win_rate'] = (returns > 0).mean() * 100
        
        # Profit factor
        positive_returns = returns[returns > 0].sum()
        negative_returns = abs(returns[returns < 0].sum())
        metrics['profit_factor'] = positive_returns / negative_returns if negative_returns > 0 else float('inf')
        
        # Calmar ratio (annualized return / max drawdown)
        if metrics['max_drawdown'] != 0:
            metrics['calmar_ratio'] = metrics['annualized_return'] / abs(metrics['max_drawdown'])
        else:
            metrics['calmar_ratio'] = float('inf')
        
        return metrics
    
    def rolling_window_evaluation(self, y_true: pd.Series, y_pred: np.ndarray,
                                 window_size: int = 30) -> pd.DataFrame:
        """
        Evaluate model performance over rolling windows.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            window_size: Size of rolling window
            
        Returns:
            DataFrame with rolling metrics
        """
        logger.info("Computing rolling window evaluation...")
        
        results = []
        
        for i in range(window_size, len(y_true)):
            window_true = y_true.iloc[i-window_size:i]
            window_pred = y_pred[i-window_size:i]
            
            metrics = self._regression_evaluation(window_true, window_pred)
            metrics['window_end'] = y_true.index[i] if hasattr(y_true, 'index') else i
            
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    def compare_models(self, results_dict: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """
        Compare performance of multiple models.
        
        Args:
            results_dict: Dictionary of model results
            
        Returns:
            DataFrame with model comparison
        """
        comparison_data = []
        
        for model_name, results in results_dict.items():
            metrics = results.get('metrics', {})
            row = {'model': model_name}
            row.update(metrics)
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Sort by primary metric (RMSE for regression)
        if 'rmse' in comparison_df.columns:
            comparison_df = comparison_df.sort_values('rmse')
        
        return comparison_df
    
    def statistical_significance_test(self, model1_errors: np.ndarray, 
                                    model2_errors: np.ndarray) -> Dict[str, float]:
        """
        Test if one model is significantly better than another.
        
        Args:
            model1_errors: Errors from model 1
            model2_errors: Errors from model 2
            
        Returns:
            Statistical test results
        """
        from scipy import stats
        
        # Paired t-test
        t_stat, p_value = stats.ttest_rel(model1_errors, model2_errors)
        
        # Diebold-Mariano test (for time series)
        # This is a simplified version
        loss_diff = model1_errors**2 - model2_errors**2
        dm_stat = np.mean(loss_diff) / (np.std(loss_diff) / np.sqrt(len(loss_diff)))
        
        return {
            't_statistic': t_stat,
            'p_value': p_value,
            'dm_statistic': dm_stat,
            'significant_difference': p_value < 0.05
        }
    
    def generate_evaluation_report(self, model_name: str, evaluation_results: Dict[str, Any]) -> str:
        """
        Generate a comprehensive evaluation report.
        
        Args:
            model_name: Name of the model
            evaluation_results: Evaluation results
            
        Returns:
            Formatted report string
        """
        report = f"""
# Model Evaluation Report: {model_name}

## Performance Metrics
"""
        
        metrics = evaluation_results.get('metrics', {})
        for metric, value in metrics.items():
            if isinstance(value, float):
                report += f"- {metric.replace('_', ' ').title()}: {value:.4f}\n"
            else:
                report += f"- {metric.replace('_', ' ').title()}: {value}\n"
        
        # Add backtest results if available
        if 'backtest_results' in evaluation_results:
            backtest_metrics = evaluation_results['backtest_results'].get('metrics', {})
            report += "\n## Backtest Results\n"
            for metric, value in backtest_metrics.items():
                if isinstance(value, float):
                    report += f"- {metric.replace('_', ' ').title()}: {value:.2f}\n"
                else:
                    report += f"- {metric.replace('_', ' ').title()}: {value}\n"
        
        return report
    
    def save_evaluation_results(self, filepath: str, results: Dict[str, Any]):
        """Save evaluation results to file."""
        import json
        
        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, pd.Series):
                return obj.tolist()
            return obj
        
        # Deep convert
        import json
        json_str = json.dumps(results, default=convert_numpy, indent=2)
        
        with open(filepath, 'w') as f:
            f.write(json_str)
        
        logger.info(f"Evaluation results saved to {filepath}")
