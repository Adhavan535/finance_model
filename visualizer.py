import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)

class FinanceVisualizer:
    """
    Comprehensive visualization toolkit for financial ML models and results.
    Includes time series plots, performance charts, and interactive dashboards.
    """
    
    def __init__(self, style: str = 'seaborn-v0_8', figsize: Tuple[int, int] = (12, 8)):
        self.style = style
        self.figsize = figsize
        plt.style.use(style)
        sns.set_palette("husl")
    
    def plot_time_series(self, data: pd.DataFrame, columns: List[str], 
                        title: str = "Time Series Plot", interactive: bool = False) -> Any:
        """
        Plot time series data with support for multiple columns.
        
        Args:
            data: DataFrame with datetime index
            columns: List of columns to plot
            title: Plot title
            interactive: Whether to create interactive plot
            
        Returns:
            Plot object
        """
        if interactive:
            return self._plot_time_series_interactive(data, columns, title)
        else:
            return self._plot_time_series_static(data, columns, title)
    
    def _plot_time_series_static(self, data: pd.DataFrame, columns: List[str], title: str) -> plt.Figure:
        """Create static time series plot."""
        fig, axes = plt.subplots(len(columns), 1, figsize=(self.figsize[0], self.figsize[1] * len(columns)))
        if len(columns) == 1:
            axes = [axes]
        
        for i, col in enumerate(columns):
            if col in data.columns:
                axes[i].plot(data.index, data[col], linewidth=1.5, label=col)
                axes[i].set_title(f"{col} Over Time")
                axes[i].set_ylabel(col)
                axes[i].grid(True, alpha=0.3)
                axes[i].legend()
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def _plot_time_series_interactive(self, data: pd.DataFrame, columns: List[str], title: str) -> go.Figure:
        """Create interactive time series plot."""
        fig = make_subplots(rows=len(columns), cols=1, subplot_titles=columns)
        
        for i, col in enumerate(columns):
            if col in data.columns:
                fig.add_trace(
                    go.Scatter(x=data.index, y=data[col], mode='lines', name=col,
                             line=dict(width=2)),
                    row=i+1, col=1
                )
        
        fig.update_layout(title=title, height=300*len(columns), showlegend=True)
        return fig
    
    def plot_predictions_vs_actual(self, y_true: pd.Series, y_pred: np.ndarray,
                                  title: str = "Predictions vs Actual", interactive: bool = False) -> Any:
        """
        Plot predictions against actual values.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            title: Plot title
            interactive: Whether to create interactive plot
            
        Returns:
            Plot object
        """
        if interactive:
            return self._plot_predictions_interactive(y_true, y_pred, title)
        else:
            return self._plot_predictions_static(y_true, y_pred, title)
    
    def _plot_predictions_static(self, y_true: pd.Series, y_pred: np.ndarray, title: str) -> plt.Figure:
        """Create static predictions vs actual plot."""
        fig, axes = plt.subplots(2, 1, figsize=self.figsize)
        
        # Time series comparison
        axes[0].plot(y_true.index, y_true, label='Actual', linewidth=2, alpha=0.8)
        axes[0].plot(y_true.index, y_pred, label='Predicted', linewidth=2, alpha=0.8)
        axes[0].set_title("Predictions vs Actual Over Time")
        axes[0].set_ylabel("Value")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Scatter plot
        axes[1].scatter(y_true, y_pred, alpha=0.6, s=20)
        axes[1].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[1].set_title("Predictions vs Actual Scatter")
        axes[1].set_xlabel("Actual Values")
        axes[1].set_ylabel("Predicted Values")
        axes[1].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def _plot_predictions_interactive(self, y_true: pd.Series, y_pred: np.ndarray, title: str) -> go.Figure:
        """Create interactive predictions vs actual plot."""
        fig = make_subplots(rows=2, cols=1, subplot_titles=["Time Series Comparison", "Scatter Plot"])
        
        # Time series
        fig.add_trace(go.Scatter(x=y_true.index, y=y_true, mode='lines', name='Actual',
                                line=dict(width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=y_true.index, y=y_pred, mode='lines', name='Predicted',
                                line=dict(width=2)), row=1, col=1)
        
        # Scatter plot
        fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode='markers', name='Predictions',
                                marker=dict(size=4, opacity=0.6)), row=2, col=1)
        
        # Add diagonal line
        fig.add_trace(go.Scatter(x=[y_true.min(), y_true.max()], y=[y_true.min(), y_true.max()],
                                mode='lines', name='Perfect Prediction', line=dict(dash='dash', color='red')),
                     row=2, col=1)
        
        fig.update_layout(title=title, height=600, showlegend=True)
        return fig
    
    def plot_feature_importance(self, importance_dict: Dict[str, float], 
                               top_n: int = 20, title: str = "Feature Importance") -> plt.Figure:
        """
        Plot feature importance.
        
        Args:
            importance_dict: Dictionary of feature names and importance scores
            top_n: Number of top features to display
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        # Sort features by importance
        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
        features, importance = zip(*sorted_features)
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Create horizontal bar plot
        bars = ax.barh(range(len(features)), importance, color='skyblue', edgecolor='navy')
        
        # Add value labels on bars
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width + 0.001 * max(importance), bar.get_y() + bar.get_height()/2,
                   f'{width:.3f}', ha='left', va='center')
        
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features)
        ax.set_xlabel('Importance Score')
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame, 
                             metric: str = 'rmse', title: str = "Model Comparison") -> plt.Figure:
        """
        Compare multiple models using a specific metric.
        
        Args:
            comparison_df: DataFrame with model comparison data
            metric: Metric to compare
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        if metric not in comparison_df.columns:
            raise ValueError(f"Metric '{metric}' not found in comparison data")
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Create bar plot
        bars = ax.bar(comparison_df['model'], comparison_df[metric], 
                     color='lightcoral', edgecolor='darkred')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.001 * comparison_df[metric].max(),
                   f'{height:.4f}', ha='center', va='bottom')
        
        ax.set_xlabel('Model')
        ax.set_ylabel(metric.upper())
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_residuals(self, y_true: pd.Series, y_pred: np.ndarray, 
                      title: str = "Residual Analysis") -> plt.Figure:
        """
        Plot residual analysis for regression models.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Residuals vs Predicted
        axes[0, 0].scatter(y_pred, residuals, alpha=0.6)
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        axes[0, 0].set_xlabel("Predicted Values")
        axes[0, 0].set_ylabel("Residuals")
        axes[0, 0].set_title("Residuals vs Predicted")
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residuals histogram
        axes[0, 1].hist(residuals, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 1].set_xlabel("Residuals")
        axes[0, 1].set_ylabel("Frequency")
        axes[0, 1].set_title("Residuals Distribution")
        axes[0, 1].grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title("Q-Q Plot")
        axes[1, 0].grid(True, alpha=0.3)
        
        # Residuals over time
        if hasattr(y_true, 'index'):
            axes[1, 1].plot(y_true.index, residuals, alpha=0.7)
            axes[1, 1].axhline(y=0, color='r', linestyle='--')
            axes[1, 1].set_xlabel("Time")
            axes[1, 1].set_ylabel("Residuals")
            axes[1, 1].set_title("Residuals Over Time")
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_backtest_results(self, backtest_results: Dict[str, Any], 
                             title: str = "Backtest Results") -> plt.Figure:
        """
        Plot backtesting results including equity curve and returns.
        
        Args:
            backtest_results: Dictionary with backtest results
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        equity_curve = backtest_results.get('equity_curve')
        returns = backtest_results.get('returns')
        signals = backtest_results.get('signals')
        
        fig, axes = plt.subplots(3, 1, figsize=(16, 12))
        
        # Equity curve
        if equity_curve is not None:
            axes[0].plot(equity_curve.index, equity_curve, linewidth=2, color='green')
            axes[0].set_title("Equity Curve")
            axes[0].set_ylabel("Portfolio Value")
            axes[0].grid(True, alpha=0.3)
        
        # Returns
        if returns is not None:
            axes[1].plot(returns.index, returns.cumsum(), linewidth=2, color='blue')
            axes[1].set_title("Cumulative Returns")
            axes[1].set_ylabel("Cumulative Return")
            axes[1].grid(True, alpha=0.3)
        
        # Trading signals
        if signals is not None:
            axes[2].plot(signals.index, signals, linewidth=1, alpha=0.7)
            axes[2].axhline(y=0, color='r', linestyle='--', alpha=0.5)
            axes[2].set_title("Trading Signals")
            axes[2].set_ylabel("Signal")
            axes[2].set_xlabel("Time")
            axes[2].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_correlation_heatmap(self, data: pd.DataFrame, 
                                title: str = "Feature Correlation Heatmap") -> plt.Figure:
        """
        Plot correlation heatmap for features.
        
        Args:
            data: DataFrame with features
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        # Calculate correlation matrix
        corr_matrix = data.corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Create heatmap
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.2f', ax=ax)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_rolling_metrics(self, rolling_results: pd.DataFrame, 
                           metrics: List[str] = ['rmse', 'mae', 'r2'],
                           title: str = "Rolling Window Metrics") -> plt.Figure:
        """
        Plot rolling window evaluation metrics.
        
        Args:
            rolling_results: DataFrame with rolling metrics
            metrics: List of metrics to plot
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(len(metrics), 1, figsize=(16, 4*len(metrics)))
        if len(metrics) == 1:
            axes = [axes]
        
        for i, metric in enumerate(metrics):
            if metric in rolling_results.columns:
                axes[i].plot(rolling_results['window_end'], rolling_results[metric], 
                           linewidth=2, label=metric.upper())
                axes[i].set_title(f"Rolling {metric.upper()}")
                axes[i].set_ylabel(metric.upper())
                axes[i].grid(True, alpha=0.3)
                axes[i].legend()
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def create_interactive_dashboard(self, data: pd.DataFrame, predictions: np.ndarray,
                                   backtest_results: Optional[Dict[str, Any]] = None) -> go.Figure:
        """
        Create an interactive dashboard with multiple plots.
        
        Args:
            data: Original data
            predictions: Model predictions
            backtest_results: Optional backtest results
            
        Returns:
            Plotly figure with subplots
        """
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=["Price & Predictions", "Returns", "Feature Importance",
                          "Correlation Heatmap", "Residuals", "Portfolio Value"],
            specs=[[{"secondary_y": True}, {"type": "scatter"}, {"type": "bar"}],
                   [{"type": "heatmap"}, {"type": "scatter"}, {"type": "scatter"}]]
        )
        
        # Price and predictions
        fig.add_trace(go.Scatter(x=data.index, y=data.iloc[:, 0], mode='lines', name='Actual'),
                     row=1, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=predictions, mode='lines', name='Predicted'),
                     row=1, col=1)
        
        # Returns
        returns = data.iloc[:, 0].pct_change().dropna()
        fig.add_trace(go.Scatter(x=returns.index, y=returns, mode='lines', name='Returns'),
                     row=1, col=2)
        
        # Feature importance (placeholder)
        if hasattr(self, 'feature_importance'):
            features = list(self.feature_importance.keys())[:10]
            importance = list(self.feature_importance.values())[:10]
            fig.add_trace(go.Bar(x=features, y=importance, name='Importance'),
                         row=2, col=1)
        
        # Correlation heatmap (simplified)
        corr_matrix = data.corr()
        fig.add_trace(go.Heatmap(z=corr_matrix.values, x=corr_matrix.columns, 
                               y=corr_matrix.columns, name='Correlation'),
                     row=2, col=2)
        
        # Residuals
        residuals = data.iloc[:, 0] - predictions
        fig.add_trace(go.Scatter(x=data.index, y=residuals, mode='markers', 
                               name='Residuals', marker=dict(size=3)),
                     row=3, col=1)
        
        # Portfolio value (if backtest available)
        if backtest_results and 'equity_curve' in backtest_results:
            equity = backtest_results['equity_curve']
            fig.add_trace(go.Scatter(x=equity.index, y=equity, mode='lines', 
                                   name='Portfolio Value'),
                         row=3, col=2)
        
        fig.update_layout(height=900, showlegend=True, title_text="Financial ML Dashboard")
        return fig
    
    def save_plot(self, fig: Any, filepath: str, dpi: int = 300):
        """Save plot to file."""
        if hasattr(fig, 'savefig'):  # Matplotlib figure
            fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
        elif hasattr(fig, 'write_html'):  # Plotly figure
            if filepath.endswith('.html'):
                fig.write_html(filepath)
            else:
                fig.write_image(filepath)
        
        logger.info(f"Plot saved to {filepath}")
    
    def show_plot(self, fig: Any):
        """Display plot."""
        if hasattr(fig, 'show'):  # Plotly figure
            fig.show()
        else:  # Matplotlib figure
            plt.show()
