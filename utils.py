import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional, Tuple, Any, Union
import json
import os
from datetime import datetime, timedelta
import warnings

logger = logging.getLogger(__name__)

def setup_logging(log_level: str = 'INFO', log_file: Optional[str] = None):
    """Setup logging configuration."""
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    if log_file:
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format=log_format,
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
    else:
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format=log_format
        )

def validate_financial_data(df: pd.DataFrame, required_columns: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Validate financial data structure and content.
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        
    Returns:
        Validation report
    """
    validation_report = {
        'is_valid': True,
        'warnings': [],
        'errors': [],
        'info': {}
    }
    
    # Check if DataFrame is empty
    if df.empty:
        validation_report['is_valid'] = False
        validation_report['errors'].append("DataFrame is empty")
        return validation_report
    
    # Check for required columns
    if required_columns:
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            validation_report['is_valid'] = False
            validation_report['errors'].append(f"Missing required columns: {missing_columns}")
    
    # Check data types
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    if len(numeric_columns) == 0:
        validation_report['warnings'].append("No numeric columns found")
    
    # Check for missing values
    missing_info = df.isnull().sum()
    high_missing = missing_info[missing_info > len(df) * 0.5]
    if len(high_missing) > 0:
        validation_report['warnings'].append(f"High missing values in columns: {high_missing.index.tolist()}")
    
    # Check for duplicate rows
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        validation_report['warnings'].append(f"Found {duplicate_count} duplicate rows")
    
    # Check date index if exists
    if hasattr(df.index, 'date'):
        if isinstance(df.index, pd.DatetimeIndex):
            validation_report['info']['date_range'] = {
                'start': df.index.min(),
                'end': df.index.max(),
                'frequency': pd.infer_freq(df.index)
            }
        else:
            validation_report['warnings'].append("Index is not datetime type")
    
    validation_report['info']['shape'] = df.shape
    validation_report['info']['columns'] = list(df.columns)
    validation_report['info']['dtypes'] = df.dtypes.to_dict()
    
    return validation_report

def calculate_financial_ratios(df: pd.DataFrame, price_col: str = 'Close', 
                              volume_col: Optional[str] = None) -> pd.DataFrame:
    """
    Calculate common financial ratios and indicators.
    
    Args:
        df: DataFrame with price data
        price_col: Name of price column
        volume_col: Name of volume column (optional)
        
    Returns:
        DataFrame with calculated ratios
    """
    df_ratios = df.copy()
    
    if price_col not in df.columns:
        raise ValueError(f"Price column '{price_col}' not found")
    
    prices = df[price_col]
    
    # Price-based ratios
    df_ratios['price_change'] = prices.pct_change()
    df_ratios['log_return'] = np.log(prices / prices.shift(1))
    df_ratios['cumulative_return'] = (1 + df_ratios['price_change']).cumprod() - 1
    
    # Moving averages and ratios
    for period in [5, 10, 20, 50]:
        ma = prices.rolling(period).mean()
        df_ratios[f'price_to_ma_{period}'] = prices / ma
        df_ratios[f'ma_ratio_{period}'] = ma / ma.shift(1)
    
    # Volatility measures
    df_ratios['volatility_5'] = prices.rolling(5).std()
    df_ratios['volatility_20'] = prices.rolling(20).std()
    df_ratios['volatility_ratio'] = df_ratios['volatility_5'] / df_ratios['volatility_20']
    
    # RSI (Relative Strength Index)
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df_ratios['rsi'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    bb_period = 20
    bb_std = 2
    bb_middle = prices.rolling(bb_period).mean()
    bb_std_dev = prices.rolling(bb_period).std()
    df_ratios['bb_upper'] = bb_middle + (bb_std_dev * bb_std)
    df_ratios['bb_lower'] = bb_middle - (bb_std_dev * bb_std)
    df_ratios['bb_position'] = (prices - df_ratios['bb_lower']) / (df_ratios['bb_upper'] - df_ratios['bb_lower'])
    
    # Volume-based indicators
    if volume_col and volume_col in df.columns:
        volume = df[volume_col]
        
        # Volume moving averages
        for period in [5, 20]:
            df_ratios[f'volume_ma_{period}'] = volume.rolling(period).mean()
            df_ratios[f'volume_ratio_{period}'] = volume / df_ratios[f'volume_ma_{period}']
        
        # On-Balance Volume
        obv = volume * np.sign(prices.diff())
        df_ratios['obv'] = obv.cumsum()
        
        # Volume-Weighted Average Price (VWAP)
        typical_price = (prices + df.get('High', prices) + df.get('Low', prices)) / 3
        vwap = (typical_price * volume).rolling(20).sum() / volume.rolling(20).sum()
        df_ratios['vwap'] = vwap
        df_ratios['price_to_vwap'] = prices / vwap
    
    return df_ratios

def detect_outliers_iqr(df: pd.DataFrame, columns: Optional[List[str]] = None, 
                       threshold: float = 1.5) -> Dict[str, pd.Series]:
    """
    Detect outliers using IQR method.
    
    Args:
        df: DataFrame to analyze
        columns: Specific columns to check (if None, check all numeric)
        threshold: IQR threshold multiplier
        
    Returns:
        Dictionary with outlier masks for each column
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns
    
    outliers = {}
    
    for col in columns:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
            outliers[col] = outlier_mask
    
    return outliers

def resample_time_series(df: pd.DataFrame, frequency: str, 
                        agg_dict: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """
    Resample time series data to different frequency.
    
    Args:
        df: DataFrame with datetime index
        frequency: Target frequency ('D', 'W', 'M', 'Q', 'Y')
        agg_dict: Dictionary of aggregation methods per column
        
    Returns:
        Resampled DataFrame
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have datetime index for resampling")
    
    if agg_dict is None:
        # Default aggregation methods
        agg_dict = {}
        for col in df.columns:
            if df[col].dtype in ['float64', 'int64']:
                agg_dict[col] = 'mean'
            else:
                agg_dict[col] = 'last'
    
    return df.resample(frequency).agg(agg_dict)

def split_time_series(df: pd.DataFrame, train_ratio: float = 0.7, 
                     val_ratio: float = 0.15) -> Dict[str, pd.DataFrame]:
    """
    Split time series data into train/validation/test sets maintaining temporal order.
    
    Args:
        df: DataFrame to split
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        
    Returns:
        Dictionary with train/val/test DataFrames
    """
    n = len(df)
    
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    splits = {
        'train': df.iloc[:train_end],
        'val': df.iloc[train_end:val_end],
        'test': df.iloc[val_end:]
    }
    
    return splits

def calculate_performance_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate comprehensive performance metrics for regression models.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Dictionary with performance metrics
    """
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    metrics = {
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'mae': mean_absolute_error(y_true, y_pred),
        'r2': r2_score(y_true, y_pred),
        'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100,
        'mean_error': np.mean(y_true - y_pred),
        'std_error': np.std(y_true - y_pred)
    }
    
    # Direction accuracy
    if len(y_true) > 1:
        true_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        metrics['direction_accuracy'] = np.mean(true_direction == pred_direction) * 100
    
    return metrics

def save_results(results: Dict[str, Any], filepath: str, format: str = 'json'):
    """
    Save results to file.
    
    Args:
        results: Results dictionary
        filepath: Output file path
        format: Output format ('json', 'csv', 'pickle')
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    if format == 'json':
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
            elif isinstance(obj, pd.DataFrame):
                return obj.to_dict()
            return obj
        
        with open(filepath, 'w') as f:
            json.dump(results, f, default=convert_numpy, indent=2)
    
    elif format == 'csv':
        if isinstance(results, pd.DataFrame):
            results.to_csv(filepath, index=False)
        else:
            raise ValueError("Results must be a DataFrame for CSV format")
    
    elif format == 'pickle':
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(results, f)
    
    logger.info(f"Results saved to {filepath}")

def load_results(filepath: str, format: str = 'json') -> Dict[str, Any]:
    """
    Load results from file.
    
    Args:
        filepath: Input file path
        format: Input format ('json', 'csv', 'pickle')
        
    Returns:
        Loaded results
    """
    if format == 'json':
        with open(filepath, 'r') as f:
            return json.load(f)
    
    elif format == 'csv':
        return pd.read_csv(filepath)
    
    elif format == 'pickle':
        import pickle
        with open(filepath, 'rb') as f:
            return pickle.load(f)

def create_date_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Create date-based features from datetime index.
    
    Args:
        dates: DatetimeIndex
        
    Returns:
        DataFrame with date features
    """
    features = pd.DataFrame(index=dates)
    
    features['year'] = dates.year
    features['month'] = dates.month
    features['day'] = dates.day
    features['dayofweek'] = dates.dayofweek
    features['quarter'] = dates.quarter
    features['weekofyear'] = dates.isocalendar().week
    
    # Cyclical encoding
    features['month_sin'] = np.sin(2 * np.pi * dates.month / 12)
    features['month_cos'] = np.cos(2 * np.pi * dates.month / 12)
    features['day_sin'] = np.sin(2 * np.pi * dates.day / 31)
    features['day_cos'] = np.cos(2 * np.pi * dates.day / 31)
    features['dayofweek_sin'] = np.sin(2 * np.pi * dates.dayofweek / 7)
    features['dayofweek_cos'] = np.cos(2 * np.pi * dates.dayofweek / 7)
    
    # Special dates
    features['is_weekend'] = (dates.dayofweek >= 5).astype(int)
    features['is_month_start'] = dates.is_month_start.astype(int)
    features['is_month_end'] = dates.is_month_end.astype(int)
    features['is_quarter_start'] = dates.is_quarter_start.astype(int)
    features['is_quarter_end'] = dates.is_quarter_end.astype(int)
    
    return features

def suppress_warnings():
    """Suppress common warnings for cleaner output."""
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=UserWarning)
    warnings.filterwarnings('ignore', category=RuntimeWarning)

def format_number(num: float, precision: int = 4) -> str:
    """Format number for display."""
    if abs(num) >= 1e6:
        return f"{num/1e6:.{precision}f}M"
    elif abs(num) >= 1e3:
        return f"{num/1e3:.{precision}f}K"
    else:
        return f"{num:.{precision}f}"

def get_memory_usage() -> Dict[str, float]:
    """Get current memory usage statistics."""
    import psutil
    process = psutil.Process()
    memory_info = process.memory_info()
    
    return {
        'rss_mb': memory_info.rss / 1024 / 1024,  # Resident Set Size
        'vms_mb': memory_info.vms / 1024 / 1024,  # Virtual Memory Size
        'percent': process.memory_percent()
    }

class Timer:
    """Context manager for timing operations."""
    
    def __init__(self, description: str = "Operation"):
        self.description = description
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        logger.info(f"Starting {self.description}...")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = datetime.now()
        duration = self.end_time - self.start_time
        logger.info(f"{self.description} completed in {duration.total_seconds():.2f} seconds")
