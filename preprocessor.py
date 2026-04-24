import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer, KNNImputer
import logging

logger = logging.getLogger(__name__)

class FinancialDataPreprocessor:
    """
    Comprehensive preprocessor for financial datasets with time series capabilities.
    Handles cleaning, scaling, and preparation for ML models.
    """
    
    def __init__(self, scaler_type: str = 'standard', handle_outliers: bool = True):
        self.scaler_type = scaler_type
        self.handle_outliers = handle_outliers
        self.scalers = {}
        self.imputers = {}
        self.feature_stats = {}
        
    def preprocess(self, df: pd.DataFrame, target_column: Optional[str] = None,
                  period_type: str = 'daily') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Complete preprocessing pipeline for financial data.
        
        Args:
            df: Input DataFrame
            target_column: Name of target column
            period_type: Type of time period ('daily', 'weekly', 'monthly', 'yearly')
            
        Returns:
            Tuple of (preprocessed features, target series)
        """
        logger.info("Starting preprocessing pipeline...")
        
        # Make a copy to avoid modifying original data
        df_processed = df.copy()
        
        # 1. Handle outliers
        if self.handle_outliers:
            df_processed = self._handle_outliers(df_processed)
        
        # 2. Create time-based features
        df_processed = self._create_time_features(df_processed, period_type)
        
        # 3. Create lag features
        df_processed = self._create_lag_features(df_processed)
        
        # 4. Create rolling window features
        df_processed = self._create_rolling_features(df_processed)
        
        # 5. Handle missing values
        df_processed = self._handle_missing_values_advanced(df_processed)
        
        # 6. Scale features
        df_processed = self._scale_features(df_processed)
        
        # 7. Separate features and target
        features, target = self._separate_features_target(df_processed, target_column)
        
        logger.info(f"Preprocessing completed. Features shape: {features.shape}")
        
        return features, target
    
    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle outliers using IQR method and capping."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Cap outliers
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
            
            # Store statistics for later use
            self.feature_stats[col] = {
                'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
                'lower_bound': lower_bound, 'upper_bound': upper_bound
            }
        
        logger.info("Outlier handling completed")
        return df
    
    def _create_time_features(self, df: pd.DataFrame, period_type: str) -> pd.DataFrame:
        """Create time-based features from datetime index."""
        if not isinstance(df.index, pd.DatetimeIndex):
            return df
        
        # Basic time features
        df['year'] = df.index.year
        df['month'] = df.index.month
        df['day'] = df.index.day
        df['dayofweek'] = df.index.dayofweek
        df['quarter'] = df.index.quarter
        
        # Period-specific features
        if period_type == 'daily':
            df['is_weekend'] = (df.index.dayofweek >= 5).astype(int)
            df['is_month_start'] = df.index.is_month_start.astype(int)
            df['is_month_end'] = df.index.is_month_end.astype(int)
            df['is_quarter_start'] = df.index.is_quarter_start.astype(int)
            df['is_quarter_end'] = df.index.is_quarter_end.astype(int)
            
        elif period_type == 'weekly':
            df['week_of_year'] = df.index.isocalendar().week
            
        elif period_type == 'monthly':
            df['days_in_month'] = df.index.days_in_month
            
        # Cyclical encoding for better ML performance
        df['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
        df['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)
        df['day_sin'] = np.sin(2 * np.pi * df.index.day / 31)
        df['day_cos'] = np.cos(2 * np.pi * df.index.day / 31)
        df['dayofweek_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
        df['dayofweek_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
        
        logger.info("Time features created")
        return df
    
    def _create_lag_features(self, df: pd.DataFrame, lags: List[int] = [1, 2, 3, 5, 10]) -> pd.DataFrame:
        """Create lag features for time series data."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            for lag in lags:
                lag_col_name = f"{col}_lag_{lag}"
                df[lag_col_name] = df[col].shift(lag)
        
        logger.info(f"Lag features created for lags: {lags}")
        return df
    
    def _create_rolling_features(self, df: pd.DataFrame, windows: List[int] = [3, 7, 14, 30]) -> pd.DataFrame:
        """Create rolling window features."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            for window in windows:
                # Rolling mean
                df[f"{col}_rolling_mean_{window}"] = df[col].rolling(window=window).mean()
                
                # Rolling std
                df[f"{col}_rolling_std_{window}"] = df[col].rolling(window=window).std()
                
                # Rolling min/max
                df[f"{col}_rolling_min_{window}"] = df[col].rolling(window=window).min()
                df[f"{col}_rolling_max_{window}"] = df[col].rolling(window=window).max()
                
                # Rolling median
                df[f"{col}_rolling_median_{window}"] = df[col].rolling(window=window).median()
        
        logger.info(f"Rolling features created for windows: {windows}")
        return df
    
    def _handle_missing_values_advanced(self, df: pd.DataFrame) -> pd.DataFrame:
        """Advanced missing value handling for time series data."""
        # Forward fill for time series
        df = df.fillna(method='ffill')
        
        # Backward fill for remaining NaNs
        df = df.fillna(method='bfill')
        
        # For remaining NaNs, use KNN imputation
        if df.isnull().sum().sum() > 0:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                imputer = KNNImputer(n_neighbors=5)
                df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
                self.imputers['knn'] = imputer
        
        logger.info("Advanced missing value handling completed")
        return df
    
    def _scale_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale numeric features."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return df
        
        # Choose scaler based on type
        if self.scaler_type == 'standard':
            scaler = StandardScaler()
        elif self.scaler_type == 'minmax':
            scaler = MinMaxScaler()
        elif self.scaler_type == 'robust':
            scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaler type: {self.scaler_type}")
        
        # Fit and transform
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
        self.scalers['main'] = scaler
        
        logger.info(f"Features scaled using {self.scaler_type} scaler")
        return df
    
    def _separate_features_target(self, df: pd.DataFrame, target_column: Optional[str]) -> Tuple[pd.DataFrame, pd.Series]:
        """Separate features and target."""
        if target_column and target_column in df.columns:
            target = df[target_column]
            features = df.drop(columns=[target_column])
        else:
            # If no target specified, assume last column is target
            target = df.iloc[:, -1]
            features = df.iloc[:, :-1]
        
        return features, target
    
    def inverse_transform_target(self, target_scaled: np.ndarray) -> np.ndarray:
        """Inverse transform scaled target values."""
        if 'main' in self.scalers:
            return self.scalers['main'].inverse_transform(target_scaled.reshape(-1, 1)).flatten()
        return target_scaled
    
    def create_train_test_split(self, features: pd.DataFrame, target: pd.Series,
                              test_size: float = 0.2, validation_size: float = 0.1) -> Dict[str, Any]:
        """
        Create train/validation/test splits for time series data.
        Maintains temporal order.
        """
        n_samples = len(features)
        
        # Calculate split indices
        test_start = int(n_samples * (1 - test_size))
        val_start = int(n_samples * (1 - test_size - validation_size))
        
        # Split data
        X_train = features.iloc[:val_start]
        y_train = target.iloc[:val_start]
        
        X_val = features.iloc[val_start:test_start]
        y_val = target.iloc[val_start:test_start]
        
        X_test = features.iloc[test_start:]
        y_test = target.iloc[test_start:]
        
        splits = {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test
        }
        
        logger.info(f"Data split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return splits
    
    def get_feature_importance_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get information about feature importance and statistics."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        feature_info = {
            'feature_count': len(df.columns),
            'numeric_features': len(numeric_cols),
            'missing_values': df.isnull().sum().to_dict(),
            'feature_correlations': df[numeric_cols].corr().to_dict() if len(numeric_cols) > 0 else {},
            'feature_statistics': df[numeric_cols].describe().to_dict() if len(numeric_cols) > 0 else {}
        }
        
        return feature_info
