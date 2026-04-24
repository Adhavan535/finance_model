import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import ta
from ta import add_all_ta_features
from ta.volatility import AverageTrueRange, BollingerBands
from ta.trend import MACD, ADXIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
import logging

logger = logging.getLogger(__name__)

class FinancialFeatureEngineer:
    """
    Advanced feature engineering for financial time series data.
    Includes technical indicators, statistical features, and period-specific features.
    """
    
    def __init__(self):
        self.feature_columns = []
        self.technical_indicators = {}
        
    def engineer_features(self, df: pd.DataFrame, ohlcv_columns: Optional[Dict[str, str]] = None,
                         period_type: str = 'daily') -> pd.DataFrame:
        """
        Comprehensive feature engineering for financial data.
        
        Args:
            df: Input DataFrame with financial data
            ohlcv_columns: Dict mapping OHLCV column names {'open': 'Open', 'high': 'High', ...}
            period_type: Type of time period ('daily', 'weekly', 'monthly', 'yearly')
            
        Returns:
            DataFrame with engineered features
        """
        logger.info("Starting feature engineering...")
        
        df_features = df.copy()
        
        # 1. Technical indicators (if OHLCV data available)
        if ohlcv_columns:
            df_features = self._add_technical_indicators(df_features, ohlcv_columns)
        
        # 2. Price-based features
        df_features = self._add_price_features(df_features, ohlcv_columns)
        
        # 3. Volume-based features
        df_features = self._add_volume_features(df_features, ohlcv_columns)
        
        # 4. Statistical features
        df_features = self._add_statistical_features(df_features)
        
        # 5. Period-specific features
        df_features = self._add_period_features(df_features, period_type)
        
        # 6. Interaction features
        df_features = self._add_interaction_features(df_features)
        
        # 7. Domain-specific financial features
        df_features = self._add_financial_features(df_features, ohlcv_columns)
        
        # Store feature columns
        self.feature_columns = list(df_features.columns)
        
        logger.info(f"Feature engineering completed. Total features: {len(df_features.columns)}")
        
        return df_features
    
    def _add_technical_indicators(self, df: pd.DataFrame, ohlcv_columns: Dict[str, str]) -> pd.DataFrame:
        """Add technical indicators using ta library."""
        try:
            # Map standard column names
            df_mapped = df.rename(columns={v: k for k, v in ohlcv_columns.items()})
            
            # Add all technical indicators
            df_ta = add_all_ta_features(
                df_mapped,
                open="Open", high="High", low="Low", close="Close", volume="Volume",
                fillna=True
            )
            
            # Select useful indicators to avoid too many features
            useful_indicators = [
                'trend_sma_fast', 'trend_sma_slow', 'trend_ema_fast', 'trend_ema_slow',
                'trend_macd', 'trend_macd_signal', 'trend_adx', 'momentum_rsi',
                'momentum_stoch', 'momentum_stoch_signal', 'volatility_atr',
                'volatility_bbm', 'volatility_bbu', 'volatility_bbl', 'others_cr'
            ]
            
            # Add only useful indicators that exist
            for indicator in useful_indicators:
                if indicator in df_ta.columns:
                    df[f"ta_{indicator}"] = df_ta[indicator]
                    self.technical_indicators[indicator] = f"ta_{indicator}"
            
            logger.info("Technical indicators added successfully")
            
        except Exception as e:
            logger.warning(f"Could not add technical indicators: {str(e)}")
        
        return df
    
    def _add_price_features(self, df: pd.DataFrame, ohlcv_columns: Optional[Dict[str, str]]) -> pd.DataFrame:
        """Add price-based features."""
        if not ohlcv_columns:
            return df
            
        close_col = ohlcv_columns.get('close')
        high_col = ohlcv_columns.get('high')
        low_col = ohlcv_columns.get('low')
        open_col = ohlcv_columns.get('open')
        
        if close_col:
            close = df[close_col]
            
            # Price changes
            df['price_change'] = close.pct_change()
            df['price_change_abs'] = abs(df['price_change'])
            df['log_return'] = np.log(close / close.shift(1))
            
            # Price momentum
            for period in [1, 3, 5, 10, 20]:
                df[f'price_momentum_{period}'] = close.pct_change(period)
                df[f'price_change_{period}'] = close - close.shift(period)
            
            # Moving averages
            for period in [5, 10, 20, 50, 200]:
                df[f'ma_{period}'] = close.rolling(period).mean()
                df[f'price_to_ma_{period}'] = close / df[f'ma_{period}']
            
            # Price position within range
            if high_col and low_col:
                df['price_position'] = (close - df[low_col]) / (df[high_col] - df[low_col])
                df['high_low_ratio'] = df[high_col] / df[low_col]
            
            # Volatility measures
            df['volatility_5'] = close.rolling(5).std()
            df['volatility_20'] = close.rolling(20).std()
            df['volatility_ratio'] = df['volatility_5'] / df['volatility_20']
        
        logger.info("Price features added")
        return df
    
    def _add_volume_features(self, df: pd.DataFrame, ohlcv_columns: Optional[Dict[str, str]]) -> pd.DataFrame:
        """Add volume-based features."""
        volume_col = ohlcv_columns.get('volume') if ohlcv_columns else None
        
        if volume_col and volume_col in df.columns:
            volume = df[volume_col]
            
            # Volume moving averages
            for period in [5, 10, 20, 50]:
                df[f'volume_ma_{period}'] = volume.rolling(period).mean()
                df[f'volume_ratio_{period}'] = volume / df[f'volume_ma_{period}']
            
            # Volume price trend
            close_col = ohlcv_columns.get('close')
            if close_col:
                vpt = volume * np.sign(df[close_col].pct_change())
                df['volume_price_trend'] = vpt.cumsum()
            
            # On-balance volume
            if close_col:
                obv = volume * np.sign(df[close_col] - df[close_col].shift(1))
                df['on_balance_volume'] = obv.cumsum()
        
        logger.info("Volume features added")
        return df
    
    def _add_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add statistical features."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            # Rolling statistics
            for window in [5, 10, 20]:
                df[f'{col}_zscore_{window}'] = (df[col] - df[col].rolling(window).mean()) / df[col].rolling(window).std()
                df[f'{col}_percentile_{window}'] = df[col].rolling(window).rank(pct=True)
                
                # Rate of change
                df[f'{col}_roc_{window}'] = df[col].pct_change(window)
            
            # Skewness and kurtosis
            for window in [10, 20]:
                df[f'{col}_skew_{window}'] = df[col].rolling(window).skew()
                df[f'{col}_kurt_{window}'] = df[col].rolling(window).kurt()
        
        logger.info("Statistical features added")
        return df
    
    def _add_period_features(self, df: pd.DataFrame, period_type: str) -> pd.DataFrame:
        """Add period-specific features."""
        if not isinstance(df.index, pd.DatetimeIndex):
            return df
        
        # Year-based features
        df['year_progress'] = (df.index.dayofyear - 1) / 365.0
        
        if period_type == 'daily':
            # Intraday patterns
            df['hour'] = df.index.hour
            df['minute'] = df.index.minute
            df['time_of_day'] = df.index.hour + df.index.minute / 60.0
            
            # Market session indicators (assuming stock market hours)
            df['is_pre_market'] = ((df.index.hour >= 4) & (df.index.hour < 9)).astype(int)
            df['is_market_hours'] = ((df.index.hour >= 9) & (df.index.hour < 16)).astype(int)
            df['is_after_hours'] = ((df.index.hour >= 16) & (df.index.hour < 20)).astype(int)
            
        elif period_type == 'weekly':
            # Week-based features
            df['week_of_month'] = (df.index.day - 1) // 7 + 1
            df['is_first_week'] = (df['week_of_month'] == 1).astype(int)
            df['is_last_week'] = (df['week_of_month'] >= 4).astype(int)
            
        elif period_type == 'monthly':
            # Month-based features
            df['days_in_month'] = df.index.days_in_month
            df['month_progress'] = (df.index.day - 1) / df['days_in_month']
            
        # Seasonal features
        df['is_summer'] = df.index.month.isin([6, 7, 8]).astype(int)
        df['is_winter'] = df.index.month.isin([12, 1, 2]).astype(int)
        df['is_holiday_season'] = df.index.month.isin([11, 12]).astype(int)
        
        logger.info(f"Period features added for {period_type}")
        return df
    
    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add interaction features between variables."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:10]  # Limit to avoid explosion
        
        # Create pairwise interactions for important features
        important_features = [col for col in numeric_cols if any(keyword in col.lower() 
                             for keyword in ['price', 'volume', 'momentum', 'trend'])]
        
        for i, col1 in enumerate(important_features[:5]):  # Limit interactions
            for col2 in important_features[i+1:6]:
                if col1 in df.columns and col2 in df.columns:
                    df[f'{col1}_x_{col2}'] = df[col1] * df[col2]
                    df[f'{col1}_div_{col2}'] = df[col1] / (df[col2] + 1e-8)
        
        logger.info("Interaction features added")
        return df
    
    def _add_financial_features(self, df: pd.DataFrame, ohlcv_columns: Optional[Dict[str, str]]) -> pd.DataFrame:
        """Add domain-specific financial features."""
        if not ohlcv_columns:
            return df
            
        close_col = ohlcv_columns.get('close')
        high_col = ohlcv_columns.get('high')
        low_col = ohlcv_columns.get('low')
        volume_col = ohlcv_columns.get('volume')
        
        if close_col:
            close = df[close_col]
            
            # Support and resistance levels
            df['support_20'] = close.rolling(20).min()
            df['resistance_20'] = close.rolling(20).max()
            df['price_to_support'] = close / df['support_20']
            df['price_to_resistance'] = close / df['resistance_20']
            
            # Price channels
            df['upper_channel'] = close.rolling(20).mean() + 2 * close.rolling(20).std()
            df['lower_channel'] = close.rolling(20).mean() - 2 * close.rolling(20).std()
            df['channel_position'] = (close - df['lower_channel']) / (df['upper_channel'] - df['lower_channel'])
            
            # Breakout indicators
            df['is_breakout_up'] = (close > df['resistance_20'].shift(1)).astype(int)
            df['is_breakout_down'] = (close < df['support_20'].shift(1)).astype(int)
            
            # Accumulation/Distribution
            if high_col and low_col and volume_col:
                money_flow_multiplier = ((close - df[low_col]) - (df[high_col] - close)) / (df[high_col] - df[low_col])
                money_flow_volume = money_flow_multiplier * df[volume_col]
                df['accumulation_distribution'] = money_flow_volume.cumsum()
        
        logger.info("Financial features added")
        return df
    
    def select_features(self, df: pd.DataFrame, method: str = 'correlation', 
                       threshold: float = 0.95, target_column: Optional[str] = None) -> pd.DataFrame:
        """
        Feature selection to reduce dimensionality.
        
        Args:
            df: DataFrame with all features
            method: Selection method ('correlation', 'variance', 'mutual_info')
            threshold: Threshold for feature selection
            target_column: Target column for supervised selection
            
        Returns:
            DataFrame with selected features
        """
        logger.info(f"Selecting features using {method} method...")
        
        if method == 'correlation':
            # Remove highly correlated features
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            corr_matrix = df[numeric_cols].corr().abs()
            
            # Select upper triangle of correlation matrix
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            
            # Find features to remove
            to_remove = [column for column in upper.columns if any(upper[column] > threshold)]
            
            df_selected = df.drop(columns=to_remove)
            logger.info(f"Removed {len(to_remove)} highly correlated features")
            
        elif method == 'variance':
            # Remove low variance features
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            variance = df[numeric_cols].var()
            low_variance_cols = variance[variance < threshold].index
            
            df_selected = df.drop(columns=low_variance_cols)
            logger.info(f"Removed {len(low_variance_cols)} low variance features")
            
        else:
            df_selected = df.copy()
        
        logger.info(f"Feature selection completed. Final features: {len(df_selected.columns)}")
        
        return df_selected
    
    def get_feature_importance_ranking(self, df: pd.DataFrame, target_column: str) -> Dict[str, float]:
        """Rank features by importance using correlation with target."""
        if target_column not in df.columns:
            raise ValueError(f"Target column {target_column} not found")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.drop(target_column)
        correlations = df[numeric_cols].corrwith(df[target_column]).abs()
        
        # Sort by correlation strength
        feature_ranking = correlations.sort_values(ascending=False).to_dict()
        
        return feature_ranking
