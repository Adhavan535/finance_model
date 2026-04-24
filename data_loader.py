import pandas as pd
import numpy as np
import kaggle
import os
from typing import Optional, Dict, Any, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class KaggleDataLoader:
    """
    A comprehensive data loader for Kaggle financial datasets.
    Supports various financial data formats and automatic preprocessing.
    """
    
    def __init__(self, download_path: str = "data"):
        self.download_path = download_path
        os.makedirs(download_path, exist_ok=True)
        
    def load_dataset(self, dataset_name: str, file_name: Optional[str] = None, 
                    auto_preprocess: bool = True) -> pd.DataFrame:
        """
        Load a Kaggle dataset and optionally preprocess it.
        
        Args:
            dataset_name: Kaggle dataset identifier (e.g., 'username/dataset-name')
            file_name: Specific file to load from dataset (if None, loads first CSV)
            auto_preprocess: Whether to automatically apply preprocessing
            
        Returns:
            Preprocessed DataFrame
        """
        try:
            # Download dataset if not already present
            self._download_dataset(dataset_name)
            
            # Load the data
            df = self._load_csv_file(dataset_name, file_name)
            
            if auto_preprocess:
                df = self._auto_preprocess(df)
                
            logger.info(f"Successfully loaded dataset: {dataset_name}")
            logger.info(f"Shape: {df.shape}, Columns: {list(df.columns)}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading dataset {dataset_name}: {str(e)}")
            raise
    
    def _download_dataset(self, dataset_name: str):
        """Download dataset from Kaggle if not already present."""
        dataset_path = os.path.join(self.download_path, dataset_name.replace('/', '-'))
        
        if not os.path.exists(dataset_path):
            logger.info(f"Downloading dataset: {dataset_name}")
            kaggle.api.dataset_download_files(dataset_name, path=dataset_path, unzip=True)
        else:
            logger.info(f"Dataset already exists: {dataset_name}")
    
    def _load_csv_file(self, dataset_name: str, file_name: Optional[str] = None) -> pd.DataFrame:
        """Load CSV file from downloaded dataset."""
        dataset_path = os.path.join(self.download_path, dataset_name.replace('/', '-'))
        
        if file_name:
            file_path = os.path.join(dataset_path, file_name)
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")
            return pd.read_csv(file_path)
        else:
            # Find first CSV file
            csv_files = [f for f in os.listdir(dataset_path) if f.endswith('.csv')]
            if not csv_files:
                raise FileNotFoundError("No CSV files found in dataset")
            
            file_path = os.path.join(dataset_path, csv_files[0])
            return pd.read_csv(file_path)
    
    def _auto_preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply automatic preprocessing to financial data."""
        logger.info("Applying automatic preprocessing...")
        
        # Handle missing values
        df = self._handle_missing_values(df)
        
        # Detect and convert date columns
        df = self._detect_date_columns(df)
        
        # Detect and convert numeric columns
        df = self._detect_numeric_columns(df)
        
        # Remove duplicates
        initial_rows = len(df)
        df = df.drop_duplicates()
        if len(df) < initial_rows:
            logger.info(f"Removed {initial_rows - len(df)} duplicate rows")
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in financial data."""
        missing_info = df.isnull().sum()
        missing_cols = missing_info[missing_info > 0]
        
        if len(missing_cols) > 0:
            logger.info(f"Found missing values in columns: {list(missing_cols.index)}")
            
            # For numeric columns, use forward fill then backward fill
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if col in missing_cols.index:
                    df[col] = df[col].fillna(method='ffill').fillna(method='bfill')
            
            # For categorical columns, use mode
            categorical_cols = df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if col in missing_cols.index:
                    df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown')
        
        return df
    
    def _detect_date_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Automatically detect and convert date columns."""
        date_columns = []
        
        for col in df.columns:
            # Check common date column names
            if any(keyword in col.lower() for keyword in ['date', 'time', 'timestamp']):
                try:
                    df[col] = pd.to_datetime(df[col], errors='coerce')
                    if df[col].notna().sum() > len(df) * 0.8:  # At least 80% valid dates
                        date_columns.append(col)
                        logger.info(f"Converted {col} to datetime")
                except:
                    pass
        
        # Set date column as index if found
        if date_columns and len(df) > 0:
            df = df.set_index(date_columns[0])
            df = df.sort_index()
        
        return df
    
    def _detect_numeric_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert object columns that should be numeric."""
        for col in df.select_dtypes(include=['object']).columns:
            # Skip date columns
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                continue
                
            # Try to convert to numeric
            try:
                # Remove common non-numeric characters
                cleaned_series = df[col].astype(str).str.replace(r'[$,%]', '', regex=True)
                numeric_series = pd.to_numeric(cleaned_series, errors='coerce')
                
                # If conversion is successful for most values
                if numeric_series.notna().sum() > len(df) * 0.8:
                    df[col] = numeric_series
                    logger.info(f"Converted {col} to numeric")
            except:
                pass
        
        return df
    
    def get_dataset_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get comprehensive information about the dataset."""
        info = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_columns': list(df.select_dtypes(include=[np.number]).columns),
            'categorical_columns': list(df.select_dtypes(include=['object']).columns),
            'date_columns': list(df.select_dtypes(include=['datetime64']).columns),
            'memory_usage': df.memory_usage(deep=True).sum(),
        }
        
        # Add date range if datetime index exists
        if hasattr(df.index, 'date') and isinstance(df.index, pd.DatetimeIndex):
            info['date_range'] = {
                'start': df.index.min(),
                'end': df.index.max(),
                'frequency': pd.infer_freq(df.index)
            }
        
        return info
    
    def load_multiple_files(self, dataset_name: str, file_pattern: str = "*.csv") -> Dict[str, pd.DataFrame]:
        """Load multiple CSV files from a dataset."""
        dataset_path = os.path.join(self.download_path, dataset_name.replace('/', '-'))
        
        if not os.path.exists(dataset_path):
            self._download_dataset(dataset_name)
        
        files = {}
        for file_path in os.listdir(dataset_path):
            if file_path.endswith('.csv'):
                try:
                    file_name = file_path.replace('.csv', '')
                    files[file_name] = pd.read_csv(os.path.join(dataset_path, file_path))
                    logger.info(f"Loaded {file_name}: {files[file_name].shape}")
                except Exception as e:
                    logger.error(f"Error loading {file_path}: {str(e)}")
        
        return files
