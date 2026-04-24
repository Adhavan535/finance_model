import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score
import xgboost as xgb
import lightgbm as lgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU
from tensorflow.keras.callbacks import EarlyStopping
import joblib
import logging

logger = logging.getLogger(__name__)

class FinanceMLModel:
    """
    Comprehensive ML model framework for financial predictions.
    Supports regression, classification, and time series forecasting.
    """
    
    def __init__(self, model_type: str = 'ensemble'):
        self.model_type = model_type
        self.models = {}
        self.trained_models = {}
        self.feature_importance = {}
        self.model_performance = {}
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
              task_type: str = 'regression') -> Dict[str, Any]:
        """
        Train multiple ML models and return performance metrics.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            task_type: 'regression' or 'classification'
            
        Returns:
            Dictionary with model performance metrics
        """
        logger.info(f"Training {self.model_type} models for {task_type} task...")
        
        if task_type == 'regression':
            models = self._get_regression_models()
            metrics_func = self._regression_metrics
        else:
            models = self._get_classification_models()
            metrics_func = self._classification_metrics
        
        results = {}
        
        for name, model in models.items():
            try:
                logger.info(f"Training {name}...")
                
                # Train model
                model.fit(X_train, y_train)
                
                # Store trained model
                self.trained_models[name] = model
                
                # Predictions
                train_pred = model.predict(X_train)
                val_pred = model.predict(X_val) if X_val is not None else train_pred
                
                # Calculate metrics
                train_metrics = metrics_func(y_train, train_pred)
                val_metrics = metrics_func(y_val, val_pred) if y_val is not None else train_metrics
                
                # Feature importance (if available)
                importance = self._get_feature_importance(model, X_train.columns)
                if importance:
                    self.feature_importance[name] = importance
                
                results[name] = {
                    'train_metrics': train_metrics,
                    'val_metrics': val_metrics,
                    'feature_importance': importance
                }
                
                logger.info(f"{name} - Train RMSE: {train_metrics.get('rmse', 'N/A'):.4f}, "
                           f"Val RMSE: {val_metrics.get('rmse', 'N/A'):.4f}")
                
            except Exception as e:
                logger.error(f"Error training {name}: {str(e)}")
                continue
        
        self.model_performance = results
        return results
    
    def _get_regression_models(self) -> Dict[str, Any]:
        """Get dictionary of regression models."""
        models = {
            'linear_regression': LinearRegression(),
            'ridge': Ridge(alpha=1.0),
            'lasso': Lasso(alpha=0.1),
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'gradient_boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'xgboost': xgb.XGBRegressor(n_estimators=100, random_state=42),
            'lightgbm': lgb.LGBMRegressor(n_estimators=100, random_state=42),
        }
        
        # Add SVM if dataset is not too large
        if hasattr(self, '_check_dataset_size') and self._check_dataset_size():
            models['svr_rbf'] = SVR(kernel='rbf')
            models['svr_linear'] = SVR(kernel='linear')
        
        return models
    
    def _get_classification_models(self) -> Dict[str, Any]:
        """Get dictionary of classification models."""
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import SVC
        
        models = {
            'logistic_regression': LogisticRegression(random_state=42),
            'random_forest_clf': RandomForestClassifier(n_estimators=100, random_state=42),
            'gradient_boosting_clf': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'xgboost_clf': xgb.XGBClassifier(n_estimators=100, random_state=42),
            'lightgbm_clf': lgb.LGBMClassifier(n_estimators=100, random_state=42),
        }
        
        return models
    
    def _regression_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate regression metrics."""
        return {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        }
    
    def _classification_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate classification metrics."""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1': f1_score(y_true, y_pred, average='weighted')
        }
    
    def _get_feature_importance(self, model: Any, feature_names: List[str]) -> Optional[Dict[str, float]]:
        """Extract feature importance from model."""
        if hasattr(model, 'feature_importances_'):
            return dict(zip(feature_names, model.feature_importances_))
        elif hasattr(model, 'coef_'):
            return dict(zip(feature_names, np.abs(model.coef_)))
        return None
    
    def train_lstm_model(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
                        sequence_length: int = 30, epochs: int = 100, batch_size: int = 32) -> Dict[str, Any]:
        """
        Train LSTM model for time series forecasting.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            sequence_length: Length of input sequences
            epochs: Number of training epochs
            batch_size: Batch size for training
            
        Returns:
            Training results and model
        """
        logger.info("Training LSTM model...")
        
        # Prepare sequences
        X_train_seq, y_train_seq = self._prepare_sequences(X_train, y_train, sequence_length)
        X_val_seq, y_val_seq = self._prepare_sequences(X_val, y_val, sequence_length) if X_val is not None else (None, None)
        
        # Build LSTM model
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(sequence_length, X_train.shape[1])),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        # Callbacks
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        
        # Train model
        history = model.fit(
            X_train_seq, y_train_seq,
            validation_data=(X_val_seq, y_val_seq) if X_val_seq is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=1
        )
        
        # Store model
        self.trained_models['lstm'] = model
        
        # Evaluate
        train_pred = model.predict(X_train_seq)
        val_pred = model.predict(X_val_seq) if X_val_seq is not None else train_pred
        
        train_metrics = self._regression_metrics(y_train_seq, train_pred.flatten())
        val_metrics = self._regression_metrics(y_val_seq, val_pred.flatten()) if y_val_seq is not None else train_metrics
        
        results = {
            'model': model,
            'history': history.history,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'sequence_length': sequence_length
        }
        
        logger.info(f"LSTM - Train RMSE: {train_metrics['rmse']:.4f}, Val RMSE: {val_metrics['rmse']:.4f}")
        
        return results
    
    def _prepare_sequences(self, X: pd.DataFrame, y: pd.Series, sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequences for LSTM training."""
        X_array = X.values
        y_array = y.values
        
        X_seq, y_seq = [], []
        
        for i in range(sequence_length, len(X_array)):
            X_seq.append(X_array[i-sequence_length:i])
            y_seq.append(y_array[i])
        
        return np.array(X_seq), np.array(y_seq)
    
    def predict(self, X: pd.DataFrame, model_name: Optional[str] = None) -> np.ndarray:
        """
        Make predictions using trained models.
        
        Args:
            X: Features for prediction
            model_name: Specific model to use, if None uses best model
            
        Returns:
            Predictions array
        """
        if model_name and model_name in self.trained_models:
            model = self.trained_models[model_name]
        else:
            # Use best performing model
            model_name = self.get_best_model()
            model = self.trained_models[model_name]
        
        if model_name == 'lstm':
            # Handle LSTM sequence preparation
            sequence_length = model.input_shape[1]
            X_seq, _ = self._prepare_sequences(X, pd.Series([0]*len(X)), sequence_length)
            return model.predict(X_seq).flatten()
        else:
            return model.predict(X)
    
    def get_best_model(self) -> str:
        """Get the name of the best performing model."""
        if not self.model_performance:
            raise ValueError("No models have been trained yet")
        
        # Find model with best validation RMSE (for regression)
        best_model = None
        best_score = float('inf')
        
        for name, results in self.model_performance.items():
            val_metrics = results.get('val_metrics', {})
            rmse = val_metrics.get('rmse', float('inf'))
            
            if rmse < best_score:
                best_score = rmse
                best_model = name
        
        return best_model
    
    def ensemble_predict(self, X: pd.DataFrame, weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """
        Make ensemble predictions from multiple models.
        
        Args:
            X: Features for prediction
            weights: Optional weights for each model
            
        Returns:
            Ensemble predictions
        """
        if not self.trained_models:
            raise ValueError("No models have been trained yet")
        
        predictions = {}
        
        for name, model in self.trained_models.items():
            try:
                if name == 'lstm':
                    sequence_length = model.input_shape[1]
                    X_seq, _ = self._prepare_sequences(X, pd.Series([0]*len(X)), sequence_length)
                    predictions[name] = model.predict(X_seq).flatten()
                else:
                    predictions[name] = model.predict(X)
            except Exception as e:
                logger.warning(f"Could not predict with {name}: {str(e)}")
                continue
        
        if not predictions:
            raise ValueError("No models could make predictions")
        
        # Calculate weighted average
        if weights:
            ensemble_pred = np.zeros(len(X))
            total_weight = 0
            
            for name, pred in predictions.items():
                weight = weights.get(name, 1.0)
                ensemble_pred += pred * weight
                total_weight += weight
            
            ensemble_pred /= total_weight
        else:
            # Simple average
            ensemble_pred = np.mean(list(predictions.values()), axis=0)
        
        return ensemble_pred
    
    def cross_validate(self, X: pd.DataFrame, y: pd.Series, cv_folds: int = 5) -> Dict[str, Dict[str, float]]:
        """
        Perform cross-validation on models.
        
        Args:
            X: Features
            y: Target
            cv_folds: Number of cross-validation folds
            
        Returns:
            Cross-validation results
        """
        logger.info(f"Performing {cv_folds}-fold cross-validation...")
        
        models = self._get_regression_models()
        cv_results = {}
        
        for name, model in models.items():
            try:
                # Perform cross-validation
                scores = cross_val_score(model, X, y, cv=cv_folds, scoring='neg_mean_squared_error')
                
                cv_results[name] = {
                    'mean_rmse': np.sqrt(-scores).mean(),
                    'std_rmse': np.sqrt(-scores).std(),
                    'scores': scores
                }
                
                logger.info(f"{name} - CV RMSE: {cv_results[name]['mean_rmse']:.4f} ± {cv_results[name]['std_rmse']:.4f}")
                
            except Exception as e:
                logger.error(f"Error in CV for {name}: {str(e)}")
                continue
        
        return cv_results
    
    def save_model(self, model_name: str, filepath: str):
        """Save a trained model to disk."""
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.trained_models[model_name]
        
        if model_name == 'lstm':
            model.save(filepath)
        else:
            joblib.dump(model, filepath)
        
        logger.info(f"Model {model_name} saved to {filepath}")
    
    def load_model(self, model_name: str, filepath: str):
        """Load a trained model from disk."""
        if model_name == 'lstm':
            self.trained_models[model_name] = tf.keras.models.load_model(filepath)
        else:
            self.trained_models[model_name] = joblib.load(filepath)
        
        logger.info(f"Model {model_name} loaded from {filepath}")
    
    def get_model_summary(self) -> Dict[str, Any]:
        """Get summary of all trained models and their performance."""
        if not self.model_performance:
            return {"message": "No models trained yet"}
        
        summary = {
            'total_models': len(self.trained_models),
            'best_model': self.get_best_model(),
            'model_performance': self.model_performance,
            'feature_importance': self.feature_importance
        }
        
        return summary
