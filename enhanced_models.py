"""
Enhanced ML models for financial predictions with comprehensive classification support.
Includes all major classification algorithms and advanced neural networks.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score, GridSearchCV
import xgboost as xgb
import lightgbm as lgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import joblib
import logging

logger = logging.getLogger(__name__)

class EnhancedFinanceMLModel:
    """
    Enhanced ML model framework with comprehensive classification and regression support.
    Includes all major algorithms and advanced neural networks.
    """
    
    def __init__(self):
        self.models = {}
        self.trained_models = {}
        self.feature_importance = {}
        self.model_performance = {}
        self.model_metadata = {}
        
    def get_all_classification_models(self) -> Dict[str, Any]:
        """Get all available classification models with optimized parameters."""
        models = {
            # Tree-based models
            'random_forest_clf': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'gradient_boosting_clf': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            ),
            'decision_tree_clf': DecisionTreeClassifier(
                max_depth=10,
                min_samples_split=5,
                random_state=42
            ),
            
            # Linear models
            'logistic_regression': LogisticRegression(
                random_state=42,
                max_iter=1000,
                multi_class='auto'
            ),
            
            # SVM models
            'svm_rbf': SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,
                random_state=42
            ),
            'svm_linear': SVC(
                kernel='linear',
                C=1.0,
                probability=True,
                random_state=42
            ),
            'svm_poly': SVC(
                kernel='poly',
                degree=3,
                C=1.0,
                probability=True,
                random_state=42
            ),
            
            # Nearest neighbors
            'knn_clf': KNeighborsClassifier(
                n_neighbors=5,
                weights='distance',
                algorithm='auto'
            ),
            
            # Naive Bayes
            'naive_bayes': GaussianNB(),
            
            # XGBoost
            'xgboost_clf': xgb.XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42,
                eval_metric='logloss'
            ),
            
            # LightGBM
            'lightgbm_clf': lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42,
                verbose=-1
            ),
        }
        
        return models
    
    def get_all_regression_models(self) -> Dict[str, Any]:
        """Get all available regression models with optimized parameters."""
        models = {
            # Linear models
            'linear_regression': LinearRegression(),
            'ridge': Ridge(alpha=1.0, random_state=42),
            'lasso': Lasso(alpha=0.1, random_state=42),
            
            # Tree-based models
            'random_forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            ),
            'decision_tree': DecisionTreeRegressor(
                max_depth=10,
                min_samples_split=5,
                random_state=42
            ),
            
            # SVM models
            'svr_rbf': SVR(kernel='rbf', C=1.0, gamma='scale'),
            'svr_linear': SVR(kernel='linear', C=1.0),
            'svr_poly': SVR(kernel='poly', degree=3, C=1.0),
            
            # KNN
            'knn_reg': KNeighborsRegressor(
                n_neighbors=5,
                weights='distance',
                algorithm='auto'
            ),
            
            # XGBoost
            'xgboost': xgb.XGBRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            ),
            
            # LightGBM
            'lightgbm': lgb.LGBMRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42,
                verbose=-1
            ),
        }
        
        return models
    
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series, 
                        X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
                        task_type: str = 'classification') -> Dict[str, Any]:
        """
        Train all available models and return comprehensive results.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            task_type: 'classification' or 'regression'
            
        Returns:
            Dictionary with all model results
        """
        logger.info(f"Training all {task_type} models...")
        
        if task_type == 'classification':
            models = self.get_all_classification_models()
            metrics_func = self._classification_metrics
        else:
            models = self.get_all_regression_models()
            metrics_func = self._regression_metrics
        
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
                
                # Get probabilities for classification
                if task_type == 'classification' and hasattr(model, 'predict_proba'):
                    train_proba = model.predict_proba(X_train)
                    val_proba = model.predict_proba(X_val) if X_val is not None else train_proba
                else:
                    train_proba = None
                    val_proba = None
                
                # Calculate metrics
                train_metrics = metrics_func(y_train, train_pred, train_proba)
                val_metrics = metrics_func(y_val, val_pred, val_proba) if y_val is not None else train_metrics
                
                # Feature importance (if available)
                importance = self._get_feature_importance(model, X_train.columns)
                if importance:
                    self.feature_importance[name] = importance
                
                # Cross-validation
                cv_scores = self._cross_validate(model, X_train, y_train, task_type)
                
                results[name] = {
                    'model': model,
                    'train_metrics': train_metrics,
                    'val_metrics': val_metrics,
                    'feature_importance': importance,
                    'cv_scores': cv_scores,
                    'model_type': task_type
                }
                
                logger.info(f"{name} - Val {'Accuracy' if task_type == 'classification' else 'RMSE'}: "
                           f"{val_metrics.get('accuracy', 'N/A') if task_type == 'classification' else val_metrics.get('rmse', 'N/A'):.4f}")
                
            except Exception as e:
                logger.error(f"Error training {name}: {str(e)}")
                continue
        
        self.model_performance = results
        return results
    
    def train_neural_networks(self, X_train: pd.DataFrame, y_train: pd.Series,
                             X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
                             task_type: str = 'classification', 
                             network_types: List[str] = ['lstm', 'cnn', 'dense']) -> Dict[str, Any]:
        """
        Train various neural network architectures.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            task_type: 'classification' or 'regression'
            network_types: List of network types to train
            
        Returns:
            Dictionary with neural network results
        """
        logger.info(f"Training neural networks for {task_type}...")
        
        results = {}
        
        for network_type in network_types:
            try:
                logger.info(f"Training {network_type} network...")
                
                if network_type == 'lstm':
                    result = self._train_lstm_network(X_train, y_train, X_val, y_val, task_type)
                elif network_type == 'cnn':
                    result = self._train_cnn_network(X_train, y_train, X_val, y_val, task_type)
                elif network_type == 'dense':
                    result = self._train_dense_network(X_train, y_train, X_val, y_val, task_type)
                else:
                    continue
                
                results[f'{network_type}_nn'] = result
                
            except Exception as e:
                logger.error(f"Error training {network_type}: {str(e)}")
                continue
        
        return results
    
    def _train_lstm_network(self, X_train: pd.DataFrame, y_train: pd.Series,
                           X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
                           task_type: str = 'classification', sequence_length: int = 30) -> Dict[str, Any]:
        """Train LSTM neural network."""
        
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
            Dense(1 if task_type == 'regression' else len(np.unique(y_train)), 
                  activation='linear' if task_type == 'regression' else 'softmax')
        ])
        
        # Compile model
        if task_type == 'classification':
            model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        else:
            model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
        ]
        
        # Train model
        history = model.fit(
            X_train_seq, y_train_seq,
            validation_data=(X_val_seq, y_val_seq) if X_val_seq is not None else None,
            epochs=50,
            batch_size=32,
            callbacks=callbacks,
            verbose=0
        )
        
        # Store model
        self.trained_models['lstm_nn'] = model
        
        # Evaluate
        train_pred = model.predict(X_train_seq)
        val_pred = model.predict(X_val_seq) if X_val_seq is not None else train_pred
        
        # Convert predictions
        if task_type == 'classification':
            train_pred_classes = np.argmax(train_pred, axis=1)
            val_pred_classes = np.argmax(val_pred, axis=1) if X_val_seq is not None else train_pred_classes
        else:
            train_pred_classes = train_pred.flatten()
            val_pred_classes = val_pred.flatten() if X_val_seq is not None else train_pred_classes
        
        # Calculate metrics
        if task_type == 'classification':
            train_metrics = self._classification_metrics(y_train_seq, train_pred_classes, train_pred)
            val_metrics = self._classification_metrics(y_val_seq, val_pred_classes, val_pred) if X_val_seq is not None else train_metrics
        else:
            train_metrics = self._regression_metrics(y_train_seq, train_pred_classes)
            val_metrics = self._regression_metrics(y_val_seq, val_pred_classes) if X_val_seq is not None else train_metrics
        
        return {
            'model': model,
            'history': history.history,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'sequence_length': sequence_length,
            'model_type': task_type
        }
    
    def _train_cnn_network(self, X_train: pd.DataFrame, y_train: pd.Series,
                           X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
                           task_type: str = 'classification') -> Dict[str, Any]:
        """Train CNN neural network."""
        
        # Reshape data for CNN (add channel dimension)
        X_train_reshaped = X_train.values.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_val_reshaped = X_val.values.reshape(X_val.shape[0], X_val.shape[1], 1) if X_val is not None else None
        
        # Build CNN model
        model = Sequential([
            Conv1D(64, 3, activation='relu', input_shape=(X_train.shape[1], 1)),
            MaxPooling1D(2),
            Conv1D(32, 3, activation='relu'),
            MaxPooling1D(2),
            Flatten(),
            Dense(50, activation='relu'),
            Dropout(0.3),
            Dense(1 if task_type == 'regression' else len(np.unique(y_train)), 
                  activation='linear' if task_type == 'regression' else 'softmax')
        ])
        
        # Compile model
        if task_type == 'classification':
            model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        else:
            model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        # Train model
        history = model.fit(
            X_train_reshaped, y_train,
            validation_data=(X_val_reshaped, y_val) if X_val_reshaped is not None else None,
            epochs=50,
            batch_size=32,
            verbose=0
        )
        
        # Store model
        self.trained_models['cnn_nn'] = model
        
        # Evaluate
        train_pred = model.predict(X_train_reshaped)
        val_pred = model.predict(X_val_reshaped) if X_val_reshaped is not None else train_pred
        
        # Convert predictions
        if task_type == 'classification':
            train_pred_classes = np.argmax(train_pred, axis=1)
            val_pred_classes = np.argmax(val_pred, axis=1) if X_val_reshaped is not None else train_pred_classes
        else:
            train_pred_classes = train_pred.flatten()
            val_pred_classes = val_pred.flatten() if X_val_reshaped is not None else train_pred_classes
        
        # Calculate metrics
        if task_type == 'classification':
            train_metrics = self._classification_metrics(y_train, train_pred_classes, train_pred)
            val_metrics = self._classification_metrics(y_val, val_pred_classes, val_pred) if X_val is not None else train_metrics
        else:
            train_metrics = self._regression_metrics(y_train, train_pred_classes)
            val_metrics = self._regression_metrics(y_val, val_pred_classes) if X_val is not None else train_metrics
        
        return {
            'model': model,
            'history': history.history,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'model_type': task_type
        }
    
    def _train_dense_network(self, X_train: pd.DataFrame, y_train: pd.Series,
                            X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
                            task_type: str = 'classification') -> Dict[str, Any]:
        """Train Dense neural network."""
        
        # Build Dense model
        model = Sequential([
            Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dense(1 if task_type == 'regression' else len(np.unique(y_train)), 
                  activation='linear' if task_type == 'regression' else 'softmax')
        ])
        
        # Compile model
        if task_type == 'classification':
            model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        else:
            model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        # Train model
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val) if X_val is not None else None,
            epochs=50,
            batch_size=32,
            verbose=0
        )
        
        # Store model
        self.trained_models['dense_nn'] = model
        
        # Evaluate
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val) if X_val is not None else train_pred
        
        # Convert predictions
        if task_type == 'classification':
            train_pred_classes = np.argmax(train_pred, axis=1)
            val_pred_classes = np.argmax(val_pred, axis=1) if X_val is not None else train_pred_classes
        else:
            train_pred_classes = train_pred.flatten()
            val_pred_classes = val_pred.flatten() if X_val is not None else train_pred_classes
        
        # Calculate metrics
        if task_type == 'classification':
            train_metrics = self._classification_metrics(y_train, train_pred_classes, train_pred)
            val_metrics = self._classification_metrics(y_val, val_pred_classes, val_pred) if X_val is not None else train_metrics
        else:
            train_metrics = self._regression_metrics(y_train, train_pred_classes)
            val_metrics = self._regression_metrics(y_val, val_pred_classes) if X_val is not None else train_metrics
        
        return {
            'model': model,
            'history': history.history,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'model_type': task_type
        }
    
    def _prepare_sequences(self, X: pd.DataFrame, y: pd.Series, sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequences for LSTM training."""
        X_array = X.values
        y_array = y.values
        
        X_seq, y_seq = [], []
        
        for i in range(sequence_length, len(X_array)):
            X_seq.append(X_array[i-sequence_length:i])
            y_seq.append(y_array[i])
        
        return np.array(X_seq), np.array(y_seq)
    
    def _classification_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                              y_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Calculate comprehensive classification metrics."""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        # Add per-class metrics if binary classification
        if len(np.unique(y_true)) == 2:
            metrics['precision_binary'] = precision_score(y_true, y_pred, zero_division=0)
            metrics['recall_binary'] = recall_score(y_true, y_pred, zero_division=0)
            metrics['f1_binary'] = f1_score(y_true, y_pred, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        return metrics
    
    def _regression_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive regression metrics."""
        return {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / np.where(y_true != 0, y_true, 1))) * 100
        }
    
    def _get_feature_importance(self, model: Any, feature_names: List[str]) -> Optional[Dict[str, float]]:
        """Extract feature importance from model."""
        if hasattr(model, 'feature_importances_'):
            return dict(zip(feature_names, model.feature_importances_))
        elif hasattr(model, 'coef_'):
            return dict(zip(feature_names, np.abs(model.coef_).flatten()))
        return None
    
    def _cross_validate(self, model: Any, X: pd.DataFrame, y: pd.Series, task_type: str) -> Dict[str, float]:
        """Perform cross-validation."""
        try:
            if task_type == 'classification':
                scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
            else:
                scores = cross_val_score(model, X, y, cv=5, scoring='neg_mean_squared_error')
                scores = np.sqrt(-scores)  # Convert to RMSE
            
            return {
                'cv_mean': scores.mean(),
                'cv_std': scores.std(),
                'cv_scores': scores.tolist()
            }
        except Exception as e:
            logger.warning(f"Cross-validation failed: {str(e)}")
            return {'cv_mean': 0, 'cv_std': 0, 'cv_scores': []}
    
    def hyperparameter_tuning(self, X_train: pd.DataFrame, y_train: pd.Series,
                            model_type: str, task_type: str = 'classification') -> Dict[str, Any]:
        """
        Perform hyperparameter tuning for a specific model.
        
        Args:
            X_train: Training features
            y_train: Training target
            model_type: Type of model to tune
            task_type: 'classification' or 'regression'
            
        Returns:
            Dictionary with tuning results
        """
        logger.info(f"Hyperparameter tuning for {model_type}...")
        
        # Define parameter grids
        param_grids = {
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10]
            },
            'xgboost': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 6, 9]
            },
            'svm': {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear', 'poly'],
                'gamma': ['scale', 'auto']
            }
        }
        
        if model_type not in param_grids:
            logger.warning(f"No parameter grid defined for {model_type}")
            return {}
        
        # Get base model
        if task_type == 'classification':
            models = self.get_all_classification_models()
        else:
            models = self.get_all_regression_models()
        
        base_model = models.get(model_type)
        if not base_model:
            logger.error(f"Model {model_type} not found")
            return {}
        
        # Perform grid search
        scoring = 'accuracy' if task_type == 'classification' else 'neg_mean_squared_error'
        
        grid_search = GridSearchCV(
            base_model,
            param_grids[model_type],
            cv=3,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        # Store best model
        self.trained_models[f'{model_type}_tuned'] = grid_search.best_estimator_
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_model': grid_search.best_estimator_,
            'cv_results': grid_search.cv_results_
        }
    
    def ensemble_predictions(self, X: pd.DataFrame, model_names: List[str], 
                           voting: str = 'soft') -> np.ndarray:
        """
        Create ensemble predictions from multiple models.
        
        Args:
            X: Features for prediction
            model_names: List of model names to include in ensemble
            voting: 'soft' (weighted probabilities) or 'hard' (majority vote)
            
        Returns:
            Ensemble predictions
        """
        predictions = []
        probabilities = []
        
        for model_name in model_names:
            if model_name in self.trained_models:
                model = self.trained_models[model_name]
                
                try:
                    pred = model.predict(X)
                    predictions.append(pred)
                    
                    if hasattr(model, 'predict_proba'):
                        prob = model.predict_proba(X)
                        probabilities.append(prob)
                        
                except Exception as e:
                    logger.warning(f"Error predicting with {model_name}: {str(e)}")
                    continue
        
        if not predictions:
            raise ValueError("No models could make predictions")
        
        if voting == 'hard':
            # Majority vote
            ensemble_pred = np.array(predictions).T
            final_pred = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=1, arr=ensemble_pred)
        else:
            # Weighted average of probabilities
            if probabilities:
                avg_proba = np.mean(probabilities, axis=0)
                final_pred = np.argmax(avg_proba, axis=1)
            else:
                # Average of predictions
                final_pred = np.mean(predictions, axis=0)
        
        return final_pred
    
    def get_model_summary(self) -> Dict[str, Any]:
        """Get comprehensive summary of all trained models."""
        if not self.model_performance:
            return {"message": "No models trained yet"}
        
        summary = {
            'total_models': len(self.trained_models),
            'classification_models': 0,
            'regression_models': 0,
            'neural_networks': 0,
            'model_performance': {},
            'best_models': {}
        }
        
        # Count model types
        for name, result in self.model_performance.items():
            model_type = result.get('model_type', 'unknown')
            if model_type == 'classification':
                summary['classification_models'] += 1
            elif model_type == 'regression':
                summary['regression_models'] += 1
            
            if 'nn' in name:
                summary['neural_networks'] += 1
            
            # Store performance
            summary['model_performance'][name] = result.get('val_metrics', {})
        
        # Find best models
        classification_results = {k: v for k, v in self.model_performance.items() 
                                if v.get('model_type') == 'classification'}
        regression_results = {k: v for k, v in self.model_performance.items() 
                             if v.get('model_type') == 'regression'}
        
        if classification_results:
            best_clf = max(classification_results.items(), 
                          key=lambda x: x[1]['val_metrics'].get('accuracy', 0))
            summary['best_models']['classification'] = best_clf[0]
        
        if regression_results:
            best_reg = min(regression_results.items(), 
                          key=lambda x: x[1]['val_metrics'].get('rmse', float('inf')))
            summary['best_models']['regression'] = best_reg[0]
        
        return summary
