"""
Six-Month Prediction Analysis System
Analyzes recent 6 months of financial data to identify official patterns and generate predictions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Add src to path for ML models
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from enhanced_models import EnhancedFinanceMLModel
from feature_engineer import FinancialFeatureEngineer
from evaluator import FinanceModelEvaluator
from visualizer import FinanceVisualizer

class SixMonthAnalysis:
    """
    Comprehensive 6-month financial data analysis system.
    Identifies official patterns, trends, and generates predictions.
    """
    
    def __init__(self):
        self.analysis_results = {}
        self.official_patterns = {}
        self.predictions = {}
        self.confidence_scores = {}
        
    def load_recent_data(self, data_source='sample', months=6):
        """
        Load recent 6 months of financial data.
        
        Args:
            data_source: 'sample', 'file', or 'kaggle'
            months: Number of recent months to analyze
            
        Returns:
            DataFrame with recent data
        """
        print(f"Loading recent {months} months of financial data...")
        
        if data_source == 'sample':
            # Generate sample data for recent 6 months
            end_date = datetime.now()
            start_date = end_date - timedelta(days=months*30)
            
            dates = pd.date_range(start=start_date, end=end_date, freq='D')
            n_days = len(dates)
            
            np.random.seed(42)
            initial_price = 100
            
            # Create realistic recent price movements
            trend = 0.0005  # Slight upward trend
            volatility = 0.025  # Recent market volatility
            
            returns = np.random.normal(trend, volatility, n_days)
            
            # Add some official patterns (e.g., monthly cycles)
            for i in range(n_days):
                # Monthly pattern (end of month effect)
                if dates[i].day > 25:
                    returns[i] += 0.002
                # Weekly pattern (Monday effect)
                if dates[i].dayofweek == 0:
                    returns[i] -= 0.001
                # Quarterly pattern
                if dates[i].month % 3 == 0 and dates[i].day <= 5:
                    returns[i] += 0.003
            
            prices = [initial_price]
            for ret in returns[1:]:
                prices.append(prices[-1] * (1 + ret))
            
            # Create comprehensive dataset
            data = pd.DataFrame(index=dates)
            data['Close'] = prices
            data['Open'] = data['Close'].shift(1) * (1 + np.random.normal(0, 0.008, n_days))
            data['High'] = np.maximum(data['Open'], data['Close']) * (1 + np.abs(np.random.normal(0, 0.015, n_days)))
            data['Low'] = np.minimum(data['Open'], data['Close']) * (1 - np.abs(np.random.normal(0, 0.015, n_days)))
            data['Volume'] = np.random.lognormal(11, 0.8, n_days)
            
            # Add fundamental data
            data['PE_Ratio'] = 18 + np.random.normal(0, 4, n_days)
            data['Market_Cap'] = data['Close'] * data['Volume'] * 1000
            data['Revenue'] = np.random.lognormal(8, 0.3, n_days)
            data['Debt_Ratio'] = np.random.uniform(0.2, 0.8, n_days)
            
            # Add market indicators
            data['Interest_Rate'] = 4.5 + np.random.normal(0, 0.2, n_days)
            data['Inflation'] = 2.8 + np.random.normal(0, 0.1, n_days)
            data['GDP_Growth'] = 2.1 + np.random.normal(0, 0.3, n_days)
            
            data = data.ffill().dropna()
            
        else:
            # Load from file or other source
            raise NotImplementedError("Other data sources not implemented yet")
        
        print(f"Loaded {len(data)} days of data from {data.index.min()} to {data.index.max()}")
        return data
    
    def detect_official_patterns(self, data):
        """
        Detect official patterns in the recent data.
        
        Args:
            data: DataFrame with financial data
            
        Returns:
            Dictionary with detected patterns
        """
        print("Detecting official patterns...")
        
        patterns = {}
        
        # 1. Trend Analysis
        prices = data['Close']
        trend_slope = np.polyfit(range(len(prices)), prices, 1)[0]
        patterns['trend'] = {
            'direction': 'upward' if trend_slope > 0 else 'downward',
            'strength': abs(trend_slope),
            'slope': trend_slope
        }
        
        # 2. Seasonality Patterns
        data['dayofweek'] = data.index.dayofweek
        data['dayofmonth'] = data.index.day
        data['month'] = data.index.month
        data['quarter'] = data.index.quarter
        
        # Day of week pattern
        dow_returns = data.groupby('dayofweek')['Close'].pct_change().mean()
        patterns['day_of_week'] = {
            'best_day': dow_returns.idxmax(),
            'worst_day': dow_returns.idxmin(),
            'returns': dow_returns.to_dict()
        }
        
        # Monthly pattern
        monthly_returns = data.groupby('month')['Close'].pct_change().mean()
        patterns['monthly'] = {
            'best_month': monthly_returns.idxmax(),
            'worst_month': monthly_returns.idxmin(),
            'returns': monthly_returns.to_dict()
        }
        
        # 3. Volatility Patterns
        volatility = data['Close'].pct_change().rolling(20).std()
        patterns['volatility'] = {
            'current_vol': volatility.iloc[-1],
            'avg_vol': volatility.mean(),
            'vol_trend': 'increasing' if volatility.iloc[-1] > volatility.mean() else 'decreasing',
            'high_vol_periods': (volatility > volatility.quantile(0.75)).sum()
        }
        
        # 4. Volume Patterns
        volume_ma = data['Volume'].rolling(20).mean()
        patterns['volume'] = {
            'current_volume': data['Volume'].iloc[-1],
            'avg_volume': volume_ma.iloc[-1],
            'volume_trend': 'increasing' if data['Volume'].iloc[-1] > volume_ma.iloc[-1] else 'decreasing'
        }
        
        # 5. Technical Patterns
        # Support and Resistance
        rolling_high = data['High'].rolling(20).max()
        rolling_low = data['Low'].rolling(20).min()
        current_price = data['Close'].iloc[-1]
        
        patterns['technical'] = {
            'support_level': rolling_low.iloc[-1],
            'resistance_level': rolling_high.iloc[-1],
            'price_position': (current_price - rolling_low.iloc[-1]) / (rolling_high.iloc[-1] - rolling_low.iloc[-1]),
            'near_support': current_price < rolling_low.iloc[-1] * 1.02,
            'near_resistance': current_price > rolling_high.iloc[-1] * 0.98
        }
        
        # 6. Momentum Patterns
        rsi = self.calculate_rsi(data['Close'])
        macd = self.calculate_macd(data['Close'])
        
        patterns['momentum'] = {
            'rsi': rsi.iloc[-1],
            'rsi_signal': 'overbought' if rsi.iloc[-1] > 70 else 'oversold' if rsi.iloc[-1] < 30 else 'neutral',
            'macd': macd.iloc[-1],
            'macd_signal': 'bullish' if macd.iloc[-1] > 0 else 'bearish'
        }
        
        # 7. Official Events Detection
        patterns['official_events'] = self.detect_official_events(data)
        
        self.official_patterns = patterns
        return patterns
    
    def calculate_rsi(self, prices, period=14):
        """Calculate RSI indicator."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def calculate_macd(self, prices, fast=12, slow=26, signal=9):
        """Calculate MACD indicator."""
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        macd = ema_fast - ema_slow
        return macd
    
    def detect_official_events(self, data):
        """Detect official market events and patterns."""
        events = []
        
        # Large price movements (potential news/events)
        returns = data['Close'].pct_change()
        large_moves = returns[abs(returns) > returns.std() * 2]
        
        for date, move in large_moves.items():
            events.append({
                'date': date,
                'type': 'large_move',
                'magnitude': move,
                'direction': 'up' if move > 0 else 'down'
            })
        
        # Volume spikes
        volume_ma = data['Volume'].rolling(20).mean()
        volume_spikes = data[data['Volume'] > volume_ma * 2]
        
        for date, row in volume_spikes.iterrows():
            events.append({
                'date': date,
                'type': 'volume_spike',
                'volume': row['Volume'],
                'avg_volume': volume_ma.loc[date]
            })
        
        # Pattern breaks
        ma_20 = data['Close'].rolling(20).mean()
        ma_50 = data['Close'].rolling(50).mean()
        
        # Golden cross/death cross
        if len(ma_20) > 1 and len(ma_50) > 1:
            recent_cross = (ma_20.iloc[-1] > ma_50.iloc[-1]) != (ma_20.iloc[-2] > ma_50.iloc[-2])
            if recent_cross:
                events.append({
                    'date': data.index[-1],
                    'type': 'ma_crossover',
                    'signal': 'golden_cross' if ma_20.iloc[-1] > ma_50.iloc[-1] else 'death_cross'
                })
        
        return events
    
    def generate_predictions(self, data, days_ahead=30):
        """
        Generate predictions using multiple models.
        
        Args:
            data: Historical data
            days_ahead: Number of days to predict ahead
            
        Returns:
            Dictionary with predictions and confidence scores
        """
        print(f"Generating predictions for next {days_ahead} days...")
        
        # Prepare data for ML
        feature_engineer = FinancialFeatureEngineer()
        
        # Define OHLCV columns
        ohlcv_columns = {
            'open': 'Open',
            'high': 'High',
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume'
        }
        
        # Engineer features
        data_featured = feature_engineer.engineer_features(
            data, ohlcv_columns=ohlcv_columns, period_type='daily'
        )
        
        # Create target (next day's close)
        data_featured['Target'] = data_featured['Close'].shift(-1)
        data_featured = data_featured.dropna()
        
        # Split features and target
        feature_cols = [col for col in data_featured.columns if col not in ['Target']]
        X = data_featured[feature_cols]
        y = data_featured['Target']
        
        # Create classification target (up/down)
        y_class = (y.diff() > 0).astype(int).fillna(0)
        
        # Time-based split (use last 20% for testing)
        split_point = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_point], X.iloc[split_point:]
        y_train, y_test = y.iloc[:split_point], y.iloc[split_point:]
        y_train_class, y_test_class = y_class.iloc[:split_point], y_class.iloc[split_point:]
        
        # Initialize enhanced ML model
        model = EnhancedFinanceMLModel()
        
        # Train classification models
        print("Training classification models...")
        classification_results = model.train_all_models(
            X_train, y_train_class, X_test, y_test_class, task_type='classification'
        )
        
        # Train regression models
        print("Training regression models...")
        regression_results = model.train_all_models(
            X_train, y_train, X_test, y_test, task_type='regression'
        )
        
        # Get best models
        best_clf = max(classification_results.items(), 
                      key=lambda x: x[1]['val_metrics'].get('accuracy', 0))
        best_reg = min(regression_results.items(), 
                      key=lambda x: x[1]['val_metrics'].get('rmse', float('inf')))
        
        print(f"Best classification model: {best_clf[0]}")
        print(f"Best regression model: {best_reg[0]}")
        
        # Generate future predictions
        future_predictions = self.generate_future_predictions(
            data_featured, model, best_clf[0], best_reg[0], days_ahead
        )
        
        # Calculate confidence scores
        confidence_scores = self.calculate_confidence_scores(
            classification_results, regression_results
        )
        
        self.predictions = future_predictions
        self.confidence_scores = confidence_scores
        
        return future_predictions, confidence_scores
    
    def generate_future_predictions(self, data, model, clf_name, reg_name, days_ahead):
        """Generate future predictions using trained models."""
        predictions = {}
        
        # Get the most recent data for prediction
        recent_data = data.iloc[-1:].copy()
        
        # Initialize prediction series
        future_dates = pd.date_range(
            start=data.index[-1] + timedelta(days=1),
            periods=days_ahead,
            freq='D'
        )
        
        price_predictions = []
        direction_predictions = []
        
        current_data = recent_data.copy()
        
        for i, future_date in enumerate(future_dates):
            try:
                # Prepare features for prediction
                feature_cols = [col for col in current_data.columns if col not in ['Target', 'Close']]
                X_current = current_data[feature_cols]
                
                # Direction prediction (classification)
                clf_model = model.trained_models[clf_name]
                direction_pred = clf_model.predict(X_current)[0]
                direction_proba = clf_model.predict_proba(X_current)[0]
                
                # Price prediction (regression)
                reg_model = model.trained_models[reg_name]
                price_pred = reg_model.predict(X_current)[0]
                
                price_predictions.append(price_pred)
                direction_predictions.append(direction_pred)
                
                # Update data for next iteration (simple approach)
                # In practice, this would be more sophisticated
                current_data['Close'].iloc[0] = price_pred
                current_data.index = [future_date]
                
            except Exception as e:
                print(f"Error predicting for {future_date}: {str(e)}")
                # Use last known values as fallback
                price_predictions.append(data['Close'].iloc[-1])
                direction_predictions.append(0)
        
        predictions = {
            'dates': future_dates,
            'price_predictions': price_predictions,
            'direction_predictions': direction_predictions,
            'best_clf_model': clf_name,
            'best_reg_model': reg_name
        }
        
        return predictions
    
    def calculate_confidence_scores(self, classification_results, regression_results):
        """Calculate confidence scores for predictions."""
        confidence = {}
        
        # Classification confidence
        clf_accuracies = [result['val_metrics'].get('accuracy', 0) 
                         for result in classification_results.values()]
        confidence['classification'] = {
            'mean_accuracy': np.mean(clf_accuracies),
            'max_accuracy': np.max(clf_accuracies),
            'accuracy_std': np.std(clf_accuracies),
            'model_count': len(clf_accuracies)
        }
        
        # Regression confidence
        reg_r2_scores = [result['val_metrics'].get('r2', 0) 
                        for result in regression_results.values()]
        confidence['regression'] = {
            'mean_r2': np.mean(reg_r2_scores),
            'max_r2': np.max(reg_r2_scores),
            'r2_std': np.std(reg_r2_scores),
            'model_count': len(reg_r2_scores)
        }
        
        # Overall confidence
        confidence['overall'] = {
            'high_confidence': (confidence['classification']['max_accuracy'] > 0.85 and 
                               confidence['regression']['max_r2'] > 0.85),
            'medium_confidence': (0.7 < confidence['classification']['max_accuracy'] <= 0.85 and 
                                 0.7 < confidence['regression']['max_r2'] <= 0.85),
            'confidence_level': 'High' if confidence['classification']['max_accuracy'] > 0.85 
                              else 'Medium' if confidence['classification']['max_accuracy'] > 0.7 
                              else 'Low'
        }
        
        return confidence
    
    def create_analysis_report(self, data):
        """Create comprehensive analysis report."""
        print("Generating comprehensive analysis report...")
        
        report = {
            'analysis_period': {
                'start_date': data.index.min(),
                'end_date': data.index.max(),
                'total_days': len(data),
                'analysis_type': '6-month prediction analysis'
            },
            'official_patterns': self.official_patterns,
            'predictions': self.predictions,
            'confidence_scores': self.confidence_scores,
            'key_insights': self.generate_key_insights(),
            'recommendations': self.generate_recommendations()
        }
        
        return report
    
    def generate_key_insights(self):
        """Generate key insights from analysis."""
        insights = []
        
        if self.official_patterns:
            patterns = self.official_patterns
            
            # Trend insight
            trend = patterns.get('trend', {})
            insights.append(f"Market shows {trend.get('direction', 'unknown')} trend with strength {trend.get('strength', 0):.4f}")
            
            # Volatility insight
            vol = patterns.get('volatility', {})
            insights.append(f"Current volatility is {vol.get('vol_trend', 'unknown')} compared to average")
            
            # Technical insight
            tech = patterns.get('technical', {})
            price_pos = tech.get('price_position', 0.5)
            insights.append(f"Price is at {price_pos*100:.1f}% of recent trading range")
            
            # Momentum insight
            mom = patterns.get('momentum', {})
            insights.append(f"RSI indicates {mom.get('rsi_signal', 'neutral')} conditions")
            
            # Official events
            events = patterns.get('official_events', [])
            if events:
                insights.append(f"Detected {len(events)} significant market events in analysis period")
        
        if self.confidence_scores:
            conf = self.confidence_scores.get('overall', {})
            insights.append(f"Prediction confidence: {conf.get('confidence_level', 'Unknown')}")
        
        return insights
    
    def generate_recommendations(self):
        """Generate actionable recommendations."""
        recommendations = []
        
        if self.official_patterns:
            patterns = self.official_patterns
            
            # Trend-based recommendation
            trend = patterns.get('trend', {})
            if trend.get('direction') == 'upward':
                recommendations.append("CONSIDER BUY: Upward trend detected with good momentum")
            elif trend.get('direction') == 'downward':
                recommendations.append("CAUTION ADVISED: Downward trend detected")
            
            # Volatility-based recommendation
            vol = patterns.get('volatility', {})
            if vol.get('vol_trend') == 'increasing':
                recommendations.append("RISK MANAGEMENT: Increasing volatility suggests careful position sizing")
            
            # Technical-based recommendation
            tech = patterns.get('technical', {})
            if tech.get('near_support'):
                recommendations.append("OPPORTUNITY: Price near support level - watch for bounce")
            elif tech.get('near_resistance'):
                recommendations.append("CAUTION: Price near resistance level - watch for rejection")
            
            # Momentum-based recommendation
            mom = patterns.get('momentum', {})
            if mom.get('rsi_signal') == 'oversold':
                recommendations.append("POTENTIAL BUY: RSI indicates oversold conditions")
            elif mom.get('rsi_signal') == 'overbought':
                recommendations.append("POTENTIAL SELL: RSI indicates overbought conditions")
        
        if self.predictions:
            pred = self.predictions
            future_directions = pred.get('direction_predictions', [])
            if future_directions:
                up_days = sum(future_directions)
                total_days = len(future_directions)
                if up_days > total_days * 0.6:
                    recommendations.append(f"BULLISH OUTLOOK: {up_days}/{total_days} predicted days are upward")
                elif up_days < total_days * 0.4:
                    recommendations.append(f"BEARISH OUTLOOK: {total_days-up_days}/{total_days} predicted days are downward")
                else:
                    recommendations.append("NEUTRAL OUTLOOK: Mixed directional predictions")
        
        return recommendations
    
    def visualize_analysis(self, data, save_path='six_month_analysis'):
        """Create comprehensive visualizations."""
        print("Creating analysis visualizations...")
        
        # Create output directory
        os.makedirs(save_path, exist_ok=True)
        
        # 1. Price chart with patterns
        fig, axes = plt.subplots(3, 2, figsize=(20, 15))
        
        # Price and trend
        axes[0, 0].plot(data.index, data['Close'], label='Close Price', linewidth=2)
        if self.official_patterns.get('trend'):
            trend_line = np.polyfit(range(len(data)), data['Close'], 1)
            trend_y = np.polyval(trend_line, range(len(data)))
            axes[0, 0].plot(data.index, trend_y, 'r--', label='Trend', linewidth=2)
        axes[0, 0].set_title('Price Trend Analysis')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Volume analysis
        axes[0, 1].plot(data.index, data['Volume'], color='orange', label='Volume')
        axes[0, 1].set_title('Volume Analysis')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Volatility
        volatility = data['Close'].pct_change().rolling(20).std()
        axes[1, 0].plot(data.index, volatility, label='20-day Volatility', color='red')
        axes[1, 0].axhline(y=volatility.mean(), color='black', linestyle='--', label='Average')
        axes[1, 0].set_title('Volatility Analysis')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Technical indicators
        rsi = self.calculate_rsi(data['Close'])
        axes[1, 1].plot(data.index, rsi, label='RSI', color='purple')
        axes[1, 1].axhline(y=70, color='red', linestyle='--', alpha=0.5, label='Overbought')
        axes[1, 1].axhline(y=30, color='green', linestyle='--', alpha=0.5, label='Oversold')
        axes[1, 1].set_title('RSI Analysis')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Day of week pattern
        if 'dayofweek' in data.columns:
            dow_returns = data.groupby('dayofweek')['Close'].pct_change().mean()
            axes[2, 0].bar(range(7), dow_returns.values)
            axes[2, 0].set_xticks(range(7))
            axes[2, 0].set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
            axes[2, 0].set_title('Day of Week Pattern')
            axes[2, 0].grid(True, alpha=0.3)
        
        # Monthly pattern
        if 'month' in data.columns:
            monthly_returns = data.groupby('month')['Close'].pct_change().mean()
            axes[2, 1].bar(range(1, 13), monthly_returns.values)
            axes[2, 1].set_xticks(range(1, 13))
            axes[2, 1].set_title('Monthly Pattern')
            axes[2, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{save_path}/pattern_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Predictions visualization
        if self.predictions:
            fig, axes = plt.subplots(2, 1, figsize=(15, 10))
            
            # Price predictions
            pred_dates = self.predictions['dates']
            pred_prices = self.predictions['price_predictions']
            
            axes[0].plot(data.index[-60:], data['Close'].iloc[-60:], label='Historical', linewidth=2)
            axes[0].plot(pred_dates, pred_prices, label='Predicted', linewidth=2, color='red')
            axes[0].set_title('Price Predictions - Next 30 Days')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Direction predictions
            pred_directions = self.predictions['direction_predictions']
            colors = ['green' if x == 1 else 'red' for x in pred_directions]
            axes[1].bar(pred_dates, pred_directions, color=colors, alpha=0.7)
            axes[1].set_title('Direction Predictions (Green=Up, Red=Down)')
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f'{save_path}/predictions.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        print(f"Visualizations saved to {save_path}/")
    
    def run_complete_analysis(self, data_source='sample'):
        """Run complete 6-month analysis pipeline."""
        print("=" * 60)
        print("SIX-MONTH PREDICTION ANALYSIS")
        print("=" * 60)
        
        # 1. Load data
        data = self.load_recent_data(data_source)
        
        # 2. Detect patterns
        patterns = self.detect_official_patterns(data)
        
        # 3. Generate predictions
        predictions, confidence = self.generate_predictions(data)
        
        # 4. Create report
        report = self.create_analysis_report(data)
        
        # 5. Visualize
        self.visualize_analysis(data)
        
        # 6. Display summary
        self.display_summary(report)
        
        return report
    
    def display_summary(self, report):
        """Display analysis summary."""
        print("\n" + "=" * 60)
        print("ANALYSIS SUMMARY")
        print("=" * 60)
        
        # Period info
        period = report['analysis_period']
        print(f"Analysis Period: {period['start_date']} to {period['end_date']}")
        print(f"Total Days: {period['total_days']}")
        
        # Key insights
        print("\nKEY INSIGHTS:")
        for i, insight in enumerate(report['key_insights'], 1):
            print(f"{i}. {insight}")
        
        # Recommendations
        print("\nRECOMMENDATIONS:")
        for i, rec in enumerate(report['recommendations'], 1):
            print(f"{i}. {rec}")
        
        # Confidence
        confidence = report['confidence_scores'].get('overall', {})
        print(f"\nPREDICTION CONFIDENCE: {confidence.get('confidence_level', 'Unknown')}")
        
        print("\n" + "=" * 60)

def main():
    """Main function to run the six-month analysis."""
    analyzer = SixMonthAnalysis()
    
    # Run complete analysis
    report = analyzer.run_complete_analysis(data_source='sample')
    
    # Save report
    import json
    with open('six_month_analysis_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print("\nReport saved to 'six_month_analysis_report.json'")
    print("Visualizations saved to 'six_month_analysis/' directory")
    
    return analyzer, report

if __name__ == "__main__":
    analyzer, report = main()
