"""
Simplified Six-Month Prediction Analysis System
Analyzes recent 6 months of data to identify official patterns and generate predictions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import json
warnings.filterwarnings('ignore')

class SimpleSixMonthAnalysis:
    """
    Simplified 6-month financial data analysis system.
    Identifies official patterns, trends, and generates predictions.
    """
    
    def __init__(self):
        self.analysis_results = {}
        self.official_patterns = {}
        self.predictions = {}
        self.confidence_scores = {}
        
    def load_recent_data(self, months=6):
        """Load recent 6 months of financial data."""
        print(f"Loading recent {months} months of financial data...")
        
        # Generate sample data for recent 6 months
        end_date = datetime.now()
        start_date = end_date - timedelta(days=months*30)
        
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        n_days = len(dates)
        
        np.random.seed(42)
        initial_price = 100
        
        # Create realistic recent price movements with official patterns
        trend = 0.0008  # Slight upward trend
        volatility = 0.022  # Recent market volatility
        
        returns = np.random.normal(trend, volatility, n_days)
        
        # Add official patterns
        for i in range(n_days):
            # Monthly pattern (end of month effect)
            if dates[i].day > 25:
                returns[i] += 0.003
            # Weekly pattern (Monday effect)
            if dates[i].dayofweek == 0:
                returns[i] -= 0.001
            # Quarterly pattern (official reporting periods)
            if dates[i].month % 3 == 0 and dates[i].day <= 5:
                returns[i] += 0.004
            # Pre-holiday effect
            if dates[i].dayofweek == 4 and dates[i].day > 20:  # Fridays near month-end
                returns[i] += 0.002
        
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
        
        print(f"Loaded {len(data)} days of data from {data.index.min().date()} to {data.index.max().date()}")
        return data
    
    def detect_official_patterns(self, data):
        """Detect official patterns in the recent data."""
        print("Detecting official patterns...")
        
        patterns = {}
        
        # 1. Trend Analysis
        prices = data['Close']
        trend_slope = np.polyfit(range(len(prices)), prices, 1)[0]
        patterns['trend'] = {
            'direction': 'upward' if trend_slope > 0 else 'downward',
            'strength': abs(trend_slope),
            'slope': trend_slope,
            'official_trend': 'BULLISH' if trend_slope > 0.001 else 'BEARISH' if trend_slope < -0.001 else 'NEUTRAL'
        }
        
        # 2. Seasonality Patterns
        data['dayofweek'] = data.index.dayofweek
        data['dayofmonth'] = data.index.day
        data['month'] = data.index.month
        data['quarter'] = data.index.quarter
        
        # Day of week pattern
        dow_returns = data.groupby('dayofweek')['Close'].pct_change().mean()
        dow_returns = pd.Series(dow_returns)
        patterns['day_of_week'] = {
            'best_day': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'][dow_returns.idxmax()],
            'worst_day': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'][dow_returns.idxmin()],
            'official_pattern': 'WEEKEND_EFFECT' if dow_returns.idxmin() >= 4 else 'WEEKDAY_EFFECT',
            'returns': dow_returns.to_dict()
        }
        
        # Monthly pattern
        monthly_returns = data.groupby('month')['Close'].pct_change().mean()
        monthly_returns = pd.Series(monthly_returns)
        patterns['monthly'] = {
            'best_month': monthly_returns.idxmax(),
            'worst_month': monthly_returns.idxmin(),
            'official_pattern': 'MONTHLY_SEASONALITY',
            'returns': monthly_returns.to_dict()
        }
        
        # 3. Volatility Patterns
        volatility = data['Close'].pct_change().rolling(20).std()
        patterns['volatility'] = {
            'current_vol': volatility.iloc[-1],
            'avg_vol': volatility.mean(),
            'vol_trend': 'INCREASING' if volatility.iloc[-1] > volatility.mean() else 'DECREASING',
            'high_vol_periods': (volatility > volatility.quantile(0.75)).sum(),
            'official_volatility': 'HIGH' if volatility.iloc[-1] > volatility.quantile(0.75) else 'NORMAL'
        }
        
        # 4. Volume Patterns
        volume_ma = data['Volume'].rolling(20).mean()
        patterns['volume'] = {
            'current_volume': data['Volume'].iloc[-1],
            'avg_volume': volume_ma.iloc[-1],
            'volume_trend': 'INCREASING' if data['Volume'].iloc[-1] > volume_ma.iloc[-1] else 'DECREASING',
            'official_volume_signal': 'ACCUMULATION' if data['Volume'].iloc[-1] > volume_ma.iloc[-1] * 1.2 else 'NORMAL'
        }
        
        # 5. Technical Patterns
        rolling_high = data['High'].rolling(20).max()
        rolling_low = data['Low'].rolling(20).min()
        current_price = data['Close'].iloc[-1]
        
        patterns['technical'] = {
            'support_level': rolling_low.iloc[-1],
            'resistance_level': rolling_high.iloc[-1],
            'price_position': (current_price - rolling_low.iloc[-1]) / (rolling_high.iloc[-1] - rolling_low.iloc[-1]),
            'near_support': current_price < rolling_low.iloc[-1] * 1.02,
            'near_resistance': current_price > rolling_high.iloc[-1] * 0.98,
            'official_position': 'OVERSOLD' if current_price < rolling_low.iloc[-1] * 1.05 else 'OVERBOUGHT' if current_price > rolling_high.iloc[-1] * 0.95 else 'NEUTRAL'
        }
        
        # 6. Momentum Patterns
        rsi = self.calculate_rsi(data['Close'])
        macd = self.calculate_macd(data['Close'])
        
        patterns['momentum'] = {
            'rsi': rsi.iloc[-1],
            'rsi_signal': 'OVERBOUGHT' if rsi.iloc[-1] > 70 else 'OVERSOLD' if rsi.iloc[-1] < 30 else 'NEUTRAL',
            'macd': macd.iloc[-1],
            'macd_signal': 'BULLISH' if macd.iloc[-1] > 0 else 'BEARISH',
            'official_momentum': 'STRONG_BULL' if rsi.iloc[-1] > 50 and macd.iloc[-1] > 0 else 'STRONG_BEAR' if rsi.iloc[-1] < 50 and macd.iloc[-1] < 0 else 'NEUTRAL'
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
            event_type = 'OFFICIAL_NEWS_POSITIVE' if move > 0 else 'OFFICIAL_NEWS_NEGATIVE'
            events.append({
                'date': date,
                'type': event_type,
                'magnitude': move,
                'direction': 'UP' if move > 0 else 'DOWN'
            })
        
        # Volume spikes (official announcements)
        volume_ma = data['Volume'].rolling(20).mean()
        volume_spikes = data[data['Volume'] > volume_ma * 2]
        
        for date, row in volume_spikes.iterrows():
            events.append({
                'date': date,
                'type': 'OFFICIAL_ANNOUNCEMENT',
                'volume': row['Volume'],
                'avg_volume': volume_ma.loc[date]
            })
        
        # Pattern breaks (official policy changes)
        ma_20 = data['Close'].rolling(20).mean()
        ma_50 = data['Close'].rolling(50).mean()
        
        if len(ma_20) > 1 and len(ma_50) > 1:
            recent_cross = (ma_20.iloc[-1] > ma_50.iloc[-1]) != (ma_20.iloc[-2] > ma_50.iloc[-2])
            if recent_cross:
                cross_type = 'OFFICIAL_GOLDEN_CROSS' if ma_20.iloc[-1] > ma_50.iloc[-1] else 'OFFICIAL_DEATH_CROSS'
                events.append({
                    'date': data.index[-1],
                    'type': cross_type,
                    'signal': 'BULLISH' if ma_20.iloc[-1] > ma_50.iloc[-1] else 'BEARISH'
                })
        
        return events
    
    def generate_simple_predictions(self, data, days_ahead=30):
        """Generate simplified predictions using statistical methods."""
        print(f"Generating predictions for next {days_ahead} days...")
        
        # Simple statistical predictions
        predictions = {}
        
        # Get recent data
        recent_data = data.tail(30)  # Last 30 days
        
        # Calculate trend
        prices = recent_data['Close']
        trend_slope = np.polyfit(range(len(prices)), prices, 1)[0]
        
        # Calculate average daily change
        daily_change = prices.pct_change().mean()
        daily_volatility = prices.pct_change().std()
        
        # Generate future dates
        future_dates = pd.date_range(
            start=data.index[-1] + timedelta(days=1),
            periods=days_ahead,
            freq='D'
        )
        
        # Generate predictions
        last_price = data['Close'].iloc[-1]
        price_predictions = []
        direction_predictions = []
        
        for i in range(days_ahead):
            # Add trend and random component
            predicted_change = daily_change + np.random.normal(0, daily_volatility)
            predicted_price = last_price * (1 + predicted_change)
            
            price_predictions.append(predicted_price)
            direction_predictions.append(1 if predicted_change > 0 else 0)
            
            last_price = predicted_price
        
        # Calculate confidence scores
        trend_strength = abs(trend_slope) / prices.std()
        prediction_confidence = min(0.95, max(0.5, trend_strength))
        
        predictions = {
            'dates': future_dates,
            'price_predictions': price_predictions,
            'direction_predictions': direction_predictions,
            'method': 'STATISTICAL_TREND_ANALYSIS',
            'trend_slope': trend_slope,
            'daily_change': daily_change,
            'daily_volatility': daily_volatility
        }
        
        confidence = {
            'prediction_confidence': prediction_confidence,
            'confidence_level': 'HIGH' if prediction_confidence > 0.8 else 'MEDIUM' if prediction_confidence > 0.6 else 'LOW',
            'trend_reliability': 'STRONG' if trend_strength > 0.5 else 'MODERATE' if trend_strength > 0.2 else 'WEAK'
        }
        
        self.predictions = predictions
        self.confidence_scores = confidence
        
        return predictions, confidence
    
    def create_official_report(self, data):
        """Create comprehensive official analysis report."""
        print("Generating official analysis report...")
        
        report = {
            'report_metadata': {
                'report_type': 'SIX_MONTH_OFFICIAL_PREDICTION_ANALYSIS',
                'generated_date': datetime.now().isoformat(),
                'analysis_period': {
                    'start_date': data.index.min().date().isoformat(),
                    'end_date': data.index.max().date().isoformat(),
                    'total_days': len(data)
                }
            },
            'official_findings': {
                'market_trend': self.official_patterns.get('trend', {}),
                'seasonal_patterns': {
                    'day_of_week': self.official_patterns.get('day_of_week', {}),
                    'monthly': self.official_patterns.get('monthly', {})
                },
                'technical_analysis': {
                    'momentum': self.official_patterns.get('momentum', {}),
                    'technical_levels': self.official_patterns.get('technical', {}),
                    'volatility': self.official_patterns.get('volatility', {}),
                    'volume': self.official_patterns.get('volume', {})
                },
                'official_events': self.official_patterns.get('official_events', [])
            },
            'predictions': self.predictions,
            'confidence_assessment': self.confidence_scores,
            'official_recommendations': self.generate_official_recommendations(),
            'key_insights': self.generate_key_insights(),
            'risk_assessment': self.assess_risks()
        }
        
        return report
    
    def generate_official_recommendations(self):
        """Generate official recommendations."""
        recommendations = []
        
        if self.official_patterns:
            patterns = self.official_patterns
            
            # Trend-based recommendation
            trend = patterns.get('trend', {})
            official_trend = trend.get('official_trend', 'NEUTRAL')
            if official_trend == 'BULLISH':
                recommendations.append({
                    'type': 'OFFICIAL_BUY_SIGNAL',
                    'reasoning': f"Strong upward trend detected (slope: {trend.get('slope', 0):.6f})",
                    'confidence': 'HIGH',
                    'action': 'CONSIDER_LONG_POSITIONS'
                })
            elif official_trend == 'BEARISH':
                recommendations.append({
                    'type': 'OFFICIAL_SELL_SIGNAL',
                    'reasoning': f"Downward trend detected (slope: {trend.get('slope', 0):.6f})",
                    'confidence': 'HIGH',
                    'action': 'CONSIDER_SHORT_POSITIONS_OR_CASH'
                })
            
            # Momentum-based recommendation
            momentum = patterns.get('momentum', {})
            official_momentum = momentum.get('official_momentum', 'NEUTRAL')
            if official_momentum == 'STRONG_BULL':
                recommendations.append({
                    'type': 'OFFICIAL_MOMENTUM_BUY',
                    'reasoning': f"Strong bullish momentum (RSI: {momentum.get('rsi', 0):.1f}, MACD positive)",
                    'confidence': 'MEDIUM',
                    'action': 'MOMENTUM_TRADING_STRATEGY'
                })
            elif official_momentum == 'STRONG_BEAR':
                recommendations.append({
                    'type': 'OFFICIAL_MOMENTUM_SELL',
                    'reasoning': f"Strong bearish momentum (RSI: {momentum.get('rsi', 0):.1f}, MACD negative)",
                    'confidence': 'MEDIUM',
                    'action': 'PROTECTIVE_POSITIONS'
                })
            
            # Technical-based recommendation
            technical = patterns.get('technical', {})
            official_position = technical.get('official_position', 'NEUTRAL')
            if official_position == 'OVERSOLD':
                recommendations.append({
                    'type': 'OFFICIAL_SUPPORT_LEVEL',
                    'reasoning': f"Price near oversold levels (support: {technical.get('support_level', 0):.2f})",
                    'confidence': 'HIGH',
                    'action': 'WATCH_FOR_BOUNCE_OPPORTUNITY'
                })
            elif official_position == 'OVERBOUGHT':
                recommendations.append({
                    'type': 'OFFICIAL_RESISTANCE_LEVEL',
                    'reasoning': f"Price near overbought levels (resistance: {technical.get('resistance_level', 0):.2f})",
                    'confidence': 'HIGH',
                    'action': 'CONSIDER_TAKING_PROFITS'
                })
        
        # Prediction-based recommendations
        if self.predictions:
            pred = self.predictions
            future_directions = pred.get('direction_predictions', [])
            if future_directions:
                up_days = sum(future_directions)
                total_days = len(future_directions)
                up_percentage = up_days / total_days
                
                if up_percentage > 0.6:
                    recommendations.append({
                        'type': 'OFFICIAL_PREDICTION_BULLISH',
                        'reasoning': f"Predictions show {up_percentage:.1%} upward movement over next {total_days} days",
                        'confidence': self.confidence_scores.get('confidence_level', 'MEDIUM'),
                        'action': 'BULLISH_POSITIONING_RECOMMENDED'
                    })
                elif up_percentage < 0.4:
                    recommendations.append({
                        'type': 'OFFICIAL_PREDICTION_BEARISH',
                        'reasoning': f"Predictions show {(1-up_percentage):.1%} downward movement over next {total_days} days",
                        'confidence': self.confidence_scores.get('confidence_level', 'MEDIUM'),
                        'action': 'BEARISH_POSITIONING_RECOMMENDED'
                    })
        
        return recommendations
    
    def generate_key_insights(self):
        """Generate key insights from analysis."""
        insights = []
        
        if self.official_patterns:
            patterns = self.official_patterns
            
            # Trend insight
            trend = patterns.get('trend', {})
            official_trend = trend.get('official_trend', 'NEUTRAL')
            insights.append(f"OFFICIAL TREND ANALYSIS: Market shows {official_trend} pattern with strength {trend.get('strength', 0):.4f}")
            
            # Volatility insight
            vol = patterns.get('volatility', {})
            official_vol = vol.get('official_volatility', 'NORMAL')
            insights.append(f"OFFICIAL VOLATILITY ASSESSMENT: Current volatility is {official_vol} ({vol.get('vol_trend', 'unknown')})")
            
            # Technical insight
            tech = patterns.get('technical', {})
            official_position = tech.get('official_position', 'NEUTRAL')
            insights.append(f"OFFICIAL TECHNICAL POSITION: Price is in {official_position} territory")
            
            # Momentum insight
            mom = patterns.get('momentum', {})
            official_momentum = mom.get('official_momentum', 'NEUTRAL')
            insights.append(f"OFFICIAL MOMENTUM SIGNAL: {official_momentum} momentum detected")
            
            # Official events
            events = patterns.get('official_events', [])
            if events:
                event_types = [event['type'] for event in events]
                insights.append(f"OFFICIAL EVENTS DETECTED: {len(events)} significant events including {', '.join(set(event_types))}")
        
        if self.confidence_scores:
            conf = self.confidence_scores
            insights.append(f"OFFICIAL CONFIDENCE LEVEL: {conf.get('confidence_level', 'Unknown')} prediction confidence")
        
        return insights
    
    def assess_risks(self):
        """Assess risks based on analysis."""
        risks = []
        
        if self.official_patterns:
            patterns = self.official_patterns
            
            # Volatility risk
            vol = patterns.get('volatility', {})
            if vol.get('official_volatility') == 'HIGH':
                risks.append({
                    'type': 'VOLATILITY_RISK',
                    'level': 'HIGH',
                    'description': 'High volatility detected - increased market risk'
                })
            
            # Trend risk
            trend = patterns.get('trend', {})
            if trend.get('official_trend') == 'BEARISH':
                risks.append({
                    'type': 'TREND_RISK',
                    'level': 'MEDIUM',
                    'description': 'Bearish trend detected - potential downside risk'
                })
            
            # Technical risk
            tech = patterns.get('technical', {})
            if tech.get('official_position') == 'OVERBOUGHT':
                risks.append({
                    'type': 'TECHNICAL_RISK',
                    'level': 'MEDIUM',
                    'description': 'Price in overbought territory - correction risk'
                })
        
        # Prediction risk
        if self.confidence_scores:
            conf = self.confidence_scores
            if conf.get('confidence_level') == 'LOW':
                risks.append({
                    'type': 'PREDICTION_RISK',
                    'level': 'HIGH',
                    'description': 'Low prediction confidence - higher uncertainty'
                })
        
        return risks
    
    def visualize_analysis(self, data, save_path='six_month_analysis'):
        """Create comprehensive visualizations."""
        print("Creating analysis visualizations...")
        
        # Create output directory
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # 1. Price chart with official patterns
        fig, axes = plt.subplots(3, 2, figsize=(20, 15))
        
        # Price and trend
        axes[0, 0].plot(data.index, data['Close'], label='Close Price', linewidth=2)
        if self.official_patterns.get('trend'):
            trend_line = np.polyfit(range(len(data)), data['Close'], 1)
            trend_y = np.polyval(trend_line, range(len(data)))
            axes[0, 0].plot(data.index, trend_y, 'r--', label='Official Trend', linewidth=2)
        axes[0, 0].set_title('Official Price Trend Analysis')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Volume analysis
        axes[0, 1].plot(data.index, data['Volume'], color='orange', label='Volume')
        axes[0, 1].set_title('Official Volume Analysis')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Volatility
        volatility = data['Close'].pct_change().rolling(20).std()
        axes[1, 0].plot(data.index, volatility, label='20-day Volatility', color='red')
        axes[1, 0].axhline(y=volatility.mean(), color='black', linestyle='--', label='Average')
        axes[1, 0].set_title('Official Volatility Analysis')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Technical indicators
        rsi = self.calculate_rsi(data['Close'])
        axes[1, 1].plot(data.index, rsi, label='RSI', color='purple')
        axes[1, 1].axhline(y=70, color='red', linestyle='--', alpha=0.5, label='Overbought')
        axes[1, 1].axhline(y=30, color='green', linestyle='--', alpha=0.5, label='Oversold')
        axes[1, 1].set_title('Official RSI Analysis')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Day of week pattern
        if 'dayofweek' in data.columns:
            dow_returns = data.groupby('dayofweek')['Close'].pct_change().mean()
            axes[2, 0].bar(range(7), dow_returns.values)
            axes[2, 0].set_xticks(range(7))
            axes[2, 0].set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
            axes[2, 0].set_title('Official Day of Week Pattern')
            axes[2, 0].grid(True, alpha=0.3)
        
        # Monthly pattern
        if 'month' in data.columns:
            monthly_returns = data.groupby('month')['Close'].pct_change().mean()
            axes[2, 1].bar(range(1, 13), monthly_returns.values)
            axes[2, 1].set_xticks(range(1, 13))
            axes[2, 1].set_title('Official Monthly Pattern')
            axes[2, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{save_path}/official_pattern_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Predictions visualization
        if self.predictions:
            fig, axes = plt.subplots(2, 1, figsize=(15, 10))
            
            # Price predictions
            pred_dates = self.predictions['dates']
            pred_prices = self.predictions['price_predictions']
            
            axes[0].plot(data.index[-60:], data['Close'].iloc[-60:], label='Historical', linewidth=2)
            axes[0].plot(pred_dates, pred_prices, label='Official Predictions', linewidth=2, color='red')
            axes[0].set_title('Official Price Predictions - Next 30 Days')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Direction predictions
            pred_directions = self.predictions['direction_predictions']
            colors = ['green' if x == 1 else 'red' for x in pred_directions]
            axes[1].bar(pred_dates, pred_directions, color=colors, alpha=0.7)
            axes[1].set_title('Official Direction Predictions (Green=Up, Red=Down)')
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f'{save_path}/official_predictions.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        print(f"Official visualizations saved to {save_path}/")
    
    def display_official_summary(self, report):
        """Display official analysis summary."""
        print("\n" + "=" * 80)
        print("OFFICIAL SIX-MONTH PREDICTION ANALYSIS REPORT")
        print("=" * 80)
        
        # Period info
        period = report['report_metadata']['analysis_period']
        print(f"OFFICIAL ANALYSIS PERIOD: {period['start_date']} to {period['end_date']}")
        print(f"TOTAL DAYS ANALYZED: {period['total_days']}")
        
        # Official findings
        findings = report['official_findings']
        print(f"\nOFFICIAL MARKET TREND: {findings['market_trend'].get('official_trend', 'Unknown')}")
        print(f"OFFICIAL MOMENTUM: {findings['technical_analysis'].get('momentum', {}).get('official_momentum', 'Unknown')}")
        print(f"OFFICIAL TECHNICAL POSITION: {findings['technical_analysis'].get('technical_levels', {}).get('official_position', 'Unknown')}")
        print(f"OFFICIAL VOLATILITY: {findings['technical_analysis'].get('volatility', {}).get('official_volatility', 'Unknown')}")
        
        # Key insights
        print("\nOFFICIAL KEY INSIGHTS:")
        for i, insight in enumerate(report['key_insights'], 1):
            print(f"{i}. {insight}")
        
        # Official recommendations
        print("\nOFFICIAL RECOMMENDATIONS:")
        for i, rec in enumerate(report['official_recommendations'], 1):
            print(f"{i}. {rec['type']}: {rec['action']}")
            print(f"   Reasoning: {rec['reasoning']}")
            print(f"   Confidence: {rec['confidence']}")
        
        # Risk assessment
        risks = report['risk_assessment']
        if risks:
            print("\nOFFICIAL RISK ASSESSMENT:")
            for i, risk in enumerate(risks, 1):
                print(f"{i}. {risk['type']} ({risk['level']}): {risk['description']}")
        
        # Confidence
        confidence = report['confidence_assessment']
        print(f"\nOFFICIAL PREDICTION CONFIDENCE: {confidence.get('confidence_level', 'Unknown')}")
        print(f"TREND RELIABILITY: {confidence.get('trend_reliability', 'Unknown')}")
        
        print("\n" + "=" * 80)
        print("OFFICIAL ANALYSIS COMPLETE")
        print("=" * 80)
    
    def run_complete_analysis(self):
        """Run complete official 6-month analysis pipeline."""
        print("=" * 80)
        print("OFFICIAL SIX-MONTH PREDICTION ANALYSIS")
        print("=" * 80)
        
        # 1. Load data
        data = self.load_recent_data()
        
        # 2. Detect official patterns
        patterns = self.detect_official_patterns(data)
        
        # 3. Generate predictions
        predictions, confidence = self.generate_simple_predictions(data)
        
        # 4. Create official report
        report = self.create_official_report(data)
        
        # 5. Visualize
        self.visualize_analysis(data)
        
        # 6. Display summary
        self.display_official_summary(report)
        
        # 7. Save report
        with open('official_six_month_analysis_report.json', 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print("\nOfficial report saved to 'official_six_month_analysis_report.json'")
        print("Official visualizations saved to 'six_month_analysis/' directory")
        
        return report

def main():
    """Main function to run the official six-month analysis."""
    analyzer = SimpleSixMonthAnalysis()
    
    # Run complete official analysis
    report = analyzer.run_complete_analysis()
    
    return analyzer, report

if __name__ == "__main__":
    analyzer, report = main()
