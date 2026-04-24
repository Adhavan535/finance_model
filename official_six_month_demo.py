"""
Official Six-Month Prediction Analysis Demo
Demonstrates the complete system for analyzing recent 6 months and generating official predictions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')

def create_sample_data(months=6):
    """Create realistic sample data for recent 6 months."""
    print(f"Creating sample data for recent {months} months...")
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=months*30)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    n_days = len(dates)
    
    np.random.seed(42)
    initial_price = 100
    
    # Generate realistic price movements with official patterns
    trend = 0.0008
    volatility = 0.022
    returns = np.random.normal(trend, volatility, n_days)
    
    # Add official patterns
    for i in range(n_days):
        # Monthly pattern (end of month effect)
        if dates[i].day > 25:
            returns[i] += 0.003
        # Weekly pattern (Monday effect)
        if dates[i].dayofweek == 0:
            returns[i] -= 0.001
        # Quarterly pattern (official reporting)
        if dates[i].month % 3 == 0 and dates[i].day <= 5:
            returns[i] += 0.004
    
    prices = [initial_price]
    for ret in returns[1:]:
        prices.append(prices[-1] * (1 + ret))
    
    # Create DataFrame
    data = pd.DataFrame(index=dates)
    data['Close'] = prices
    data['Open'] = data['Close'].shift(1) * (1 + np.random.normal(0, 0.008, n_days))
    data['High'] = np.maximum(data['Open'], data['Close']) * (1 + np.abs(np.random.normal(0, 0.015, n_days)))
    data['Low'] = np.minimum(data['Open'], data['Close']) * (1 - np.abs(np.random.normal(0, 0.015, n_days)))
    data['Volume'] = np.random.lognormal(11, 0.8, n_days)
    
    data = data.ffill().dropna()
    print(f"Generated {len(data)} days of data from {data.index.min().date()} to {data.index.max().date()}")
    return data

def detect_official_patterns(data):
    """Detect official patterns in the data."""
    print("Detecting official patterns...")
    
    patterns = {}
    
    # Trend Analysis
    prices = data['Close']
    trend_slope = np.polyfit(range(len(prices)), prices, 1)[0]
    patterns['trend'] = {
        'direction': 'upward' if trend_slope > 0 else 'downward',
        'strength': abs(trend_slope),
        'official_trend': 'BULLISH' if trend_slope > 0.001 else 'BEARISH' if trend_slope < -0.001 else 'NEUTRAL'
    }
    
    # Volatility Analysis
    volatility = data['Close'].pct_change().rolling(20).std()
    current_vol = volatility.iloc[-1]
    avg_vol = volatility.mean()
    patterns['volatility'] = {
        'current': current_vol,
        'average': avg_vol,
        'official_status': 'HIGH' if current_vol > avg_vol * 1.2 else 'NORMAL'
    }
    
    # Technical Analysis
    # RSI
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    patterns['momentum'] = {
        'rsi': rsi.iloc[-1],
        'official_signal': 'OVERBOUGHT' if rsi.iloc[-1] > 70 else 'OVERSOLD' if rsi.iloc[-1] < 30 else 'NEUTRAL'
    }
    
    # Support/Resistance
    rolling_high = data['High'].rolling(20).max()
    rolling_low = data['Low'].rolling(20).min()
    current_price = data['Close'].iloc[-1]
    
    patterns['technical'] = {
        'support': rolling_low.iloc[-1],
        'resistance': rolling_high.iloc[-1],
        'official_position': 'OVERSOLD' if current_price < rolling_low.iloc[-1] * 1.05 else 'OVERBOUGHT' if current_price > rolling_high.iloc[-1] * 0.95 else 'NEUTRAL'
    }
    
    return patterns

def generate_predictions(data, days_ahead=30):
    """Generate official predictions."""
    print(f"Generating predictions for next {days_ahead} days...")
    
    # Simple statistical prediction
    recent_data = data.tail(30)
    prices = recent_data['Close']
    
    # Calculate trend
    trend_slope = np.polyfit(range(len(prices)), prices, 1)[0]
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
        predicted_change = daily_change + np.random.normal(0, daily_volatility * 0.5)  # Reduced randomness
        predicted_price = last_price * (1 + predicted_change)
        
        price_predictions.append(predicted_price)
        direction_predictions.append(1 if predicted_change > 0 else 0)
        
        last_price = predicted_price
    
    # Calculate confidence
    trend_strength = abs(trend_slope) / prices.std()
    confidence = min(0.95, max(0.5, trend_strength))
    
    predictions = {
        'dates': future_dates,
        'price_predictions': price_predictions,
        'direction_predictions': direction_predictions,
        'confidence': confidence,
        'confidence_level': 'HIGH' if confidence > 0.8 else 'MEDIUM' if confidence > 0.6 else 'LOW'
    }
    
    return predictions

def create_official_report(data, patterns, predictions):
    """Create official analysis report."""
    print("Creating official report...")
    
    # Generate recommendations
    recommendations = []
    
    # Trend-based
    if patterns['trend']['official_trend'] == 'BULLISH':
        recommendations.append("OFFICIAL BUY SIGNAL: Strong upward trend detected")
    elif patterns['trend']['official_trend'] == 'BEARISH':
        recommendations.append("OFFICIAL SELL SIGNAL: Downward trend detected")
    
    # Momentum-based
    if patterns['momentum']['official_signal'] == 'OVERSOLD':
        recommendations.append("OFFICIAL OPPORTUNITY: Oversold conditions - consider buying")
    elif patterns['momentum']['official_signal'] == 'OVERBOUGHT':
        recommendations.append("OFFICIAL CAUTION: Overbought conditions - consider taking profits")
    
    # Technical-based
    if patterns['technical']['official_position'] == 'OVERSOLD':
        recommendations.append("OFFICIAL SUPPORT: Price near support levels - watch for bounce")
    elif patterns['technical']['official_position'] == 'OVERBOUGHT':
        recommendations.append("OFFICIAL RESISTANCE: Price near resistance levels - watch for rejection")
    
    # Prediction-based
    up_days = sum(predictions['direction_predictions'])
    total_days = len(predictions['direction_predictions'])
    if up_days > total_days * 0.6:
        recommendations.append(f"OFFICIAL FORECAST: Bullish outlook ({up_days}/{total_days} days predicted up)")
    elif up_days < total_days * 0.4:
        recommendations.append(f"OFFICIAL FORECAST: Bearish outlook ({total_days-up_days}/{total_days} days predicted down)")
    
    report = {
        'analysis_period': {
            'start': data.index.min().date().isoformat(),
            'end': data.index.max().date().isoformat(),
            'days': len(data)
        },
        'official_patterns': patterns,
        'predictions': predictions,
        'recommendations': recommendations,
        'confidence_level': predictions['confidence_level']
    }
    
    return report

def visualize_analysis(data, patterns, predictions):
    """Create visualizations."""
    print("Creating visualizations...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Price chart with trend
    axes[0, 0].plot(data.index, data['Close'], label='Close Price', linewidth=2)
    
    # Add trend line
    trend_line = np.polyfit(range(len(data)), data['Close'], 1)
    trend_y = np.polyval(trend_line, range(len(data)))
    axes[0, 0].plot(data.index, trend_y, 'r--', label='Trend', linewidth=2)
    
    axes[0, 0].set_title(f'Official Analysis - {patterns["trend"]["official_trend"]} Trend')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Volume
    axes[0, 1].plot(data.index, data['Volume'], color='orange', label='Volume')
    axes[0, 1].set_title('Volume Analysis')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # RSI
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    axes[1, 0].plot(data.index, rsi, label='RSI', color='purple')
    axes[1, 0].axhline(y=70, color='red', linestyle='--', alpha=0.5, label='Overbought')
    axes[1, 0].axhline(y=30, color='green', linestyle='--', alpha=0.5, label='Oversold')
    axes[1, 0].set_title(f'RSI - {patterns["momentum"]["official_signal"]}')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Predictions
    pred_dates = predictions['dates']
    pred_prices = predictions['price_predictions']
    
    axes[1, 1].plot(data.index[-30:], data['Close'].iloc[-30:], label='Historical', linewidth=2)
    axes[1, 1].plot(pred_dates, pred_prices, label='Official Predictions', linewidth=2, color='red')
    axes[1, 1].set_title(f'Official 30-Day Predictions ({predictions["confidence_level"]} Confidence)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('official_six_month_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Visualization saved as 'official_six_month_analysis.png'")

def display_official_summary(report):
    """Display official summary."""
    print("\n" + "=" * 80)
    print("OFFICIAL SIX-MONTH PREDICTION ANALYSIS REPORT")
    print("=" * 80)
    
    period = report['analysis_period']
    print(f"ANALYSIS PERIOD: {period['start']} to {period['end']} ({period['days']} days)")
    
    patterns = report['official_patterns']
    print(f"\nOFFICIAL TREND: {patterns['trend']['official_trend']}")
    print(f"OFFICIAL MOMENTUM: {patterns['momentum']['official_signal']}")
    print(f"OFFICIAL TECHNICAL: {patterns['technical']['official_position']}")
    print(f"OFFICIAL VOLATILITY: {patterns['volatility']['official_status']}")
    
    print(f"\nOFFICIAL CONFIDENCE: {report['confidence_level']}")
    
    print("\nOFFICIAL RECOMMENDATIONS:")
    for i, rec in enumerate(report['recommendations'], 1):
        print(f"{i}. {rec}")
    
    # Prediction summary
    pred = report['predictions']
    up_days = sum(pred['direction_predictions'])
    total_days = len(pred['direction_predictions'])
    print(f"\nOFFICIAL FORECAST: {up_days}/{total_days} days predicted upward ({up_days/total_days:.1%})")
    
    print("\n" + "=" * 80)
    print("OFFICIAL ANALYSIS COMPLETE")
    print("=" * 80)

def main():
    """Main demonstration function."""
    print("=" * 80)
    print("OFFICIAL SIX-MONTH PREDICTION ANALYSIS DEMONSTRATION")
    print("=" * 80)
    
    # 1. Create data
    data = create_sample_data(months=6)
    
    # 2. Detect patterns
    patterns = detect_official_patterns(data)
    
    # 3. Generate predictions
    predictions = generate_predictions(data, days_ahead=30)
    
    # 4. Create report
    report = create_official_report(data, patterns, predictions)
    
    # 5. Visualize
    visualize_analysis(data, patterns, predictions)
    
    # 6. Display summary
    display_official_summary(report)
    
    # 7. Save report
    with open('official_six_month_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print("\nOfficial report saved to 'official_six_month_report.json'")
    
    return report

if __name__ == "__main__":
    report = main()
