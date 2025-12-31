# Mean Reversion Trading Strategy: Axis Bank Futures

## Overview

This project implements a statistically-grounded mean reversion trading strategy on Axis Bank futures paired with Nifty Bank Index. The strategy exploits temporary deviations from the long-run equilibrium relationship between these two securities.

## Strategy Summary

| Metric | Target | Description |
|--------|--------|-------------|
| Sharpe Ratio | >= 1.3 | Risk-adjusted returns |
| Max Drawdown | <= 15% | Peak-to-trough decline |
| Calmar Ratio | >= 0.8 | Return/drawdown ratio |
| Total Trades | >= 500 | Statistical significance |
| Win Rate | >= 50% | Percentage of profitable trades |
| Max Trade Contribution | <= 25% | Single trade profit cap |

## Project Structure

```
/strategy/
├── data/                          # Data storage
│   └── [data files generated at runtime]
├── notebooks/
│   ├── 01_data_exploration.ipynb  # EDA and data quality
│   ├── 02_statistical_tests.ipynb # Cointegration & stationarity
│   ├── 03_backtest.ipynb          # Full backtest results
│   └── 04_validation.ipynb        # Walk-forward & Monte Carlo
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # Data acquisition
│   ├── stats.py                   # Statistical tests
│   ├── strategy.py                # Trading logic
│   └── backtester.py              # Simulation engine
├── results/
│   └── [charts and reports]
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Installation

```bash
cd strategy
pip install -r requirements.txt
```

### 2. Run Analysis

Execute notebooks in order:

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

Or run the full pipeline:

```python
from src.data_loader import DataLoader
from src.strategy import create_strategy
from src.backtester import Backtester, run_full_validation

# Load data
loader = DataLoader()
data = loader.prepare_strategy_data(start_date="2018-01-01")

# Run validation
results = run_full_validation(data)
```

## Statistical Foundation

### Cointegration Analysis

The strategy relies on the cointegration relationship between Axis Bank and Nifty Bank Index:

- **Engle-Granger Test**: Tests for long-run equilibrium
- **Johansen Test**: Confirms cointegration rank
- **Requirement**: p-value < 0.05

### Spread Construction

Three methods available for hedge ratio estimation:

1. **OLS** - Static, simple regression
2. **Rolling OLS** - Time-varying with 60-day window
3. **Kalman Filter** - Adaptive state-space estimation (recommended)

### Mean Reversion Properties

- **Half-Life**: Expected time for spread to revert 50% to mean
- **Hurst Exponent**: H < 0.5 indicates mean-reverting behavior
- **ADF Test**: Confirms spread stationarity

## Strategy Logic

### Entry Conditions

| Condition | Long Spread | Short Spread |
|-----------|-------------|--------------|
| Z-Score | <= -1.8 | >= +1.8 |
| Correlation | > 0.4 | > 0.4 |
| Volatility | < 2x average | < 2x average |

### Exit Conditions

| Type | Condition |
|------|-----------|
| Mean Reversion | Z-score returns to +/- 0.3 |
| Stop Loss | Z-score exceeds +/- 3.0 |
| Time Exit | Position held > 15 days |
| Reversal | Opposite signal generated |

### Position Sizing

- Volatility-targeted sizing (12% annualized target)
- Maximum position: 100% of capital
- Risk per trade: 2%

## Transaction Costs

| Cost Type | Value |
|-----------|-------|
| Transaction Cost | 5 bps (0.05%) |
| Slippage | 2 bps (0.02%) |
| Total Round-Trip | 14 bps |

## Validation Framework

### Walk-Forward Analysis

- In-Sample: 70% of data
- Out-of-Sample: 30% of data
- **Requirement**: OOS Sharpe >= 80% of IS Sharpe

### Monte Carlo Simulation

- 1,000+ bootstrap simulations
- Return distribution analysis
- Drawdown probability estimation

### Parameter Sensitivity

- Tests all key parameters at +/- 20%
- Identifies robust vs. fragile parameters
- 2D sensitivity heatmaps

### Regime Analysis

Performance breakdown by:
- High/Low volatility periods
- Trending up/down markets
- Range-bound conditions

## Risk Management

### Stop Trading Conditions

1. Cointegration p-value > 0.10 (rolling 252-day)
2. Rolling correlation < 0.30 for 20+ days
3. 3+ consecutive stop-loss exits
4. Rolling half-life > 40 days
5. Daily volume < 30% of 30-day average

### Known Limitations

1. **Structural Break Risk**: Cointegration can break down
2. **Stock-Specific Events**: M&A, regulatory changes
3. **Liquidity Risk**: Market stress periods
4. **Model Risk**: Parameters optimized on historical data

## Reproducing Results

All results are reproducible by:

1. Using fixed random seeds where applicable
2. Specifying exact date ranges
3. Version-pinned dependencies
4. Documented parameter choices

```python
# For reproducibility
import numpy as np
np.random.seed(42)
```

## Performance Summary

Run the backtest notebook to generate the complete performance table:

| Metric | Value |
|--------|-------|
| Total Return | See notebook |
| Annualized Return | See notebook |
| Sharpe Ratio | See notebook |
| Sortino Ratio | See notebook |
| Calmar Ratio | See notebook |
| Maximum Drawdown | See notebook |
| Win Rate | See notebook |
| Profit Factor | See notebook |
| Total Trades | See notebook |
| Avg Trade Duration | See notebook |

## Required Visualizations

1. **Equity Curve** - `results/equity_curve.png`
2. **Drawdown Curve** - `results/drawdown_curve.png`
3. **Monthly Returns Heatmap** - `results/monthly_returns_heatmap.png`
4. **Trade Return Distribution** - `results/trade_distribution.png`
5. **MAE/MFE Analysis** - `results/mae_mfe_analysis.png`

## Author Notes

This strategy emphasizes:
- Statistical correctness over curve-fitting
- Robust validation over in-sample performance
- Clear risk assessment over optimistic projections
- Reproducible research over black-box methods

## License

For educational and research purposes only. Not financial advice.
