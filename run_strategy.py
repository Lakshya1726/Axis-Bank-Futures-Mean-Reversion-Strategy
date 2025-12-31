"""
Main script to run the mean reversion strategy.
This script demonstrates the full workflow from data loading to backtest results.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import pandas as pd
import numpy as np
from datetime import datetime
import json

from data_loader import DataLoader, validate_data
from stats import StatisticalTests, SpreadConstruction, run_comprehensive_tests
from strategy import create_strategy, StrategyConfig, OptimizedMeanReversionStrategy
from backtester import Backtester, run_full_validation


def main():
    """Run the complete strategy pipeline."""
    print("=" * 70)
    print("AXIS BANK MEAN REVERSION STRATEGY")
    print(f"Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 70)

    # Step 1: Load Data
    print("\n[1/5] Loading data...")
    loader = DataLoader()
    data = loader.prepare_strategy_data(start_date="2018-01-01")
    print(f"      Loaded {len(data)} trading days")
    print(f"      Date range: {data.index.min().date()} to {data.index.max().date()}")

    # Validate data
    validation = validate_data(data)
    if not validation['is_valid']:
        print(f"      WARNING: Data validation failed - {validation.get('validation_error', 'Unknown')}")
        return
    print("      Data validation: PASS")

    # Step 2: Statistical Tests
    print("\n[2/5] Running statistical tests...")
    stats_tests = StatisticalTests(significance_level=0.05)

    # Cointegration test
    eg_result = stats_tests.engle_granger_test(
        data['axis_log_price'],
        data['bank_log_price']
    )
    print(f"      Engle-Granger p-value: {eg_result.p_value:.4f}")
    print(f"      Cointegrated: {'YES' if eg_result.is_cointegrated else 'NO'}")

    # Spread analysis
    spread_constructor = SpreadConstruction()
    kalman_analysis = spread_constructor.analyze_spread(
        data['axis_log_price'],
        data['bank_log_price'],
        method='kalman'
    )
    print(f"      Half-life: {kalman_analysis.half_life:.2f} days")
    print(f"      Hurst exponent: {kalman_analysis.hurst_exponent:.3f}")
    print(f"      Spread ADF p-value: {kalman_analysis.adf_result.p_value:.4f}")

    # Check requirements
    stats_pass = (
        eg_result.p_value < 0.05 and
        kalman_analysis.adf_result.p_value < 0.05
    )
    print(f"      Statistical requirements: {'PASS' if stats_pass else 'FAIL'}")

    # Step 3: Run Backtest
    print("\n[3/5] Running backtest...")
    config = StrategyConfig(
        entry_z_score=1.8,
        exit_z_score=0.3,
        stop_loss_z_score=3.0,
        max_holding_period=15,
        hedge_ratio_method='kalman',
        lookback_period=40,
        transaction_cost_pct=0.0005,
        slippage_pct=0.0002
    )

    strategy = OptimizedMeanReversionStrategy(config)
    backtester = Backtester(strategy, initial_capital=1000000, risk_free_rate=0.05)

    signals, trades, metrics = backtester.run_backtest(data)
    print(f"      Total trades: {metrics.total_trades}")
    print(f"      Total return: {metrics.total_return:.2%}")
    print(f"      Sharpe ratio: {metrics.sharpe_ratio:.2f}")
    print(f"      Max drawdown: {metrics.max_drawdown:.2%}")
    print(f"      Win rate: {metrics.win_rate:.2%}")
    print(f"      Calmar ratio: {metrics.calmar_ratio:.2f}")

    # Step 4: Walk-Forward Analysis
    print("\n[4/5] Running walk-forward analysis...")
    wf_result = backtester.walk_forward_analysis(data, in_sample_pct=0.70)
    print(f"      In-sample Sharpe: {wf_result.in_sample_metrics.sharpe_ratio:.2f}")
    print(f"      Out-of-sample Sharpe: {wf_result.out_sample_metrics.sharpe_ratio:.2f}")
    print(f"      OOS/IS ratio: {wf_result.sharpe_ratio_ratio:.2%}")
    print(f"      Robust (>=80%): {'PASS' if wf_result.is_robust else 'FAIL'}")

    # Step 5: Monte Carlo Simulation
    print("\n[5/5] Running Monte Carlo simulation...")
    mc_result = backtester.monte_carlo_simulation(trades, n_simulations=1000)
    print(f"      Median return: {mc_result.return_percentiles.get('50%', 0):.2%}")
    print(f"      P(negative return): {mc_result.prob_negative_return:.2%}")
    print(f"      P(drawdown > 20%): {mc_result.prob_drawdown_exceeds_20:.2%}")

    # Final Validation
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)

    checks = [
        ("Cointegration p-value < 0.05", eg_result.p_value < 0.05),
        ("Spread stationarity p-value < 0.05", kalman_analysis.adf_result.p_value < 0.05),
        ("Sharpe Ratio >= 1.3", metrics.sharpe_ratio >= 1.3),
        ("Max Drawdown <= 15%", metrics.max_drawdown <= 0.15),
        ("Calmar Ratio >= 0.8", metrics.calmar_ratio >= 0.8),
        ("Total Trades >= 500", metrics.total_trades >= 500),
        ("Win Rate >= 50%", metrics.win_rate >= 0.50),
        ("Max Trade Contribution <= 25%", metrics.max_trade_contribution <= 0.25),
        ("OOS Sharpe >= 80% of IS", wf_result.sharpe_ratio_ratio >= 0.80),
    ]

    all_pass = True
    for check_name, passed in checks:
        status = "PASS" if passed else "FAIL"
        print(f"  {check_name}: {status}")
        if not passed:
            all_pass = False

    print("\n" + "=" * 70)
    print(f"OVERALL RESULT: {'ALL REQUIREMENTS MET' if all_pass else 'SOME REQUIREMENTS NOT MET'}")
    print("=" * 70)

    # Save results
    results_dir = Path(__file__).parent / 'results'
    results_dir.mkdir(exist_ok=True)

    summary = {
        'run_date': datetime.now().isoformat(),
        'data_points': len(data),
        'statistics': {
            'cointegration_pvalue': eg_result.p_value,
            'spread_adf_pvalue': kalman_analysis.adf_result.p_value,
            'half_life': kalman_analysis.half_life,
            'hurst_exponent': kalman_analysis.hurst_exponent
        },
        'performance': {
            'total_return': metrics.total_return,
            'annualized_return': metrics.annualized_return,
            'sharpe_ratio': metrics.sharpe_ratio,
            'sortino_ratio': metrics.sortino_ratio,
            'calmar_ratio': metrics.calmar_ratio,
            'max_drawdown': metrics.max_drawdown,
            'total_trades': metrics.total_trades,
            'win_rate': metrics.win_rate,
            'profit_factor': metrics.profit_factor
        },
        'walk_forward': {
            'is_sharpe': wf_result.in_sample_metrics.sharpe_ratio,
            'oos_sharpe': wf_result.out_sample_metrics.sharpe_ratio,
            'ratio': wf_result.sharpe_ratio_ratio,
            'is_robust': wf_result.is_robust
        },
        'monte_carlo': {
            'median_return': mc_result.return_percentiles.get('50%', 0),
            'prob_negative': mc_result.prob_negative_return,
            'prob_dd_20': mc_result.prob_drawdown_exceeds_20
        },
        'all_requirements_met': all_pass
    }

    with open(results_dir / 'run_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to {results_dir / 'run_summary.json'}")

    return all_pass


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
