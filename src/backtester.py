"""
Backtester Module for Mean Reversion Strategy

This module provides comprehensive backtesting capabilities including:
- Full backtest simulation
- Walk-forward analysis
- Monte Carlo simulation
- Parameter sensitivity analysis
- Performance metrics calculation
- Regime analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import warnings
from scipy import stats
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import logging

try:
    from .strategy import (
        MeanReversionStrategy,
        OptimizedMeanReversionStrategy,
        StrategyConfig,
        Trade,
        create_strategy
    )
except ImportError:
    from strategy import (
        MeanReversionStrategy,
        OptimizedMeanReversionStrategy,
        StrategyConfig,
        Trade,
        create_strategy
    )

logger = logging.getLogger(__name__)


@dataclass
class PerformanceMetrics:
    """Comprehensive performance metrics for strategy evaluation."""
    # Return metrics
    total_return: float
    annualized_return: float
    cagr: float

    # Risk-adjusted metrics
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # Drawdown metrics
    max_drawdown: float
    avg_drawdown: float
    max_drawdown_duration: int

    # Trade statistics
    total_trades: int
    win_rate: float
    profit_factor: float
    avg_trade_return: float
    avg_winning_trade: float
    avg_losing_trade: float

    # Additional metrics
    largest_win: float
    largest_loss: float
    avg_holding_period: float
    max_consecutive_wins: int
    max_consecutive_losses: int

    # Concentration risk
    max_trade_contribution: float

    # Validation metrics
    is_valid: bool = True
    validation_messages: List[str] = None

    def __post_init__(self):
        if self.validation_messages is None:
            self.validation_messages = []


@dataclass
class WalkForwardResult:
    """Results from walk-forward analysis."""
    in_sample_metrics: PerformanceMetrics
    out_sample_metrics: PerformanceMetrics
    in_sample_period: Tuple[datetime, datetime]
    out_sample_period: Tuple[datetime, datetime]
    sharpe_ratio_ratio: float  # OOS Sharpe / IS Sharpe
    is_robust: bool


@dataclass
class MonteCarloResult:
    """Results from Monte Carlo simulation."""
    n_simulations: int
    return_percentiles: Dict[str, float]
    drawdown_percentiles: Dict[str, float]
    sharpe_percentiles: Dict[str, float]
    prob_negative_return: float
    prob_drawdown_exceeds_20: float
    confidence_interval_95: Tuple[float, float]


@dataclass
class RegimeAnalysis:
    """Performance breakdown by market regime."""
    regime_name: str
    n_trades: int
    total_return: float
    sharpe_ratio: float
    win_rate: float
    avg_trade_return: float


class Backtester:
    """
    Comprehensive backtesting engine for mean reversion strategy.

    Features:
    - Event-driven simulation
    - Transaction cost modeling
    - Performance attribution
    - Risk analysis
    """

    # Minimum requirements from specification
    MIN_REQUIREMENTS = {
        'sharpe_ratio': 1.3,
        'max_drawdown': 0.15,
        'calmar_ratio': 0.8,
        'min_trades': 500,
        'win_rate': 0.50,
        'max_trade_contribution': 0.25,
        'oos_sharpe_ratio': 0.80  # 80% of in-sample
    }

    def __init__(
        self,
        strategy: MeanReversionStrategy,
        initial_capital: float = 1000000,
        risk_free_rate: float = 0.05
    ):
        """
        Initialize the backtester.

        Args:
            strategy: Strategy instance to backtest
            initial_capital: Starting capital
            risk_free_rate: Annual risk-free rate for Sharpe calculation
        """
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.risk_free_rate = risk_free_rate

    def run_backtest(
        self,
        data: pd.DataFrame,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> Tuple[pd.DataFrame, List[Trade], PerformanceMetrics]:
        """
        Run full backtest on the data.

        Args:
            data: DataFrame with prepared strategy data
            start_date: Optional start date filter
            end_date: Optional end date filter

        Returns:
            Tuple of (signals DataFrame, trades list, performance metrics)
        """
        # Filter data if dates provided
        if start_date:
            data = data[data.index >= start_date]
        if end_date:
            data = data[data.index <= end_date]

        # Calculate signals
        signals = self.strategy.calculate_spread_and_signals(
            data['axis_log_price'],
            data['bank_log_price'],
            data['axis_close'],
            data['bank_close']
        )

        # Generate trading signals
        signals = self.strategy.generate_signals(signals)

        # Simulate positions
        signals = self.strategy.simulate_positions(signals)

        # Calculate position sizes
        signals = self.strategy.calculate_position_size(signals, self.initial_capital)

        # Extract trades
        trades = self.strategy.extract_trades(signals)

        # Calculate equity curve
        signals = self._calculate_equity_curve(signals, trades)

        # Calculate performance metrics
        metrics = self.calculate_metrics(signals, trades)

        return signals, trades, metrics

    def _calculate_equity_curve(
        self,
        signals: pd.DataFrame,
        trades: List[Trade]
    ) -> pd.DataFrame:
        """
        Calculate equity curve from trades.

        Args:
            signals: DataFrame with signals
            trades: List of completed trades

        Returns:
            DataFrame with equity curve added
        """
        signals = signals.copy()

        # Initialize equity
        equity = pd.Series(self.initial_capital, index=signals.index)

        # Apply trade P&Ls
        for trade in trades:
            # Find the exit date index
            exit_idx = signals.index.get_loc(trade.exit_date)

            # Apply P&L from exit date onwards
            pnl_amount = equity.iloc[exit_idx - 1] * trade.pnl_pct
            equity.iloc[exit_idx:] += pnl_amount

        signals['equity'] = equity
        signals['equity_returns'] = signals['equity'].pct_change()
        signals['cumulative_returns'] = (1 + signals['equity_returns']).cumprod() - 1
        signals['drawdown'] = self._calculate_drawdown(signals['equity'])

        return signals

    def _calculate_drawdown(self, equity: pd.Series) -> pd.Series:
        """Calculate drawdown series from equity curve."""
        rolling_max = equity.expanding().max()
        drawdown = (equity - rolling_max) / rolling_max
        return drawdown

    def calculate_metrics(
        self,
        signals: pd.DataFrame,
        trades: List[Trade]
    ) -> PerformanceMetrics:
        """
        Calculate comprehensive performance metrics.

        Args:
            signals: DataFrame with equity curve
            trades: List of completed trades

        Returns:
            PerformanceMetrics dataclass
        """
        if len(trades) == 0:
            return self._empty_metrics()

        # Extract equity and returns
        equity = signals['equity']
        returns = signals['equity_returns'].dropna()

        # Time period calculations
        n_days = len(signals)
        n_years = n_days / 252

        # Return metrics
        total_return = (equity.iloc[-1] - self.initial_capital) / self.initial_capital
        annualized_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0
        cagr = annualized_return

        # Risk metrics
        daily_rf = (1 + self.risk_free_rate) ** (1/252) - 1
        excess_returns = returns - daily_rf

        sharpe_ratio = np.sqrt(252) * excess_returns.mean() / returns.std() if returns.std() > 0 else 0

        # Sortino ratio (using only negative returns)
        negative_returns = returns[returns < 0]
        downside_std = np.sqrt(np.mean(negative_returns**2)) if len(negative_returns) > 0 else returns.std()
        sortino_ratio = np.sqrt(252) * excess_returns.mean() / downside_std if downside_std > 0 else 0

        # Drawdown metrics
        drawdown = signals['drawdown']
        max_drawdown = abs(drawdown.min())
        avg_drawdown = abs(drawdown[drawdown < 0].mean()) if len(drawdown[drawdown < 0]) > 0 else 0

        # Max drawdown duration
        in_drawdown = drawdown < 0
        drawdown_periods = (~in_drawdown).cumsum()[in_drawdown]
        if len(drawdown_periods) > 0:
            max_drawdown_duration = drawdown_periods.value_counts().max()
        else:
            max_drawdown_duration = 0

        # Calmar ratio
        calmar_ratio = annualized_return / max_drawdown if max_drawdown > 0 else 0

        # Trade statistics
        trade_returns = [t.pnl_pct for t in trades]
        winning_trades = [r for r in trade_returns if r > 0]
        losing_trades = [r for r in trade_returns if r <= 0]

        win_rate = len(winning_trades) / len(trades) if trades else 0

        gross_profit = sum(winning_trades) if winning_trades else 0
        gross_loss = abs(sum(losing_trades)) if losing_trades else 1e-10
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        avg_trade_return = np.mean(trade_returns) if trade_returns else 0
        avg_winning_trade = np.mean(winning_trades) if winning_trades else 0
        avg_losing_trade = np.mean(losing_trades) if losing_trades else 0

        largest_win = max(trade_returns) if trade_returns else 0
        largest_loss = min(trade_returns) if trade_returns else 0

        avg_holding_period = np.mean([t.holding_period for t in trades]) if trades else 0

        # Consecutive wins/losses
        max_consecutive_wins = self._max_consecutive(trade_returns, positive=True)
        max_consecutive_losses = self._max_consecutive(trade_returns, positive=False)

        # Concentration risk - max contribution of single trade
        if total_return > 0:
            max_trade_contribution = max(trade_returns) / total_return if total_return > 0 else 0
        else:
            max_trade_contribution = abs(min(trade_returns) / total_return) if total_return != 0 else 0

        metrics = PerformanceMetrics(
            total_return=total_return,
            annualized_return=annualized_return,
            cagr=cagr,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            calmar_ratio=calmar_ratio,
            max_drawdown=max_drawdown,
            avg_drawdown=avg_drawdown,
            max_drawdown_duration=int(max_drawdown_duration),
            total_trades=len(trades),
            win_rate=win_rate,
            profit_factor=profit_factor,
            avg_trade_return=avg_trade_return,
            avg_winning_trade=avg_winning_trade,
            avg_losing_trade=avg_losing_trade,
            largest_win=largest_win,
            largest_loss=largest_loss,
            avg_holding_period=avg_holding_period,
            max_consecutive_wins=max_consecutive_wins,
            max_consecutive_losses=max_consecutive_losses,
            max_trade_contribution=max_trade_contribution
        )

        # Validate against requirements
        metrics = self._validate_metrics(metrics)

        return metrics

    def _max_consecutive(self, returns: List[float], positive: bool = True) -> int:
        """Calculate maximum consecutive wins or losses."""
        max_count = 0
        current_count = 0

        for r in returns:
            if (positive and r > 0) or (not positive and r <= 0):
                current_count += 1
                max_count = max(max_count, current_count)
            else:
                current_count = 0

        return max_count

    def _empty_metrics(self) -> PerformanceMetrics:
        """Return empty metrics when no trades."""
        return PerformanceMetrics(
            total_return=0, annualized_return=0, cagr=0,
            sharpe_ratio=0, sortino_ratio=0, calmar_ratio=0,
            max_drawdown=0, avg_drawdown=0, max_drawdown_duration=0,
            total_trades=0, win_rate=0, profit_factor=0,
            avg_trade_return=0, avg_winning_trade=0, avg_losing_trade=0,
            largest_win=0, largest_loss=0, avg_holding_period=0,
            max_consecutive_wins=0, max_consecutive_losses=0,
            max_trade_contribution=0, is_valid=False,
            validation_messages=["No trades generated"]
        )

    def _validate_metrics(self, metrics: PerformanceMetrics) -> PerformanceMetrics:
        """Validate metrics against minimum requirements."""
        messages = []

        if metrics.sharpe_ratio < self.MIN_REQUIREMENTS['sharpe_ratio']:
            messages.append(f"Sharpe ratio {metrics.sharpe_ratio:.2f} < {self.MIN_REQUIREMENTS['sharpe_ratio']}")

        if metrics.max_drawdown > self.MIN_REQUIREMENTS['max_drawdown']:
            messages.append(f"Max drawdown {metrics.max_drawdown:.2%} > {self.MIN_REQUIREMENTS['max_drawdown']:.0%}")

        if metrics.calmar_ratio < self.MIN_REQUIREMENTS['calmar_ratio']:
            messages.append(f"Calmar ratio {metrics.calmar_ratio:.2f} < {self.MIN_REQUIREMENTS['calmar_ratio']}")

        if metrics.total_trades < self.MIN_REQUIREMENTS['min_trades']:
            messages.append(f"Total trades {metrics.total_trades} < {self.MIN_REQUIREMENTS['min_trades']}")

        if metrics.win_rate < self.MIN_REQUIREMENTS['win_rate']:
            messages.append(f"Win rate {metrics.win_rate:.2%} < {self.MIN_REQUIREMENTS['win_rate']:.0%}")

        if metrics.max_trade_contribution > self.MIN_REQUIREMENTS['max_trade_contribution']:
            messages.append(f"Max trade contribution {metrics.max_trade_contribution:.2%} > {self.MIN_REQUIREMENTS['max_trade_contribution']:.0%}")

        metrics.is_valid = len(messages) == 0
        metrics.validation_messages = messages

        return metrics

    def walk_forward_analysis(
        self,
        data: pd.DataFrame,
        in_sample_pct: float = 0.70,
        n_splits: int = 1
    ) -> WalkForwardResult:
        """
        Perform walk-forward analysis.

        Args:
            data: Full dataset
            in_sample_pct: Percentage of data for in-sample (default 70%)
            n_splits: Number of walk-forward splits

        Returns:
            WalkForwardResult with in-sample and out-of-sample metrics
        """
        n = len(data)
        split_point = int(n * in_sample_pct)

        in_sample_data = data.iloc[:split_point]
        out_sample_data = data.iloc[split_point:]

        logger.info(f"Walk-forward split: {len(in_sample_data)} IS, {len(out_sample_data)} OOS")

        # Run in-sample backtest
        _, is_trades, is_metrics = self.run_backtest(in_sample_data)

        # Run out-of-sample backtest
        _, oos_trades, oos_metrics = self.run_backtest(out_sample_data)

        # Calculate Sharpe ratio ratio
        sharpe_ratio_ratio = (
            oos_metrics.sharpe_ratio / is_metrics.sharpe_ratio
            if is_metrics.sharpe_ratio > 0 else 0
        )

        is_robust = sharpe_ratio_ratio >= self.MIN_REQUIREMENTS['oos_sharpe_ratio']

        return WalkForwardResult(
            in_sample_metrics=is_metrics,
            out_sample_metrics=oos_metrics,
            in_sample_period=(in_sample_data.index[0], in_sample_data.index[-1]),
            out_sample_period=(out_sample_data.index[0], out_sample_data.index[-1]),
            sharpe_ratio_ratio=sharpe_ratio_ratio,
            is_robust=is_robust
        )

    def monte_carlo_simulation(
        self,
        trades: List[Trade],
        n_simulations: int = 1000,
        n_trades_per_sim: Optional[int] = None
    ) -> MonteCarloResult:
        """
        Run Monte Carlo simulation on trade returns.

        Args:
            trades: List of historical trades
            n_simulations: Number of simulations to run
            n_trades_per_sim: Trades per simulation (default: same as historical)

        Returns:
            MonteCarloResult with distribution statistics
        """
        if len(trades) == 0:
            return MonteCarloResult(
                n_simulations=n_simulations,
                return_percentiles={},
                drawdown_percentiles={},
                sharpe_percentiles={},
                prob_negative_return=1.0,
                prob_drawdown_exceeds_20=1.0,
                confidence_interval_95=(0, 0)
            )

        trade_returns = np.array([t.pnl_pct for t in trades])
        n_trades = n_trades_per_sim or len(trades)

        # Run simulations
        simulation_returns = []
        simulation_drawdowns = []
        simulation_sharpes = []

        for _ in range(n_simulations):
            # Bootstrap sample trades with replacement
            sampled_returns = np.random.choice(trade_returns, size=n_trades, replace=True)

            # Calculate cumulative returns
            cum_returns = np.cumprod(1 + sampled_returns) - 1
            total_return = cum_returns[-1]
            simulation_returns.append(total_return)

            # Calculate max drawdown
            equity = np.cumprod(1 + sampled_returns)
            running_max = np.maximum.accumulate(equity)
            drawdowns = (equity - running_max) / running_max
            max_dd = abs(drawdowns.min())
            simulation_drawdowns.append(max_dd)

            # Calculate Sharpe (simplified)
            daily_returns = np.diff(np.concatenate([[1], np.cumprod(1 + sampled_returns)])) / \
                           np.concatenate([[1], np.cumprod(1 + sampled_returns)[:-1]])
            sharpe = np.sqrt(252) * daily_returns.mean() / (daily_returns.std() + 1e-10)
            simulation_sharpes.append(sharpe)

        # Calculate percentiles
        percentiles = [5, 25, 50, 75, 95]
        return_pcts = {f'{p}%': np.percentile(simulation_returns, p) for p in percentiles}
        drawdown_pcts = {f'{p}%': np.percentile(simulation_drawdowns, p) for p in percentiles}
        sharpe_pcts = {f'{p}%': np.percentile(simulation_sharpes, p) for p in percentiles}

        # Probability calculations
        prob_negative = np.mean(np.array(simulation_returns) < 0)
        prob_dd_20 = np.mean(np.array(simulation_drawdowns) > 0.20)

        # 95% confidence interval for returns
        ci_95 = (np.percentile(simulation_returns, 2.5), np.percentile(simulation_returns, 97.5))

        return MonteCarloResult(
            n_simulations=n_simulations,
            return_percentiles=return_pcts,
            drawdown_percentiles=drawdown_pcts,
            sharpe_percentiles=sharpe_pcts,
            prob_negative_return=prob_negative,
            prob_drawdown_exceeds_20=prob_dd_20,
            confidence_interval_95=ci_95
        )

    def parameter_sensitivity(
        self,
        data: pd.DataFrame,
        param_name: str,
        param_range: List[float],
        base_config: Optional[StrategyConfig] = None
    ) -> pd.DataFrame:
        """
        Analyze sensitivity to a single parameter.

        Args:
            data: Strategy data
            param_name: Parameter name to vary
            param_range: Values to test
            base_config: Base configuration

        Returns:
            DataFrame with metrics for each parameter value
        """
        base_config = base_config or self.strategy.config
        results = []

        for value in param_range:
            # Create new config with varied parameter
            config_dict = asdict(base_config)
            config_dict[param_name] = value
            new_config = StrategyConfig(**config_dict)

            # Create strategy and run backtest
            test_strategy = create_strategy('optimized', new_config)
            backtester = Backtester(test_strategy, self.initial_capital, self.risk_free_rate)

            try:
                _, trades, metrics = backtester.run_backtest(data)
                results.append({
                    'param_value': value,
                    'sharpe_ratio': metrics.sharpe_ratio,
                    'total_return': metrics.total_return,
                    'max_drawdown': metrics.max_drawdown,
                    'win_rate': metrics.win_rate,
                    'total_trades': metrics.total_trades,
                    'calmar_ratio': metrics.calmar_ratio
                })
            except Exception as e:
                logger.warning(f"Failed for {param_name}={value}: {e}")
                results.append({
                    'param_value': value,
                    'sharpe_ratio': 0,
                    'total_return': 0,
                    'max_drawdown': 1,
                    'win_rate': 0,
                    'total_trades': 0,
                    'calmar_ratio': 0
                })

        return pd.DataFrame(results)

    def regime_analysis(
        self,
        signals: pd.DataFrame,
        trades: List[Trade]
    ) -> List[RegimeAnalysis]:
        """
        Analyze strategy performance by market regime.

        Regimes defined:
        1. High volatility (rolling vol > 75th percentile)
        2. Low volatility (rolling vol < 25th percentile)
        3. Trending up (positive 60-day returns)
        4. Trending down (negative 60-day returns)
        5. Range-bound (low absolute returns)

        Args:
            signals: DataFrame with signals and indicators
            trades: List of trades

        Returns:
            List of RegimeAnalysis for each regime
        """
        if len(trades) == 0:
            return []

        # Define regime indicators
        vol_75 = signals['rolling_vol'].quantile(0.75)
        vol_25 = signals['rolling_vol'].quantile(0.25)

        returns_60d = signals['y_price'].pct_change(60)

        # Classify each trade into regimes
        regime_trades = {
            'high_volatility': [],
            'low_volatility': [],
            'trending_up': [],
            'trending_down': [],
            'range_bound': []
        }

        for trade in trades:
            entry_date = trade.entry_date
            if entry_date not in signals.index:
                continue

            vol = signals.loc[entry_date, 'rolling_vol']
            ret_60 = returns_60d.get(entry_date, 0)

            if vol > vol_75:
                regime_trades['high_volatility'].append(trade)
            elif vol < vol_25:
                regime_trades['low_volatility'].append(trade)

            if ret_60 > 0.05:
                regime_trades['trending_up'].append(trade)
            elif ret_60 < -0.05:
                regime_trades['trending_down'].append(trade)
            else:
                regime_trades['range_bound'].append(trade)

        # Calculate metrics for each regime
        results = []
        for regime_name, regime_trade_list in regime_trades.items():
            if len(regime_trade_list) == 0:
                continue

            returns = [t.pnl_pct for t in regime_trade_list]
            total_ret = np.sum(returns)
            win_rate = np.mean([1 if r > 0 else 0 for r in returns])
            avg_ret = np.mean(returns)

            # Simplified Sharpe for regime
            sharpe = avg_ret / np.std(returns) * np.sqrt(len(returns)) if np.std(returns) > 0 else 0

            results.append(RegimeAnalysis(
                regime_name=regime_name,
                n_trades=len(regime_trade_list),
                total_return=total_ret,
                sharpe_ratio=sharpe,
                win_rate=win_rate,
                avg_trade_return=avg_ret
            ))

        return results


def run_full_validation(
    data: pd.DataFrame,
    strategy_type: str = 'optimized'
) -> Dict[str, Any]:
    """
    Run complete validation suite.

    Args:
        data: Prepared strategy data
        strategy_type: Type of strategy to test

    Returns:
        Dictionary with all validation results
    """
    strategy = create_strategy(strategy_type)
    backtester = Backtester(strategy)

    results = {}

    # Full backtest
    logger.info("Running full backtest...")
    signals, trades, metrics = backtester.run_backtest(data)
    results['full_backtest'] = {
        'signals': signals,
        'trades': trades,
        'metrics': metrics
    }

    # Walk-forward analysis
    logger.info("Running walk-forward analysis...")
    wf_result = backtester.walk_forward_analysis(data)
    results['walk_forward'] = wf_result

    # Monte Carlo simulation
    logger.info("Running Monte Carlo simulation...")
    mc_result = backtester.monte_carlo_simulation(trades, n_simulations=1000)
    results['monte_carlo'] = mc_result

    # Regime analysis
    logger.info("Running regime analysis...")
    regime_results = backtester.regime_analysis(signals, trades)
    results['regime_analysis'] = regime_results

    # Parameter sensitivity
    logger.info("Running parameter sensitivity...")
    sensitivity_results = {}
    base_value = strategy.config.entry_z_score

    # Test entry z-score sensitivity (+/- 20%)
    param_range = np.linspace(base_value * 0.8, base_value * 1.2, 5)
    sensitivity_results['entry_z_score'] = backtester.parameter_sensitivity(
        data, 'entry_z_score', param_range.tolist()
    )

    results['sensitivity'] = sensitivity_results

    return results


if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.append(str(Path(__file__).parent.parent))

    from src.data_loader import DataLoader

    # Load data
    loader = DataLoader()
    data = loader.prepare_strategy_data(start_date="2019-01-01")

    # Run validation
    results = run_full_validation(data)

    # Print results
    metrics = results['full_backtest']['metrics']
    print("\n=== Full Backtest Results ===")
    print(f"Total Return: {metrics.total_return:.2%}")
    print(f"Sharpe Ratio: {metrics.sharpe_ratio:.2f}")
    print(f"Max Drawdown: {metrics.max_drawdown:.2%}")
    print(f"Calmar Ratio: {metrics.calmar_ratio:.2f}")
    print(f"Total Trades: {metrics.total_trades}")
    print(f"Win Rate: {metrics.win_rate:.2%}")
    print(f"Valid: {metrics.is_valid}")

    if not metrics.is_valid:
        print("\nValidation Issues:")
        for msg in metrics.validation_messages:
            print(f"  - {msg}")

    print("\n=== Walk-Forward Analysis ===")
    wf = results['walk_forward']
    print(f"IS Sharpe: {wf.in_sample_metrics.sharpe_ratio:.2f}")
    print(f"OOS Sharpe: {wf.out_sample_metrics.sharpe_ratio:.2f}")
    print(f"Ratio: {wf.sharpe_ratio_ratio:.2%}")
    print(f"Robust: {wf.is_robust}")

    print("\n=== Monte Carlo Results ===")
    mc = results['monte_carlo']
    print(f"Median Return: {mc.return_percentiles.get('50%', 0):.2%}")
    print(f"P(Negative): {mc.prob_negative_return:.2%}")
    print(f"P(DD > 20%): {mc.prob_drawdown_exceeds_20:.2%}")
