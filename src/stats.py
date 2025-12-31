"""
Statistical Tests Module for Mean Reversion Strategy

This module provides statistical tests and analysis tools for:
- Cointegration testing (Engle-Granger, Johansen)
- Stationarity testing (ADF, KPSS)
- Spread construction and analysis
- Half-life calculation
- Hedge ratio estimation
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, Optional, List
from dataclasses import dataclass
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.regression.rolling import RollingOLS
from scipy import stats
import warnings
import logging

logger = logging.getLogger(__name__)


@dataclass
class CointegrationResult:
    """Results from cointegration tests."""
    test_name: str
    test_statistic: float
    p_value: float
    critical_values: Dict[str, float]
    is_cointegrated: bool
    hedge_ratio: Optional[float] = None
    interpretation: str = ""


@dataclass
class StationarityResult:
    """Results from stationarity tests."""
    test_name: str
    test_statistic: float
    p_value: float
    critical_values: Dict[str, float]
    is_stationary: bool
    lags_used: int
    interpretation: str = ""


@dataclass
class SpreadAnalysis:
    """Results from spread analysis."""
    spread: pd.Series
    hedge_ratio: pd.Series
    half_life: float
    mean: float
    std: float
    z_score: pd.Series
    hurst_exponent: float
    adf_result: StationarityResult


class StatisticalTests:
    """
    Statistical testing suite for mean reversion strategy.

    Provides comprehensive statistical analysis including:
    - Multiple cointegration tests
    - Stationarity analysis
    - Mean reversion metrics
    """

    def __init__(self, significance_level: float = 0.05):
        """
        Initialize the statistical tests.

        Args:
            significance_level: Significance level for hypothesis tests (default 0.05)
        """
        self.significance_level = significance_level

    def engle_granger_test(
        self,
        y: pd.Series,
        x: pd.Series,
        trend: str = 'c'
    ) -> CointegrationResult:
        """
        Perform Engle-Granger two-step cointegration test.

        Args:
            y: Dependent variable (e.g., Axis Bank prices)
            x: Independent variable (e.g., Nifty Bank prices)
            trend: Trend type ('c' for constant, 'ct' for constant + trend)

        Returns:
            CointegrationResult with test statistics and interpretation
        """
        # Step 1: Run OLS regression to get residuals
        x_const = sm.add_constant(x)
        model = sm.OLS(y, x_const).fit()
        residuals = model.resid
        hedge_ratio = model.params.iloc[1] if hasattr(model.params, 'iloc') else model.params[1]

        # Step 2: Test residuals for stationarity using ADF
        adf_result = adfuller(residuals, maxlag=None, autolag='AIC')

        test_statistic = adf_result[0]
        p_value = adf_result[1]
        critical_values = {
            '1%': adf_result[4]['1%'],
            '5%': adf_result[4]['5%'],
            '10%': adf_result[4]['10%']
        }

        is_cointegrated = p_value < self.significance_level

        interpretation = (
            f"Engle-Granger test statistic: {test_statistic:.4f}, p-value: {p_value:.4f}. "
            f"{'Reject' if is_cointegrated else 'Fail to reject'} null hypothesis of no cointegration "
            f"at {self.significance_level*100:.0f}% significance level. "
            f"The series {'are' if is_cointegrated else 'are NOT'} cointegrated."
        )

        return CointegrationResult(
            test_name="Engle-Granger",
            test_statistic=test_statistic,
            p_value=p_value,
            critical_values=critical_values,
            is_cointegrated=is_cointegrated,
            hedge_ratio=hedge_ratio,
            interpretation=interpretation
        )

    def johansen_test(
        self,
        data: pd.DataFrame,
        det_order: int = 0,
        k_ar_diff: int = 1
    ) -> Dict[str, Any]:
        """
        Perform Johansen cointegration test.

        Args:
            data: DataFrame with price series as columns
            det_order: Deterministic trend order (-1, 0, or 1)
            k_ar_diff: Number of lagged differences in VECM

        Returns:
            Dictionary with test results for trace and eigenvalue tests
        """
        result = coint_johansen(data, det_order=det_order, k_ar_diff=k_ar_diff)

        trace_stats = result.lr1
        trace_crit = result.cvt
        eigen_stats = result.lr2
        eigen_crit = result.cvm

        # Check for cointegration at different ranks
        trace_results = []
        eigen_results = []

        for i in range(len(trace_stats)):
            trace_results.append({
                'rank': i,
                'trace_stat': trace_stats[i],
                'critical_90': trace_crit[i, 0],
                'critical_95': trace_crit[i, 1],
                'critical_99': trace_crit[i, 2],
                'reject_null': trace_stats[i] > trace_crit[i, 1]
            })
            eigen_results.append({
                'rank': i,
                'eigen_stat': eigen_stats[i],
                'critical_90': eigen_crit[i, 0],
                'critical_95': eigen_crit[i, 1],
                'critical_99': eigen_crit[i, 2],
                'reject_null': eigen_stats[i] > eigen_crit[i, 1]
            })

        # Determine cointegration rank
        coint_rank = sum(1 for r in trace_results if r['reject_null'])

        return {
            'trace_results': trace_results,
            'eigen_results': eigen_results,
            'cointegration_rank': coint_rank,
            'eigenvectors': result.evec,
            'eigenvalues': result.eig,
            'is_cointegrated': coint_rank > 0
        }

    def adf_test(
        self,
        series: pd.Series,
        regression: str = 'c',
        autolag: str = 'AIC'
    ) -> StationarityResult:
        """
        Perform Augmented Dickey-Fuller test for stationarity.

        Args:
            series: Time series to test
            regression: Regression type ('c', 'ct', 'ctt', 'n')
            autolag: Method for lag selection ('AIC', 'BIC', 't-stat', None)

        Returns:
            StationarityResult with test statistics and interpretation
        """
        result = adfuller(series.dropna(), regression=regression, autolag=autolag)

        test_statistic = result[0]
        p_value = result[1]
        lags_used = result[2]
        critical_values = {
            '1%': result[4]['1%'],
            '5%': result[4]['5%'],
            '10%': result[4]['10%']
        }

        is_stationary = p_value < self.significance_level

        interpretation = (
            f"ADF test statistic: {test_statistic:.4f}, p-value: {p_value:.4f}. "
            f"{'Reject' if is_stationary else 'Fail to reject'} null hypothesis of unit root "
            f"at {self.significance_level*100:.0f}% significance level. "
            f"The series {'is' if is_stationary else 'is NOT'} stationary."
        )

        return StationarityResult(
            test_name="Augmented Dickey-Fuller",
            test_statistic=test_statistic,
            p_value=p_value,
            critical_values=critical_values,
            is_stationary=is_stationary,
            lags_used=lags_used,
            interpretation=interpretation
        )

    def kpss_test(
        self,
        series: pd.Series,
        regression: str = 'c',
        nlags: str = 'auto'
    ) -> StationarityResult:
        """
        Perform KPSS test for stationarity.

        Note: KPSS has opposite null hypothesis to ADF.
        H0: Series is stationary (vs H0: Series has unit root for ADF)

        Args:
            series: Time series to test
            regression: Regression type ('c' or 'ct')
            nlags: Number of lags or 'auto'

        Returns:
            StationarityResult with test statistics and interpretation
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = kpss(series.dropna(), regression=regression, nlags=nlags)

        test_statistic = result[0]
        p_value = result[1]
        lags_used = result[2]
        critical_values = {
            '10%': result[3]['10%'],
            '5%': result[3]['5%'],
            '2.5%': result[3]['2.5%'],
            '1%': result[3]['1%']
        }

        # For KPSS, we FAIL to reject to conclude stationarity
        is_stationary = p_value > self.significance_level

        interpretation = (
            f"KPSS test statistic: {test_statistic:.4f}, p-value: {p_value:.4f}. "
            f"{'Reject' if not is_stationary else 'Fail to reject'} null hypothesis of stationarity "
            f"at {self.significance_level*100:.0f}% significance level. "
            f"The series {'is' if is_stationary else 'is NOT'} stationary."
        )

        return StationarityResult(
            test_name="KPSS",
            test_statistic=test_statistic,
            p_value=p_value,
            critical_values=critical_values,
            is_stationary=is_stationary,
            lags_used=lags_used,
            interpretation=interpretation
        )


class SpreadConstruction:
    """
    Spread construction and analysis for pairs trading.

    Supports multiple hedge ratio estimation methods:
    - OLS regression
    - Rolling OLS
    - Kalman Filter
    - Total Least Squares (TLS)
    """

    def __init__(self, significance_level: float = 0.05):
        """Initialize spread construction with significance level."""
        self.significance_level = significance_level
        self.stats_tests = StatisticalTests(significance_level)

    def ols_hedge_ratio(
        self,
        y: pd.Series,
        x: pd.Series
    ) -> Tuple[float, pd.Series]:
        """
        Calculate static hedge ratio using OLS regression.

        Args:
            y: Dependent variable (long leg)
            x: Independent variable (short leg)

        Returns:
            Tuple of (hedge_ratio, spread_series)
        """
        x_const = sm.add_constant(x)
        model = sm.OLS(y, x_const).fit()

        hedge_ratio = model.params.iloc[1] if hasattr(model.params, 'iloc') else model.params[1]
        intercept = model.params.iloc[0] if hasattr(model.params, 'iloc') else model.params[0]

        spread = y - hedge_ratio * x - intercept

        return hedge_ratio, spread

    def rolling_ols_hedge_ratio(
        self,
        y: pd.Series,
        x: pd.Series,
        window: int = 60
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Calculate time-varying hedge ratio using rolling OLS.

        Args:
            y: Dependent variable (long leg)
            x: Independent variable (short leg)
            window: Rolling window size

        Returns:
            Tuple of (hedge_ratio_series, spread_series)
        """
        x_const = sm.add_constant(x)

        rolling_model = RollingOLS(y, x_const, window=window)
        rolling_result = rolling_model.fit()

        # Extract hedge ratios (slope coefficient)
        hedge_ratios = rolling_result.params.iloc[:, 1]
        intercepts = rolling_result.params.iloc[:, 0]

        # Calculate spread with time-varying hedge ratio
        spread = y - hedge_ratios * x - intercepts

        return hedge_ratios, spread

    def kalman_filter_hedge_ratio(
        self,
        y: pd.Series,
        x: pd.Series,
        delta: float = 1e-4,
        ve: float = 1e-3
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Calculate time-varying hedge ratio using Kalman Filter.

        The Kalman Filter provides adaptive estimation of the hedge ratio,
        which can capture structural changes in the relationship.

        Args:
            y: Dependent variable (long leg)
            x: Independent variable (short leg)
            delta: Transition covariance factor
            ve: Observation variance

        Returns:
            Tuple of (hedge_ratio_series, spread_series)
        """
        n = len(y)

        # State: [intercept, hedge_ratio]
        # Initialize state and covariance
        theta = np.zeros((n, 2))
        theta[0] = [0, 1]  # Initial guess

        P = np.zeros((n, 2, 2))
        P[0] = np.eye(2)

        # Transition matrix (identity - random walk)
        F = np.eye(2)

        # Observation matrix
        H = np.zeros((n, 2))
        H[:, 0] = 1
        H[:, 1] = x.values

        # Process noise covariance
        Q = delta * np.eye(2)

        # Measurement noise variance
        R = ve

        # Kalman Filter iterations
        for t in range(1, n):
            # Predict
            theta_pred = F @ theta[t-1]
            P_pred = F @ P[t-1] @ F.T + Q

            # Update
            h_t = H[t]
            y_t = y.iloc[t]

            # Innovation
            innovation = y_t - h_t @ theta_pred
            S = h_t @ P_pred @ h_t.T + R

            # Kalman gain
            K = P_pred @ h_t.T / S

            # Update state
            theta[t] = theta_pred + K * innovation
            P[t] = (np.eye(2) - np.outer(K, h_t)) @ P_pred

        # Extract results
        intercepts = pd.Series(theta[:, 0], index=y.index)
        hedge_ratios = pd.Series(theta[:, 1], index=y.index)

        # Calculate spread
        spread = y - hedge_ratios * x - intercepts

        return hedge_ratios, spread

    def calculate_half_life(self, spread: pd.Series) -> float:
        """
        Calculate half-life of mean reversion using Ornstein-Uhlenbeck process.

        The half-life indicates how quickly the spread reverts to its mean,
        which is crucial for determining trading frequency.

        Args:
            spread: Spread series to analyze

        Returns:
            Half-life in trading days
        """
        spread_clean = spread.dropna()

        # Regress spread(t) on spread(t-1)
        spread_lag = spread_clean.shift(1).dropna()
        spread_diff = spread_clean.diff().dropna()

        # Align series
        spread_lag = spread_lag.iloc[1:]
        spread_diff = spread_diff.iloc[1:]

        # OLS regression: delta_spread = theta * spread_lag + error
        spread_lag_const = sm.add_constant(spread_lag)
        model = sm.OLS(spread_diff, spread_lag_const).fit()

        # Mean reversion coefficient
        theta = model.params.iloc[1] if hasattr(model.params, 'iloc') else model.params[1]

        # Half-life calculation
        if theta >= 0:
            logger.warning("Theta is non-negative, spread may not be mean-reverting")
            return np.inf

        half_life = -np.log(2) / theta

        return half_life

    def calculate_hurst_exponent(
        self,
        series: pd.Series,
        max_lag: int = 100
    ) -> float:
        """
        Calculate Hurst exponent to measure mean reversion tendency.

        H < 0.5: Mean reverting
        H = 0.5: Random walk
        H > 0.5: Trending

        Args:
            series: Time series to analyze
            max_lag: Maximum lag for R/S calculation

        Returns:
            Hurst exponent
        """
        series_clean = series.dropna().values
        n = len(series_clean)

        if n < max_lag * 2:
            max_lag = n // 4

        lags = range(10, max_lag)
        tau = []
        rs = []

        for lag in lags:
            # Calculate R/S for this lag
            rs_values = []

            for start in range(0, n - lag, lag):
                subseries = series_clean[start:start + lag]
                mean = np.mean(subseries)
                deviations = subseries - mean
                cumulative_deviations = np.cumsum(deviations)

                r = np.max(cumulative_deviations) - np.min(cumulative_deviations)
                s = np.std(subseries, ddof=1)

                if s > 0:
                    rs_values.append(r / s)

            if rs_values:
                tau.append(lag)
                rs.append(np.mean(rs_values))

        # Fit log-log regression
        log_tau = np.log(tau)
        log_rs = np.log(rs)

        slope, _, _, _, _ = stats.linregress(log_tau, log_rs)

        return slope

    def analyze_spread(
        self,
        y: pd.Series,
        x: pd.Series,
        method: str = 'kalman',
        **kwargs
    ) -> SpreadAnalysis:
        """
        Perform comprehensive spread analysis.

        Args:
            y: Dependent variable (long leg)
            x: Independent variable (short leg)
            method: Hedge ratio method ('ols', 'rolling', 'kalman')
            **kwargs: Additional arguments for hedge ratio calculation

        Returns:
            SpreadAnalysis with all computed metrics
        """
        # Calculate hedge ratio and spread based on method
        if method == 'ols':
            hedge_ratio_val, spread = self.ols_hedge_ratio(y, x)
            hedge_ratio = pd.Series(hedge_ratio_val, index=y.index)
        elif method == 'rolling':
            window = kwargs.get('window', 60)
            hedge_ratio, spread = self.rolling_ols_hedge_ratio(y, x, window)
        elif method == 'kalman':
            delta = kwargs.get('delta', 1e-4)
            ve = kwargs.get('ve', 1e-3)
            hedge_ratio, spread = self.kalman_filter_hedge_ratio(y, x, delta, ve)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Remove NaN values for analysis
        spread_clean = spread.dropna()

        # Calculate statistics
        spread_mean = spread_clean.mean()
        spread_std = spread_clean.std()
        z_score = (spread - spread_mean) / spread_std

        # Calculate half-life
        half_life = self.calculate_half_life(spread_clean)

        # Calculate Hurst exponent
        hurst = self.calculate_hurst_exponent(spread_clean)

        # Test stationarity
        adf_result = self.stats_tests.adf_test(spread_clean)

        return SpreadAnalysis(
            spread=spread,
            hedge_ratio=hedge_ratio,
            half_life=half_life,
            mean=spread_mean,
            std=spread_std,
            z_score=z_score,
            hurst_exponent=hurst,
            adf_result=adf_result
        )


def run_comprehensive_tests(
    y: pd.Series,
    x: pd.Series,
    significance_level: float = 0.05
) -> Dict[str, Any]:
    """
    Run all statistical tests for pairs trading analysis.

    Args:
        y: First price series (e.g., Axis Bank)
        x: Second price series (e.g., Nifty Bank)
        significance_level: Significance level for tests

    Returns:
        Dictionary with all test results
    """
    stats_tests = StatisticalTests(significance_level)
    spread_construction = SpreadConstruction(significance_level)

    results = {
        'cointegration': {},
        'stationarity': {},
        'spread_analysis': {}
    }

    # Cointegration tests
    logger.info("Running Engle-Granger cointegration test...")
    results['cointegration']['engle_granger'] = stats_tests.engle_granger_test(y, x)

    logger.info("Running Johansen cointegration test...")
    combined_data = pd.concat([y, x], axis=1).dropna()
    results['cointegration']['johansen'] = stats_tests.johansen_test(combined_data)

    # Stationarity tests on original series
    logger.info("Running stationarity tests on original series...")
    results['stationarity']['y_adf'] = stats_tests.adf_test(y)
    results['stationarity']['x_adf'] = stats_tests.adf_test(x)
    results['stationarity']['y_kpss'] = stats_tests.kpss_test(y)
    results['stationarity']['x_kpss'] = stats_tests.kpss_test(x)

    # Spread analysis with different methods
    logger.info("Analyzing spread with different methods...")
    for method in ['ols', 'rolling', 'kalman']:
        try:
            results['spread_analysis'][method] = spread_construction.analyze_spread(
                y, x, method=method
            )
            logger.info(f"  {method}: half_life={results['spread_analysis'][method].half_life:.2f}")
        except Exception as e:
            logger.warning(f"  {method}: Failed - {e}")

    return results


if __name__ == "__main__":
    # Test with sample data
    import sys
    sys.path.append(str(Path(__file__).parent.parent))

    from src.data_loader import DataLoader

    loader = DataLoader()
    data = loader.prepare_strategy_data(start_date="2019-01-01")

    y = data['axis_log_price']
    x = data['bank_log_price']

    results = run_comprehensive_tests(y, x)

    print("\n=== Cointegration Results ===")
    eg = results['cointegration']['engle_granger']
    print(f"Engle-Granger: stat={eg.test_statistic:.4f}, p-value={eg.p_value:.4f}")
    print(f"  Cointegrated: {eg.is_cointegrated}")

    print("\n=== Spread Analysis ===")
    for method, analysis in results['spread_analysis'].items():
        print(f"\n{method.upper()}:")
        print(f"  Half-life: {analysis.half_life:.2f} days")
        print(f"  Hurst exponent: {analysis.hurst_exponent:.3f}")
        print(f"  ADF p-value: {analysis.adf_result.p_value:.4f}")
