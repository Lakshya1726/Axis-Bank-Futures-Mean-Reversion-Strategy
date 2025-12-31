"""
Data Loader Module for Axis Bank Mean Reversion Strategy

This module handles data acquisition, cleaning, and preprocessing for the trading strategy.
Supports multiple data sources including Yahoo Finance and local CSV files.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from datetime import datetime, timedelta
import warnings
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration constants
CONFIG = {
    "AXIS_BANK_TICKER": "AXISBANK.NS",
    "NIFTY_BANK_TICKER": "^NSEBANK",
    "NIFTY_50_TICKER": "^NSEI",
    "DEFAULT_START_DATE": "2018-01-01",
    "DEFAULT_END_DATE": None,  # None means current date
    "MIN_DATA_POINTS": 500,
    "DATA_DIR": Path(__file__).parent.parent / "data"
}


class DataLoader:
    """
    Data loader class for fetching and processing financial data.

    Supports:
    - Yahoo Finance API for live data
    - Local CSV files for cached/historical data
    - Multiple instruments for pairs trading
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        cache_data: bool = True
    ):
        """
        Initialize the data loader.

        Args:
            data_dir: Directory for data storage. Defaults to CONFIG['DATA_DIR']
            cache_data: Whether to cache downloaded data to disk
        """
        self.data_dir = data_dir or CONFIG["DATA_DIR"]
        self.cache_data = cache_data
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def fetch_data(
        self,
        ticker: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for a given ticker.

        Args:
            ticker: Yahoo Finance ticker symbol
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            use_cache: Whether to use cached data if available

        Returns:
            DataFrame with OHLCV data and datetime index
        """
        start_date = start_date or CONFIG["DEFAULT_START_DATE"]
        end_date = end_date or datetime.now().strftime("%Y-%m-%d")

        cache_file = self.data_dir / f"{ticker.replace('^', '')}_{start_date}_{end_date}.csv"

        # Try to load from cache
        if use_cache and cache_file.exists():
            logger.info(f"Loading cached data for {ticker}")
            df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            return df

        # Fetch from Yahoo Finance
        logger.info(f"Fetching data for {ticker} from {start_date} to {end_date}")
        try:
            data = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                progress=False,
                auto_adjust=True
            )

            if data.empty:
                raise ValueError(f"No data returned for {ticker}")

            # Flatten multi-index columns if present
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            # Ensure proper column names
            data.columns = [col.lower() for col in data.columns]

            # Cache the data
            if self.cache_data:
                data.to_csv(cache_file)
                logger.info(f"Cached data to {cache_file}")

            return data

        except Exception as e:
            logger.error(f"Error fetching data for {ticker}: {e}")
            raise

    def load_axis_bank_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load Axis Bank stock data.

        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format

        Returns:
            DataFrame with Axis Bank OHLCV data
        """
        return self.fetch_data(
            CONFIG["AXIS_BANK_TICKER"],
            start_date,
            end_date
        )

    def load_nifty_bank_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load Nifty Bank Index data for pairs trading.

        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format

        Returns:
            DataFrame with Nifty Bank OHLCV data
        """
        return self.fetch_data(
            CONFIG["NIFTY_BANK_TICKER"],
            start_date,
            end_date
        )

    def load_pairs_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load data for both instruments in the pairs trade.

        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format

        Returns:
            Tuple of (axis_bank_data, nifty_bank_data) DataFrames
        """
        axis_data = self.load_axis_bank_data(start_date, end_date)
        bank_data = self.load_nifty_bank_data(start_date, end_date)

        # Align the data on common dates
        common_dates = axis_data.index.intersection(bank_data.index)

        if len(common_dates) < CONFIG["MIN_DATA_POINTS"]:
            raise ValueError(
                f"Insufficient common data points: {len(common_dates)}. "
                f"Minimum required: {CONFIG['MIN_DATA_POINTS']}"
            )

        axis_data = axis_data.loc[common_dates]
        bank_data = bank_data.loc[common_dates]

        logger.info(f"Loaded {len(common_dates)} common trading days")

        return axis_data, bank_data

    def prepare_strategy_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Prepare a combined DataFrame for strategy analysis.

        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format

        Returns:
            DataFrame with aligned price data for both instruments
        """
        axis_data, bank_data = self.load_pairs_data(start_date, end_date)

        # Create combined DataFrame
        combined = pd.DataFrame({
            'axis_open': axis_data['open'],
            'axis_high': axis_data['high'],
            'axis_low': axis_data['low'],
            'axis_close': axis_data['close'],
            'axis_volume': axis_data['volume'],
            'bank_open': bank_data['open'],
            'bank_high': bank_data['high'],
            'bank_low': bank_data['low'],
            'bank_close': bank_data['close'],
            'bank_volume': bank_data['volume']
        })

        # Add log prices for cointegration analysis
        combined['axis_log_price'] = np.log(combined['axis_close'])
        combined['bank_log_price'] = np.log(combined['bank_close'])

        # Add returns
        combined['axis_returns'] = combined['axis_close'].pct_change()
        combined['bank_returns'] = combined['bank_close'].pct_change()
        combined['axis_log_returns'] = combined['axis_log_price'].diff()
        combined['bank_log_returns'] = combined['bank_log_price'].diff()

        # Drop NaN values
        combined = combined.dropna()

        return combined


def validate_data(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate the quality of loaded data.

    Args:
        df: DataFrame to validate

    Returns:
        Dictionary with validation results
    """
    results = {
        'total_rows': len(df),
        'date_range': (df.index.min(), df.index.max()),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicates': df.index.duplicated().sum(),
        'zero_volume_days': (df['axis_volume'] == 0).sum() if 'axis_volume' in df else 0,
        'gaps': [],
        'is_valid': True
    }

    # Check for gaps in trading days (excluding weekends)
    date_diff = pd.Series(df.index).diff()
    large_gaps = date_diff[date_diff > timedelta(days=5)]
    results['gaps'] = [(df.index[i-1], df.index[i]) for i in large_gaps.index if i > 0]

    # Validation checks
    if results['total_rows'] < CONFIG["MIN_DATA_POINTS"]:
        results['is_valid'] = False
        results['validation_error'] = f"Insufficient data points: {results['total_rows']}"

    if results['duplicates'] > 0:
        results['is_valid'] = False
        results['validation_error'] = f"Duplicate dates found: {results['duplicates']}"

    return results


def compute_basic_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute basic statistics for the loaded data.

    Args:
        df: DataFrame with price data

    Returns:
        Dictionary with computed statistics
    """
    stats = {}

    for prefix in ['axis', 'bank']:
        close_col = f'{prefix}_close'
        returns_col = f'{prefix}_returns'

        if close_col in df.columns:
            stats[f'{prefix}_mean_price'] = df[close_col].mean()
            stats[f'{prefix}_std_price'] = df[close_col].std()
            stats[f'{prefix}_min_price'] = df[close_col].min()
            stats[f'{prefix}_max_price'] = df[close_col].max()

        if returns_col in df.columns:
            returns = df[returns_col].dropna()
            stats[f'{prefix}_mean_return'] = returns.mean()
            stats[f'{prefix}_std_return'] = returns.std()
            stats[f'{prefix}_skew'] = returns.skew()
            stats[f'{prefix}_kurtosis'] = returns.kurtosis()
            stats[f'{prefix}_annualized_vol'] = returns.std() * np.sqrt(252)

    # Correlation between instruments
    if 'axis_returns' in df.columns and 'bank_returns' in df.columns:
        stats['return_correlation'] = df['axis_returns'].corr(df['bank_returns'])
        stats['price_correlation'] = df['axis_close'].corr(df['bank_close'])

    return stats


if __name__ == "__main__":
    # Test the data loader
    loader = DataLoader()

    print("Loading Axis Bank and Nifty Bank data...")
    data = loader.prepare_strategy_data(start_date="2019-01-01")

    print(f"\nData shape: {data.shape}")
    print(f"\nDate range: {data.index.min()} to {data.index.max()}")
    print(f"\nColumns: {data.columns.tolist()}")

    # Validate data
    validation = validate_data(data)
    print(f"\nValidation results: {validation}")

    # Basic statistics
    stats = compute_basic_statistics(data)
    print(f"\nBasic statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
