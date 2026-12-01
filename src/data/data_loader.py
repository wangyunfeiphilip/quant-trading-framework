"""Market data loading, cleaning, adjustment, and feature construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from datetime import time
import inspect
import logging
import threading
import time as time_module

import numpy as np
import pandas as pd
import pandas_market_calendars as market_calendars

try:
    import yfinance as yf
except ImportError:  # pragma: no cover - exercised only in minimal envs
    yf = None

from indicators.technical_indicators import bollinger_bands, ema, macd, rsi, sma

LOGGER = logging.getLogger(__name__)

DEFAULT_TICKERS = (
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "AVGO",
    "JPM",
    "V",
    "MA",
    "UNH",
    "LLY",
    "JNJ",
    "XOM",
    "WMT",
    "PG",
    "HD",
    "COST",
    "ABBV",
    "MRK",
    "KO",
    "PEP",
    "BAC",
    "NFLX",
    "ADBE",
    "CRM",
    "ORCL",
    "CSCO",
    "AMD",
    "QCOM",
    "TXN",
    "TMO",
    "ABT",
    "ACN",
    "MCD",
    "NKE",
    "DIS",
    "IBM",
    "GE",
    "CAT",
    "HON",
    "UPS",
    "LOW",
    "GS",
    "MS",
    "CVX",
    "COP",
    "AMGN",
    "LIN",
    "SPY",
)
PRICE_COLUMNS = ("open", "high", "low", "close", "adj_close", "volume")
YFINANCE_DOWNLOAD_TIMEOUT = 30
YFINANCE_INFO_TIMEOUT = 15


@dataclass(frozen=True)
class MarketDataConfig:
    """Configuration for reproducible equity data builds."""

    tickers: tuple[str, ...] = DEFAULT_TICKERS
    start: str = "2015-01-01"
    end: str = "2026-12-31"
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    abnormal_return_threshold: float = 0.50


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "Date": "date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Adj_Close": "adj_close",
        "Volume": "volume",
        "Dividends": "dividends",
        "Stock Splits": "stock_splits",
        "Stock_Splits": "stock_splits",
    }
    out = frame.rename(columns=rename_map).copy()
    out.columns = [str(col).strip().lower().replace(" ", "_") for col in out.columns]
    return out


def _download_to_long_frame(downloaded: pd.DataFrame, tickers: tuple[str, ...]) -> pd.DataFrame:
    if downloaded.empty:
        return pd.DataFrame(columns=("date", "ticker", *PRICE_COLUMNS))

    records = []
    if isinstance(downloaded.columns, pd.MultiIndex):
        level_zero = set(map(str, downloaded.columns.get_level_values(0)))
        level_one = set(map(str, downloaded.columns.get_level_values(1)))
        ticker_first = any(ticker in level_zero for ticker in tickers)

        for ticker in tickers:
            try:
                if ticker_first:
                    if ticker not in level_zero:
                        LOGGER.warning("No market data returned for %s", ticker)
                        continue
                    one = downloaded[ticker].copy()
                else:
                    if ticker not in level_one:
                        LOGGER.warning("No market data returned for %s", ticker)
                        continue
                    one = downloaded.xs(ticker, axis=1, level=1).copy()
            except KeyError:
                LOGGER.warning("Could not parse market data returned for %s", ticker)
                continue
            one = one.reset_index()
            one["ticker"] = ticker
            records.append(_normalize_columns(one))
    else:
        one = downloaded.reset_index()
        one["ticker"] = tickers[0]
        records.append(_normalize_columns(one))

    return pd.concat(records, ignore_index=True, sort=False) if records else pd.DataFrame(columns=("date", "ticker", *PRICE_COLUMNS))


def download_price_data(
    tickers: tuple[str, ...] | list[str] = DEFAULT_TICKERS,
    start: str = "2015-01-01",
    end: str = "2026-12-31",
    raw_dir: str | Path | None = "data/raw",
) -> pd.DataFrame:
    """Download OHLCV and corporate-action data from yfinance.

    Prices are requested with `auto_adjust=False` so adjusted and unadjusted
    fields remain available for split and dividend-aware research.
    """

    if yf is None:
        raise ImportError("yfinance is required. Install project requirements first.")

    ticker_tuple = tuple(tickers)
    LOGGER.info("Downloading price data for %s from %s to %s", ticker_tuple, start, end)
    download_kwargs = {
        "tickers": list(ticker_tuple),
        "start": start,
        "end": end,
        "auto_adjust": False,
        "actions": True,
        "group_by": "ticker",
        "progress": False,
        "threads": True,
    }
    try:
        if "timeout" in inspect.signature(yf.download).parameters:
            download_kwargs["timeout"] = YFINANCE_DOWNLOAD_TIMEOUT
    except (TypeError, ValueError):
        LOGGER.warning("Could not inspect yfinance.download timeout support")

    try:
        downloaded = yf.download(**download_kwargs)
    except Exception as exc:  # pragma: no cover - network/provider edge
        if is_yahoo_rate_limit_error(exc):
            raise
        LOGGER.warning("Could not download market data for %s: %s", ticker_tuple, exc)
        return pd.DataFrame(columns=("date", "ticker", *PRICE_COLUMNS))
    long_frame = _download_to_long_frame(downloaded, ticker_tuple)

    # yfinance's parallel batch can occasionally lose one symbol to a shared
    # SQLite cookie-cache lock. Retry only missing symbols without parallelism.
    present = set(long_frame.loc[long_frame["close"].notna(), "ticker"]) if not long_frame.empty else set()
    for ticker in set(ticker_tuple) - present:
        long_frame = long_frame.loc[long_frame["ticker"].ne(ticker)].copy()
        for attempt in range(2):
            if attempt:
                time_module.sleep(2)
            try:
                single = yf.download(**{**download_kwargs, "tickers": [ticker], "threads": False})
            except Exception as exc:
                if is_yahoo_rate_limit_error(exc):
                    raise
                LOGGER.warning("Retry %s for %s failed: %s", attempt + 1, ticker, exc)
                continue
            recovered = _download_to_long_frame(single, (ticker,))
            if not recovered.empty and "close" in recovered and recovered["close"].notna().any():
                long_frame = pd.concat([long_frame, recovered], ignore_index=True)
                break

    if raw_dir is not None:
        raw_path = Path(raw_dir)
        raw_path.mkdir(parents=True, exist_ok=True)
        for ticker, group in long_frame.groupby("ticker", sort=False):
            group.to_csv(raw_path / f"{ticker}.csv", index=False)

    return long_frame


def is_yahoo_rate_limit_error(error: BaseException) -> bool:
    """Recognize provider throttling across yfinance versions and HTTP clients."""

    if error.__class__.__name__ == "YFRateLimitError":
        return True
    status_code = getattr(error, "status_code", None)
    if status_code == 429:
        return True
    message = str(error).lower()
    return "too many requests" in message or "rate limited" in message or "status code 429" in message


def fetch_live_ticker_quote(ticker: str, timeout: float = 30) -> dict[str, object]:
    """Fetch one lightweight quote window without writing any market-data files."""

    if yf is None:
        raise ImportError("yfinance is required. Install project requirements first.")

    ticker_client = yf.Ticker(ticker)
    recent = ticker_client.history(
        period="1d",
        interval="1m",
        prepost=False,
        actions=False,
        auto_adjust=False,
        timeout=timeout,
    )
    if recent.empty:
        recent = ticker_client.history(
            period="5d",
            interval="1d",
            prepost=False,
            actions=False,
            auto_adjust=False,
            timeout=timeout,
        )
    if recent.empty:
        raise ValueError("data provider returned no live quote rows")

    price_column = "Close" if "Close" in recent.columns else "close"
    if price_column not in recent.columns:
        raise ValueError("data provider returned no close price")
    prices = pd.to_numeric(recent[price_column], errors="coerce").dropna()
    if prices.empty:
        raise ValueError("data provider returned no usable close price")

    timestamp = pd.Timestamp(prices.index[-1])
    return {
        "price": float(prices.iloc[-1]),
        "market_data_timestamp": timestamp.isoformat(),
    }


def fetch_ticker_history(
    ticker: str,
    start: str,
    end: str,
    timeout: float = 30,
) -> pd.DataFrame:
    """Fetch one ticker's historical base directly so provider errors propagate."""

    if yf is None:
        raise ImportError("yfinance is required. Install project requirements first.")

    history = yf.Ticker(ticker).history(
        start=start,
        end=end,
        prepost=False,
        actions=True,
        auto_adjust=False,
        timeout=timeout,
    )
    if history.empty:
        return pd.DataFrame(columns=("date", "ticker", *PRICE_COLUMNS))
    frame = history.reset_index()
    frame["ticker"] = ticker
    return _normalize_columns(frame)


def clean_price_data(
    data: pd.DataFrame,
    abnormal_return_threshold: float = 0.50,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Clean OHLCV records and create split-adjusted price fields."""

    if data.empty:
        raise ValueError("price data is empty")

    frame = _normalize_columns(data)
    required = {"date", "ticker", "open", "high", "low", "close", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")

    frame["date"] = pd.to_datetime(frame["date"], utc=False).dt.tz_localize(None)
    frame["ticker"] = frame["ticker"].astype(str).str.upper()
    frame = frame.dropna(subset=["date", "ticker"])
    frame = frame.drop_duplicates(subset=["date", "ticker"], keep="last")
    frame = frame.sort_values(["ticker", "date"]).reset_index(drop=True)

    for column in ("open", "high", "low", "close", "adj_close", "volume", "dividends", "stock_splits"):
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    price_cols = ["open", "high", "low", "close", "adj_close"]
    # Forward-fill only. Backfilling a missing historical quote would copy a
    # future observation into the past and contaminate a backtest.
    for column in price_cols:
        frame[column] = frame.groupby("ticker")[column].ffill()
    frame["volume"] = frame["volume"].fillna(0).clip(lower=0)
    frame["dividends"] = frame["dividends"].fillna(0)
    frame["stock_splits"] = frame["stock_splits"].fillna(0)
    frame["adj_close"] = frame["adj_close"].fillna(frame["close"])
    frame = frame.dropna(subset=["open", "high", "low", "close", "adj_close"]).copy()

    adjustment_factor = frame["adj_close"].div(frame["close"]).replace([np.inf, -np.inf], np.nan)
    # Forward-fill only. Backfilling a later corporate-action factor would
    # leak future split/dividend information into earlier observations.
    adjustment_factor = adjustment_factor.groupby(frame["ticker"]).ffill().fillna(1.0)
    frame["adjustment_factor"] = adjustment_factor

    for column in ("open", "high", "low", "close"):
        frame[f"adjusted_{column}"] = frame[column] * frame["adjustment_factor"]
    frame["adjusted_close"] = frame["adj_close"]

    frame["daily_return"] = frame.groupby("ticker")["adjusted_close"].pct_change()
    frame["abnormal_return_flag"] = frame["daily_return"].abs() > abnormal_return_threshold
    frame["clean_daily_return"] = frame["daily_return"].clip(
        lower=-abnormal_return_threshold,
        upper=abnormal_return_threshold,
    )
    frame["split_flag"] = frame["stock_splits"].fillna(0).ne(0)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, index=False)

    return frame.reset_index(drop=True)


def generate_data_quality_report(
    data: pd.DataFrame,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Summarize missing values, duplicates, abnormal prices, and date coverage."""

    frame = _normalize_columns(data)
    if "date" not in frame.columns or "ticker" not in frame.columns:
        raise ValueError("data quality report requires date and ticker columns")

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["ticker"] = frame["ticker"].astype(str).str.upper()
    price_cols = [col for col in ("open", "high", "low", "close", "adj_close", "adjusted_close") if col in frame]

    rows = []
    for ticker, group in frame.groupby("ticker", sort=True):
        abnormal_count = 0
        if "abnormal_return_flag" in group.columns:
            abnormal_count = int(group["abnormal_return_flag"].fillna(False).sum())
        elif "adjusted_close" in group.columns:
            abnormal_count = int(group["adjusted_close"].pct_change().abs().gt(0.50).sum())

        rows.append(
            {
                "ticker": ticker,
                "rows": int(len(group)),
                "start_date": group["date"].min(),
                "end_date": group["date"].max(),
                "duplicate_records": int(group.duplicated(["date", "ticker"]).sum()),
                "missing_price_values": int(group[price_cols].isna().sum().sum()) if price_cols else 0,
                "invalid_dates": int(group["date"].isna().sum()),
                "non_positive_prices": int((group[price_cols] <= 0).sum().sum()) if price_cols else 0,
                "abnormal_price_moves": abnormal_count,
            }
        )

    report = pd.DataFrame(rows)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(out, index=False)
    return report


def load_fundamental_features(tickers: tuple[str, ...] | list[str]) -> pd.DataFrame:
    """Load fundamental snapshot features from yfinance metadata."""

    rows: list[dict[str, object]] = []
    for ticker in tickers:
        info: dict[str, object] = {}
        if yf is not None:
            result: list[dict[str, object]] = []

            def fetch_info() -> None:
                try:
                    result.append(yf.Ticker(ticker).info or {})
                except Exception as exc:  # pragma: no cover - network/provider edge
                    LOGGER.warning("Could not load fundamentals for %s: %s", ticker, exc)

            worker = threading.Thread(target=fetch_info, daemon=True)
            worker.start()
            worker.join(YFINANCE_INFO_TIMEOUT)
            if worker.is_alive():
                LOGGER.warning("Timed out loading fundamentals for %s", ticker)
            elif result:
                info = result[0]

        rows.append(
            {
                "ticker": str(ticker).upper(),
                "pe_ratio": info.get("trailingPE", np.nan),
                "pb_ratio": info.get("priceToBook", np.nan),
                "market_cap": info.get("marketCap", np.nan),
                "roe": info.get("returnOnEquity", np.nan),
                "revenue_growth": info.get("revenueGrowth", np.nan),
            }
        )
    return pd.DataFrame(rows)


def add_technical_features(price_data: pd.DataFrame) -> pd.DataFrame:
    """Add return, volatility, moving-average, RSI, MACD, and band features."""

    frames = []
    for ticker, group in price_data.sort_values(["ticker", "date"]).groupby("ticker", sort=False):
        g = group.copy()
        close = g["adjusted_close"].astype(float)
        ret = close.pct_change()

        g["daily_return"] = ret
        g["volatility_21d"] = ret.rolling(21, min_periods=10).std() * np.sqrt(252)
        g["sma_20"] = sma(close, 20)
        g["sma_60"] = sma(close, 60)
        g["ema_20"] = ema(close, 20)
        g["rsi_14"] = rsi(close, 14)

        macd_frame = macd(close)
        g["macd"] = macd_frame["macd"]
        g["macd_signal"] = macd_frame["signal"]
        g["macd_histogram"] = macd_frame["histogram"]

        bands = bollinger_bands(close, window=20, num_std=2.0)
        g["bb_middle"] = bands["middle"]
        g["bb_upper"] = bands["upper"]
        g["bb_lower"] = bands["lower"]
        g["zscore_20"] = bands["zscore"]

        g["return_21d"] = close.pct_change(21)
        g["return_63d"] = close.pct_change(63)
        g["return_126d"] = close.pct_change(126)
        g["future_21d_return"] = close.shift(-21).div(close).sub(1.0)
        g["ticker"] = ticker
        frames.append(g)

    return pd.concat(frames, ignore_index=True, sort=False)


def create_feature_dataset(
    clean_data: pd.DataFrame,
    fundamentals: pd.DataFrame | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Create the model-ready feature dataset from clean price data."""

    features = add_technical_features(clean_data)
    if fundamentals is not None and not fundamentals.empty:
        fund = fundamentals.copy()
        fund["ticker"] = fund["ticker"].astype(str).str.upper()
        features = features.merge(fund, on="ticker", how="left")

    features = features.sort_values(["date", "ticker"]).reset_index(drop=True)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(out, index=False)

    return features


def expected_latest_market_date(today: str | pd.Timestamp | None = None) -> pd.Timestamp:
    """Return the latest US equity daily bar that should be available locally.

    Before the regular US close plus a short data-provider buffer, yesterday's
    business day is the latest complete daily candle. After that buffer, the
    current business day should be present.
    """

    current = pd.Timestamp.now(tz="America/Los_Angeles") if today is None else pd.Timestamp(today)
    if current.tzinfo is not None:
        current = current.tz_convert("America/Los_Angeles").tz_localize(None)

    cutoff = current.normalize()
    if current.time() < time(14, 0):
        cutoff -= pd.Timedelta(days=1)
    sessions = market_calendars.get_calendar("NYSE").valid_days(
        start_date=cutoff - pd.Timedelta(days=14), end_date=cutoff
    )
    return sessions[-1].tz_localize(None).normalize()


def next_yfinance_end_date(today: str | pd.Timestamp | None = None) -> str:
    """Return a yfinance end date that includes the current calendar day when available."""

    current = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today).normalize()
    return (current + pd.DateOffset(days=1)).strftime("%Y-%m-%d")


def latest_market_date(data: pd.DataFrame) -> pd.Timestamp | None:
    """Return the most recent market date in a price or feature frame."""

    if data.empty or "date" not in data.columns:
        return None
    dates = pd.to_datetime(data["date"], errors="coerce").dropna()
    if dates.empty:
        return None
    return dates.max().normalize()


def market_dataset_is_stale(data: pd.DataFrame, today: str | pd.Timestamp | None = None) -> bool:
    """Check whether local market data is older than the latest closed business day."""

    latest = latest_market_date(data)
    if latest is None:
        return True
    return latest < expected_latest_market_date(today)


def build_market_dataset(config: MarketDataConfig = MarketDataConfig()) -> pd.DataFrame:
    """Run the full data pipeline and save raw, clean, and feature datasets."""

    raw = download_price_data(config.tickers, config.start, config.end, config.raw_dir)
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    clean = clean_price_data(
        raw,
        abnormal_return_threshold=config.abnormal_return_threshold,
        output_path=config.processed_dir / "clean_stock_data.csv",
    )
    generate_data_quality_report(clean, output_path=config.processed_dir / "data_quality_report.csv")
    fundamentals = load_fundamental_features(config.tickers)
    fundamentals.to_csv(config.processed_dir / "fundamental_features.csv", index=False)
    return create_feature_dataset(
        clean,
        fundamentals=fundamentals,
        output_path=config.processed_dir / "feature_dataset.csv",
    )
