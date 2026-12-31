"""The two sets of trading rules. Each uses only prices up to the day it decides on."""
import pandas as pd

from .config import Config


def trend_positions(close: pd.Series, sma_days: int, band: float) -> pd.Series:
    """1 = hold, 0 = cash, one value per day, using only data up to that day.

    Between the two bands the previous decision is kept, which avoids buying
    and selling repeatedly when the price hovers around the average.
    """
    sma = close.rolling(sma_days).mean()
    signal = pd.Series(float("nan"), index=close.index)
    signal[close > sma * (1 + band)] = 1.0
    signal[close < sma * (1 - band)] = 0.0
    return signal.ffill().fillna(0.0).astype(int)


def rsi(close: pd.Series, days: int = 2) -> pd.Series:
    """0-100 score of recent moves; a very low value means a sharp short-term drop."""
    move = close.diff()
    gain = move.clip(lower=0).ewm(alpha=1 / days, adjust=False).mean()
    loss = (-move.clip(upper=0)).ewm(alpha=1 / days, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def dip_positions(close: pd.Series, sma_days: int, rsi_buy: float, exit_days: int) -> pd.Series:
    """Buy a sharp drop inside an uptrend; sell when the price recovers."""
    signal = pd.Series(float("nan"), index=close.index)
    signal[(rsi(close) < rsi_buy) & (close > close.rolling(sma_days).mean())] = 1.0
    signal[close > close.rolling(exit_days).mean()] = 0.0
    return signal.ffill().fillna(0.0).astype(int)


def target_positions(close: pd.Series, cfg: Config) -> pd.Series:
    if cfg.strategy == "dip":
        return dip_positions(close, cfg.sma_days, cfg.rsi_buy, cfg.exit_days)
    if cfg.strategy == "trend":
        return trend_positions(close, cfg.sma_days, cfg.band)
    raise ValueError(f"unknown strategy {cfg.strategy!r}")


def analyse(close: pd.Series, cfg: Config) -> dict:
    if len(close) < cfg.sma_days + 1:
        raise ValueError(f"need more than {cfg.sma_days} days of prices, got {len(close)}")
    sma = float(close.rolling(cfg.sma_days).mean().iloc[-1])
    price = float(close.iloc[-1])
    return {
        "date": close.index[-1].date(),
        "price": price,
        "average": sma,
        "distance": price / sma - 1,
        "rsi": float(rsi(close).iloc[-1]),
        "target": int(target_positions(close, cfg).iloc[-1]),
    }
