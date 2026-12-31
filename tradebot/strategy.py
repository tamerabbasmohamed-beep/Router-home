"""The trading rules. Each uses only prices up to the day it decides on."""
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


def calm_share(close: pd.Series, vol_target: float, vol_days: int) -> pd.Series:
    """1 in calm markets, less when yearly price swings exceed the target. Never above 1."""
    swings = close.pct_change().rolling(vol_days).std() * 252 ** 0.5
    return (vol_target / swings).clip(upper=1.0).fillna(0.0)


def order_size(want: float, held: float, equity: float, cfg: Config) -> float:
    """Dollars to buy (positive) or sell (negative); -held means sell everything."""
    if not want:
        return -held
    goal = want * cfg.max_position * equity
    if not held:
        return goal
    change = goal - held
    enough = cfg.rebalance_step and abs(change) >= cfg.rebalance_step * cfg.max_position * equity
    return change if enough else 0.0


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


def average_range(prices: pd.DataFrame, days: int = 14) -> pd.Series:
    """How far the price normally moves in a day (ATR)."""
    prev = prices["close"].shift()
    spans = [prices["high"] - prices["low"], (prices["high"] - prev).abs(), (prices["low"] - prev).abs()]
    return pd.concat(spans, axis=1).max(axis=1).ewm(alpha=1 / days, adjust=False).mean()


def apply_stop(signal: pd.Series, prices: pd.DataFrame, stop_atr: float) -> pd.Series:
    """End a trade that closes too far below its entry, and wait for a fresh signal to re-enter.

    The entry is the open after the signal, which is when the bot's order fills.
    """
    want, out = signal.to_numpy(), signal.to_numpy().copy()
    opens, closes = prices["open"].to_numpy(), prices["close"].to_numpy()
    width = (average_range(prices) * stop_atr).to_numpy()
    level, stopped = None, False
    for i in range(len(want)):
        if not want[i]:
            level, stopped = None, False
        elif i == 0 or not want[i - 1]:
            continue  # signal day: the order fills at the next open
        else:
            if level is None:
                level = opens[i] - width[i - 1]
            stopped = stopped or closes[i] < level
            out[i] = 0 if stopped else 1
    return pd.Series(out, index=signal.index)


def target_positions(prices: pd.DataFrame, cfg: Config) -> pd.Series:
    """Share of max_position to hold, 0 to 1. prices needs open, high, low and close columns."""
    if cfg.strategy == "core":
        trend = trend_positions(prices["close"], cfg.sma_days, cfg.band)
        share = cfg.core_share + (1 - cfg.core_share) * trend
        return share * calm_share(prices["close"], cfg.vol_target, cfg.vol_days)
    if cfg.strategy == "dip":
        signal = dip_positions(prices["close"], cfg.sma_days, cfg.rsi_buy, cfg.exit_days)
    elif cfg.strategy == "trend":
        signal = trend_positions(prices["close"], cfg.sma_days, cfg.band)
    else:
        raise ValueError(f"unknown strategy {cfg.strategy!r}")
    return apply_stop(signal, prices, cfg.stop_atr) if cfg.stop_atr else signal


def analyse(prices: pd.DataFrame, cfg: Config) -> dict:
    close = prices["close"]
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
        "target": float(target_positions(prices, cfg).iloc[-1]),
    }
