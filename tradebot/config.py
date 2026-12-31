"""All the rules the bot follows. Change numbers here, then re-run the backtest."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    symbols: tuple[str, ...] = ("SPY",)  # fund that tracks the 500 largest US companies
    # "dip":   short trades of a few days: buy a sharp drop inside an uptrend, sell the bounce
    # "trend": slow trades of weeks or months: hold while the price is above its average
    strategy: str = "dip"
    sma_days: int = 200          # trend = average close of the last 200 trading days
    rsi_buy: float = 10.0        # dip: buy when the 2-day RSI (0-100) falls below this
    exit_days: int = 5           # dip: sell when the price is back above its 5-day average
    band: float = 0.01           # trend: price must cross the average by 1% before we act
    max_exposure: float = 0.20   # small positions: never invest more than this share of the account
    max_drawdown: float = 0.20   # sell everything and stop after a 20% fall from the peak
    max_data_age_days: int = 5   # refuse to trade on prices older than this
    min_order_usd: float = 10.0


CONFIG = Config()
