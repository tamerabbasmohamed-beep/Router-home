"""All the rules the bot follows. Change numbers here, then re-run the backtest."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    symbols: tuple[str, ...] = ("SPY", "QQQ", "IWM", "DIA")  # broad US index funds
    # "dip":   short trades of a few days: buy a sharp drop inside an uptrend, sell the bounce
    # "trend": slow trades of weeks or months: hold while the price is above its average
    strategy: str = "dip"
    sma_days: int = 200          # trend = average close of the last 200 trading days
    rsi_buy: float = 10.0        # dip: buy when the 2-day RSI (0-100) falls below this
    exit_days: int = 5           # dip: sell when the price is back above its 5-day average
    band: float = 0.01           # trend: price must cross the average by 1% before we act

    # Risk limits, as shares of the account
    max_position: float = 0.10   # in one fund
    max_exposure: float = 0.20   # in all funds together
    stop_atr: float = 0.0        # sell a trade that closes this many average daily ranges below
                                 # its entry; 0 = off
    max_daily_loss: float = 0.02  # no new buys after a day that loses this much
    max_drawdown: float = 0.20   # sell everything and stop after this fall from the peak
    max_data_age_days: int = 5   # refuse to trade on prices older than this
    min_order_usd: float = 10.0


CONFIG = Config()

# Two bots to compare side by side, each on its own paper account. Both may invest
# at most 20% in total, so the difference comes from the rules, not from the size.
PROFILES = {
    "short": CONFIG,
    "slow": replace(CONFIG, strategy="trend", max_position=0.05),
}
