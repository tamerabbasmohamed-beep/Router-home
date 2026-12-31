"""All the rules the bot follows. Change numbers here, then re-run the backtest."""
from dataclasses import dataclass, replace


# The only things the bot may ever buy: US stock funds screened for Sharia compliance by
# their own Sharia advisers. Real fund shares, no forex, CFDs, options or leveraged funds.
APPROVED = {
    "SPUS": "SP Funds S&P 500 Sharia Industry Exclusions ETF",
    "HLAL": "Wahed FTSE USA Shariah ETF",
}


@dataclass(frozen=True)
class Config:
    symbols: tuple[str, ...] = ("SPUS", "HLAL")
    # "trend": slow trades of weeks or months: hold while the price is above its average
    # "dip":   short trades of a few days: buy a sharp drop inside an uptrend, sell the bounce
    strategy: str = "trend"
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

    def __post_init__(self):
        if not 0 < self.max_position <= 1 or not 0 < self.max_exposure <= 1:
            raise ValueError("the bot may not invest more than the account holds")


CONFIG = Config()

# "slow" is the bot's main way of trading: few trades, small amounts. "short" is kept
# for comparison in the backtest and only trades if asked for with --profile short.
PROFILES = {
    "slow": CONFIG,
    "short": replace(CONFIG, strategy="dip"),
}
