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
    # "core":  the bot. Keep half invested, hold the other half only while the price is above
    #          its average, and shrink both when prices swing a lot
    # "trend": hold everything while the price is above its average, otherwise nothing
    # "dip":   short trades of a few days: buy a sharp drop inside an uptrend, sell the bounce
    strategy: str = "core"
    sma_days: int = 200          # trend = average close of the last 200 trading days
    rsi_buy: float = 10.0        # dip: buy when the 2-day RSI (0-100) falls below this
    exit_days: int = 5           # dip: sell when the price is back above its 5-day average
    band: float = 0.01           # trend: price must cross the average by 1% before we act
    core_share: float = 0.5      # core: the half that does not depend on the average
    vol_target: float = 0.10     # core: shrink when yearly price swings are above 10%
    vol_days: int = 20           # core: swings are measured over the last 20 trading days
    rebalance_step: float = 0.10  # adjust a holding once it is off by 10% of max_position;
                                 # 0 = only buy and sell whole positions

    # Risk limits, as shares of the account
    max_position: float = 0.50   # in one fund
    max_exposure: float = 1.00   # in all funds together
    stop_atr: float = 0.0        # sell a trade that closes this many average daily ranges below
                                 # its entry; 0 = off
    max_daily_loss: float = 0.02  # no new buys after a day that loses this much
    max_drawdown: float = 0.20   # sell everything and stop after this fall from the peak
    max_data_age_days: int = 5   # refuse to trade on prices older than this
    min_order_usd: float = 10.0

    def __post_init__(self):
        if not 0 < self.max_position <= 1 or not 0 < self.max_exposure <= 1:
            raise ValueError("the bot may not invest more than the account holds")
        if not 0 <= self.core_share <= 1:
            raise ValueError("core_share must be between 0 and 1")


CONFIG = Config()

# "slow" is the bot. The other two are kept for comparison in the backtest and only trade
# if asked for with --profile.
PROFILES = {
    "slow": CONFIG,
    "trend": replace(CONFIG, strategy="trend", rebalance_step=0.0),
    "short": replace(CONFIG, strategy="dip", rebalance_step=0.0),
}
