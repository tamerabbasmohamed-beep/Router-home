"""Virtual gold account: the bot's rules applied to gold, as alerts only.

Nothing here can place an order. The account is replayed from its start date on every run, so
there is no saved state. Prices are COMEX gold futures turned into riyals per gram of 24K; a
bank's own price can differ a little.
"""
import argparse
from dataclasses import dataclass, field, replace
from datetime import datetime

import pandas as pd

from .backtest import load_prices, stats
from .config import CONFIG, Config
from .run import NEW_YORK, finished_days
from .strategy import order_size, target_positions, trend_positions

SYMBOL = "GC=F"
SAR_PER_GRAM = 3.75 / 31.1035       # dollars per ounce to riyals per gram (the riyal is pegged)
COST = 0.00986                      # half the bank's gap: sold at 434.72, bought at 426.23 (2026-12-31)
# Gold has its own numbers because every adjustment costs the bank's gap: a slower trend, and
# far fewer adjustments. Chosen on 1992-2008 out of 288 combinations, then checked on 2009-2026.
GOLD = replace(CONFIG, symbols=(SYMBOL,), max_position=1.0, core_share=0.25, sma_days=300, band=0.03,
               rebalance_step=0.50)


@dataclass
class Account:
    cash: float
    grams: float = 0.0
    value: float = 0.0              # everything, with gold at the middle price
    peak: float = 0.0
    halted: bool = False            # the loss limit was hit
    paused: bool = False            # lost too much in one day: no buys
    trades: list = field(default_factory=list)
    curve: list = field(default_factory=list)


def next_order(a: Account, want: float, price: float, cfg: Config) -> float:
    """Riyals to buy (positive) or sell (negative) after a day that closed at this price."""
    held = a.grams * price
    if a.halted:
        return -held
    change = order_size(want, held, a.value, cfg)
    return 0.0 if change > 0 and a.paused else min(change, a.cash)


def replay(close: pd.Series, want: pd.Series, trend: pd.Series, cfg: Config, money: float) -> Account:
    """Decide on one day's close and trade at the next day's close, paying the bank's gap.

    After the loss limit sold everything, buying starts again once the trend is up, and the
    limit then counts from the account's value on that day.
    """
    a = Account(cash=money, value=money, peak=money, curve=[money])
    for i in range(1, len(close)):
        price = float(close.iloc[i])
        order = next_order(a, float(want.iloc[i - 1]), float(close.iloc[i - 1]), cfg)
        if order > 1e-9:
            grams = order * (1 - COST) / price
            a.cash, a.grams = a.cash - order, a.grams + grams
            a.trades.append((close.index[i].date(), "buy", grams, order))
        elif order < -1e-9:
            everything = order <= -a.grams * float(close.iloc[i - 1])
            grams = a.grams if everything else min(a.grams, -order / price)
            riyals = grams * price * (1 - COST)
            a.cash, a.grams = a.cash + riyals, a.grams - grams
            a.trades.append((close.index[i].date(), "sell", grams, riyals))
        value = a.cash + a.grams * price
        a.paused = value <= a.value * (1 - cfg.max_daily_loss)
        a.value, a.peak = value, max(a.peak, value)
        a.halted = a.halted or value <= a.peak * (1 - cfg.max_drawdown)
        if a.halted and not a.grams and trend.iloc[i]:
            a.halted, a.peak = False, value
        a.curve.append(value)
    return a


def signals(prices: pd.DataFrame, cfg: Config) -> tuple[pd.Series, pd.Series]:
    return target_positions(prices, cfg), trend_positions(prices["close"], cfg.sma_days, cfg.band)


def alert(prices: pd.DataFrame, start: str, money: float, now: datetime, cfg: Config = GOLD) -> str:
    prices = finished_days(prices, now)
    day = prices.index[-1].date()
    if (now.date() - day).days > cfg.max_data_age_days:
        raise RuntimeError(f"last gold price is from {day}, too old to use")
    if len(prices.loc[:start]) <= cfg.sma_days:
        raise ValueError(f"need more than {cfg.sma_days} days of prices before {start}")
    if prices.loc[start:].empty:
        raise ValueError(f"no finished trading day since {start}")
    close = prices["close"].loc[start:] * SAR_PER_GRAM
    want, trend = (s.loc[start:] for s in signals(prices, cfg))
    a, price = replay(close, want, trend, cfg, money), float(close.iloc[-1])
    order = next_order(a, float(want.iloc[-1]), price, cfg)
    average = float(prices["close"].rolling(cfg.sma_days).mean().iloc[-1]) * SAR_PER_GRAM
    if order > 0:
        head = f"تنبيه شراء (وهمي): حوالي {order * (1 - COST) / price:.1f} جرام بمبلغ {order:,.0f} ريال"
    elif order < 0:
        head = f"تنبيه بيع (وهمي): حوالي {-order / price:.1f} جرام"
    else:
        head = "لا يوجد تنبيه اليوم"
    if a.halted:
        head += "\nالحساب الوهمي نزل 20% من أعلى قيمة، والبوت متوقف عن الشراء لحد ما الاتجاه يطلع"
    hold = money * (1 - COST) * price / float(close.iloc[min(1, len(close) - 1)])
    return "\n".join([
        head,
        f"إغلاق {day}: {price:.2f} ريال للجرام، ومتوسط {cfg.sma_days} يوم {average:.2f}",
        f"الحساب الوهمي: {a.value:,.0f} ريال ({a.grams:.1f} جرام و{a.cash:,.0f} كاش)، من {len(a.trades)} عملية",
        f"لو اشتريت بالمبلغ كله من الأول واحتفظت: {hold:,.0f} ريال",
    ])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", help="first day of the virtual account, YYYY-MM-DD")
    p.add_argument("--money", type=float, default=10_000, help="virtual riyals to start with")
    p.add_argument("--backtest", action="store_true", help="compare with holding since 2002 instead")
    args = p.parse_args(argv)
    prices = load_prices(SYMBOL)
    if args.backtest:
        close = prices["close"].loc["2002":]
        rules = {"the bot": GOLD, "the stock bot's numbers": replace(CONFIG, symbols=(SYMBOL,), max_position=1.0)}
        curves = {"buy and hold": close}
        for name, cfg in rules.items():
            want, trend = (s.loc["2002":] for s in signals(prices, cfg))
            curves[name] = pd.Series(replay(close, want, trend, cfg, 1.0).curve, index=close.index)
        for name, curve in curves.items():
            r = stats(curve)
            print(f"{name:<24}{r['cagr']:>7.1%} a year, worst fall {-r['max_dd']:.0%}")
        return
    if not args.start:
        p.error("--start is needed")
    print(alert(prices, args.start, args.money, datetime.now(NEW_YORK)))


if __name__ == "__main__":
    main()
