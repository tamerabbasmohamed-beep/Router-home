"""Test the rules on past prices, with costs, against simply buying and holding.

Data: daily S&P 500 closes with dividends, a stand-in for the SPY fund.
Source: https://github.com/SteelCerberus/us-market-data (its author calls it
suitable for rough tests only). It is downloaded, not stored in this repository.
"""
import argparse
from dataclasses import replace

import pandas as pd

from .config import CONFIG, Config
from .strategy import target_positions

DATA_URL = "https://raw.githubusercontent.com/SteelCerberus/us-market-data/main/data/us_market_data.csv"


def load_prices(source: str = DATA_URL) -> pd.Series:
    df = pd.read_csv(source, usecols=["Date", "Adjusted Close"], parse_dates=["Date"], index_col="Date")
    return df["Adjusted Close"].dropna().sort_index()


def simulate(close: pd.Series, cfg: Config, cost: float, start: str, end: str | None = None):
    """Return (equity curve, gain of each closed trade after costs, loss-limit date or None).

    A signal from day t's close is filled at day t+1's close, so the test never
    trades on a price it has not seen. Idle cash earns nothing.
    """
    signal = target_positions(close, cfg).shift(1).fillna(0).loc[start:end]
    prices = close.loc[start:end]
    cash, shares, spent, peak, gains, halted = 1.0, 0.0, 0.0, 1.0, [], None
    curve = []
    sell_next = False
    for day, price, want in zip(prices.index, prices, signal):
        if shares and (want == 0 or sell_next):
            proceeds = shares * price * (1 - cost)
            gains.append(proceeds / spent - 1)
            cash, shares = cash + proceeds, 0.0
        elif not shares and want == 1 and not halted:
            spent = cfg.max_exposure * cash
            shares, cash = spent * (1 - cost) / price, cash - spent
        equity = cash + shares * price
        peak = max(peak, equity)
        if not halted and equity <= peak * (1 - cfg.max_drawdown):
            halted, sell_next = day.date(), True
        curve.append(equity)
    return pd.Series(curve, index=prices.index), gains, halted


def stats(curve: pd.Series) -> dict:
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    return {
        "growth": curve.iloc[-1] / curve.iloc[0],
        "cagr": (curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1,
        "max_dd": (curve / curve.cummax() - 1).min(),
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=DATA_URL)
    p.add_argument("--costs", type=float, nargs="+", default=[0.0, 0.0005, 0.001],
                   help="cost of each buy or sell, 0.001 = 0.1%%")
    args = p.parse_args(argv)
    close = load_prices(args.data)
    full = replace(CONFIG, max_exposure=1.0, max_drawdown=1.0)
    rows = {
        f"bot as configured ({CONFIG.strategy}, {CONFIG.max_exposure:.0%})": CONFIG,
        "dip, whole account": replace(full, strategy="dip"),
        "  same, buy below RSI 5": replace(full, strategy="dip", rsi_buy=5),
        "  same, buy below RSI 20": replace(full, strategy="dip", rsi_buy=20),
        "fast: 5-day trend, whole account": replace(full, strategy="trend", sma_days=5, band=0),
        "fast: 10-day trend, whole account": replace(full, strategy="trend", sma_days=10, band=0),
        "slow: 200-day trend, whole account": replace(full, strategy="trend"),
    }
    print(f"data: {close.index[0].date()} to {close.index[-1].date()}. Growth per year after costs; "
          "idle cash earns nothing.\nTrades, wins and worst fall are at the highest cost.")
    head = "".join(f"{f'cost {c:.2%}':>12}" for c in args.costs)
    for start, end in (("1950", "1992"), ("1993", None), ("2010", None)):
        hold = close.loc[start:end]
        s = stats(hold)
        years = (hold.index[-1] - hold.index[0]).days / 365.25
        print(f"\n{hold.index[0].date()} to {hold.index[-1].date()}")
        print(f"{'':<36}{head}{'trades/yr':>11}{'wins':>6}{'worst fall':>12}")
        print(f"{'buy and hold':<36}" + f"{s['cagr']:>12.1%}" * len(args.costs) + f"{'-':>11}{'-':>6}{s['max_dd']:>12.1%}")
        for name, cfg in rows.items():
            runs = [simulate(close, cfg, c, start, end) for c in args.costs]
            curve, gains, halted = runs[-1]
            wins = sum(g > 0 for g in gains) / max(len(gains), 1)
            print(f"{name:<36}" + "".join(f"{stats(r[0])['cagr']:>12.1%}" for r in runs)
                  + f"{len(gains) / years:>11.1f}{wins:>6.0%}{stats(curve)['max_dd']:>12.1%}"
                  + (f"  loss limit hit {halted}" if halted else ""))


if __name__ == "__main__":
    main()
