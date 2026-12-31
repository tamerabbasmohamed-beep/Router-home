"""Test the rules on past prices, with costs, against simply buying and holding.

Uses daily prices of the real funds, adjusted for dividends and splits, from
Yahoo Finance. They are downloaded, not stored in this repository.
"""
import argparse
from dataclasses import replace

import pandas as pd
import requests

from .config import APPROVED, PROFILES, Config
from .strategy import order_size, target_positions

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}"


def load_prices(symbol: str) -> pd.DataFrame:
    now = int(pd.Timestamp.now().timestamp())
    r = requests.get(URL.format(symbol), headers={"User-Agent": "Mozilla/5.0"}, timeout=30,
                     params={"period1": 0, "period2": now, "interval": "1d"})
    r.raise_for_status()
    return parse_prices(r.json())


def parse_prices(payload: dict) -> pd.DataFrame:
    result = payload["chart"]["result"][0]
    days = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    df = pd.DataFrame(result["indicators"]["quote"][0], index=days.tz_localize(None).normalize())
    adjust = pd.Series(result["indicators"]["adjclose"][0]["adjclose"], index=df.index) / df["close"]
    df = df[["open", "high", "low", "close"]].mul(adjust, axis=0).dropna()
    return df[~df.index.duplicated()]


def simulate(prices: dict[str, pd.DataFrame], cfg: Config, cost: float, start: str, end: str | None = None):
    """Return (equity curve, gain of each sale after costs, loss-limit date or None).

    Decisions use one day's close and fill at the next day's open, like the bot, and shares
    are held until they settle.
    Idle cash earns nothing.
    """
    symbols = [s for s in cfg.symbols if s in prices]
    signal = pd.DataFrame({s: target_positions(prices[s], cfg) for s in symbols}).loc[start:end].dropna()
    opens = pd.DataFrame({s: prices[s]["open"] for s in symbols}).loc[signal.index].to_numpy()
    closes = pd.DataFrame({s: prices[s]["close"] for s in symbols}).loc[signal.index].to_numpy()
    want = signal.to_numpy()
    n = len(symbols)
    shares, spent, bought = [0.0] * n, [0.0] * n, [0] * n
    cash = equity = peak = 1.0
    halted, pause_buys, gains, curve = None, False, [], [1.0]
    sold_before = 0.0  # proceeds of the previous morning's sales: not spendable yet
    for t in range(1, len(signal)):
        values = [shares[k] * closes[t - 1][k] for k in range(n)]
        change = [-values[k] if halted else order_size(want[t - 1][k], values[k], equity, cfg) for k in range(n)]
        sold = 0.0
        for k in range(n):
            if shares[k] and change[k] < 0 and bought[k] < t - 1:  # settled first
                part = 1.0 if change[k] <= -values[k] else min(1.0, -change[k] / opens[t][k] / shares[k])
                proceeds = part * shares[k] * opens[t][k] * (1 - cost)
                gains.append(proceeds / (part * spent[k]) - 1)
                cash, sold = cash + proceeds, sold + proceeds
                shares[k], spent[k] = shares[k] * (1 - part), spent[k] * (1 - part)
        if not halted and not pause_buys:
            invested = sum(shares[k] * closes[t - 1][k] for k in range(n))
            for k in range(n):
                usd = min(change[k], cfg.max_exposure * equity - invested, cash - sold - sold_before)
                if usd > 1e-9:
                    shares[k] += usd * (1 - cost) / opens[t][k]
                    spent[k], bought[k] = spent[k] + usd, t
                    cash, invested = cash - usd, invested + usd
        sold_before = sold
        new = cash + sum(shares[k] * closes[t][k] for k in range(n))
        pause_buys = new <= equity * (1 - cfg.max_daily_loss)
        equity, peak = new, max(peak, new)
        if not halted and equity <= peak * (1 - cfg.max_drawdown):
            halted = signal.index[t].date()
        curve.append(equity)
    return pd.Series(curve, index=signal.index), gains, halted


def stats(curve: pd.Series) -> dict:
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    return {
        "growth": curve.iloc[-1] / curve.iloc[0],
        "cagr": (curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1,
        "max_dd": (curve / curve.cummax() - 1).min(),
    }


def scenarios(symbols: tuple[str, ...]) -> dict[str, Config]:
    size = dict(symbols=symbols, max_position=PROFILES["slow"].max_exposure / len(symbols))
    slow, trend, short = (replace(PROFILES[p], **size) for p in ("slow", "trend", "short"))
    third = dict(max_position=0.30 / len(symbols), max_exposure=0.30)
    return {
        "the bot": slow,
        "the bot, without the loss limit": replace(slow, max_drawdown=1.0),
        "the bot, invests up to 30%": replace(slow, **third),
        "trend only, no loss limit": replace(trend, max_drawdown=1.0),
        "short, no loss limit": replace(short, max_drawdown=1.0),
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cost", type=float, default=0.0005, help="cost of each buy or sell, 0.0005 = 0.05%%")
    args = p.parse_args(argv)
    print(f"cost {args.cost:.2%} per order; the last column is growth per year at double that cost")
    # The screened funds are young, so the same rules are also shown on SPY's longer history.
    # SPY is a yardstick only: it is not screened and the bot refuses to buy it.
    for symbols in (tuple(APPROVED), ("SPY",)):
        prices = {s: load_prices(s) for s in symbols}
        start = max(df.index[200] for df in prices.values()).date().isoformat()
        print(f"\n{' + '.join(symbols)}, {start} to {min(df.index[-1] for df in prices.values()).date()}")
        print(f"{'':<34}{'per year':>9}{'worst fall':>11}{'sales/yr':>10}{'wins':>6}{'worst trade':>12}{'2x cost':>9}")
        for s, df in prices.items():
            r = stats(df["close"].loc[start:])
            print(f"{'buy and hold ' + s:<34}{r['cagr']:>9.1%}{r['max_dd']:>11.1%}")
        for name, cfg in scenarios(symbols).items():
            curve, gains, halted = simulate(prices, cfg, args.cost, start)
            double = stats(simulate(prices, cfg, 2 * args.cost, start)[0])["cagr"]
            r, years = stats(curve), (curve.index[-1] - curve.index[0]).days / 365.25
            wins = sum(g > 0 for g in gains) / max(len(gains), 1)
            print(f"{name:<34}{r['cagr']:>9.2%}{r['max_dd']:>11.1%}{len(gains) / years:>10.1f}{wins:>6.0%}"
                  f"{min(gains, default=0):>12.1%}{double:>9.2%}" + (f"  loss limit hit {halted}" if halted else ""))


if __name__ == "__main__":
    main()
