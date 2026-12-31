"""Test the rules on past prices, with costs, against simply buying and holding.

Uses daily prices of the real funds, adjusted for dividends and splits, from
Yahoo Finance. They are downloaded, not stored in this repository.
"""
import argparse
from dataclasses import replace

import pandas as pd
import requests

from .config import CONFIG, PROFILES, Config
from .strategy import target_positions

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
    """Return (equity curve, gain of each closed trade after costs, loss-limit date or None).

    Decisions use one day's close and fill at the next day's open, like the bot.
    Idle cash earns nothing.
    """
    symbols = [s for s in cfg.symbols if s in prices]
    signal = pd.DataFrame({s: target_positions(prices[s], cfg) for s in symbols}).loc[start:end].dropna()
    opens = pd.DataFrame({s: prices[s]["open"] for s in symbols}).loc[signal.index].to_numpy()
    closes = pd.DataFrame({s: prices[s]["close"] for s in symbols}).loc[signal.index].to_numpy()
    want = signal.to_numpy()
    n = len(symbols)
    shares, spent = [0.0] * n, [0.0] * n
    cash = equity = peak = 1.0
    halted, pause_buys, gains, curve = None, False, [], [1.0]
    for t in range(1, len(signal)):
        for k in range(n):
            if shares[k] and (halted or not want[t - 1][k]):
                proceeds = shares[k] * opens[t][k] * (1 - cost)
                gains.append(proceeds / spent[k] - 1)
                cash, shares[k] = cash + proceeds, 0.0
        if not halted and not pause_buys:
            invested = sum(shares[k] * closes[t - 1][k] for k in range(n))
            for k in range(n):
                if want[t - 1][k] and not shares[k]:
                    usd = min(cfg.max_position * equity, cfg.max_exposure * equity - invested, cash)
                    if usd > 1e-9:
                        shares[k], spent[k] = usd * (1 - cost) / opens[t][k], usd
                        cash, invested = cash - usd, invested + usd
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


def scenarios() -> dict[str, Config]:
    """Each risk idea on its own, then speed of trading on the whole account."""
    first = replace(CONFIG, symbols=("SPY",), max_position=0.20, max_exposure=0.20, stop_atr=0,
                    max_daily_loss=1.0, max_drawdown=0.20)
    four = replace(first, symbols=("SPY", "QQQ", "IWM", "DIA"))
    whole = replace(first, max_position=1.0, max_exposure=1.0, max_drawdown=1.0)
    return {
        "first version: SPY, 20%": first,
        "+ daily loss pause 2%": replace(first, max_daily_loss=0.02),
        "+ stop at 1.5 daily ranges": replace(first, stop_atr=1.5),
        "+ stop at 3 daily ranges": replace(first, stop_atr=3.0),
        "+ 4 funds, 5% each, 20% total": replace(four, max_position=0.05),
        "+ 4 funds, 10% each, 20% total": replace(four, max_position=0.10),
        "+ 4 funds, 10% each, 40% total": replace(four, max_position=0.10, max_exposure=0.40),
        "BOT, short profile": PROFILES["short"],
        "BOT, slow profile": PROFILES["slow"],
        "whole account, dip": whole,
        "whole account, dip, stop 1.5": replace(whole, stop_atr=1.5),
        "whole account, dip, stop 3": replace(whole, stop_atr=3.0),
        "whole account, 5-day trend": replace(whole, strategy="trend", sma_days=5, band=0),
        "whole account, 10-day trend": replace(whole, strategy="trend", sma_days=10, band=0),
        "whole account, 200-day trend": replace(whole, strategy="trend"),
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cost", type=float, default=0.0005, help="cost of each buy or sell, 0.0005 = 0.05%%")
    args = p.parse_args(argv)
    prices = {s: load_prices(s) for s in ("SPY", "QQQ", "IWM", "DIA")}
    first_day = max(df.index[200] for df in prices.values()).date().isoformat()
    print(f"cost {args.cost:.2%} per order; the last column is growth per year at double that cost")
    for start, end in ((first_day, None), (first_day, "2012"), ("2013", None), ("2026", None)):
        hold = prices["SPY"]["close"].loc[start:end]
        years = (hold.index[-1] - hold.index[0]).days / 365.25
        s = stats(hold)
        print(f"\n{hold.index[0].date()} to {hold.index[-1].date()}")
        print(f"{'':<34}{'per year':>9}{'worst fall':>11}{'trades/yr':>10}{'wins':>6}{'worst trade':>12}{'2x cost':>9}")
        print(f"{'buy and hold SPY':<34}{s['cagr']:>9.1%}{s['max_dd']:>11.1%}")
        for name, cfg in scenarios().items():
            curve, gains, halted = simulate(prices, cfg, args.cost, start, end)
            double = stats(simulate(prices, cfg, 2 * args.cost, start, end)[0])["cagr"]
            s = stats(curve)
            wins = sum(g > 0 for g in gains) / max(len(gains), 1)
            print(f"{name:<34}{s['cagr']:>9.2%}{s['max_dd']:>11.1%}{len(gains) / years:>10.1f}{wins:>6.0%}"
                  f"{min(gains, default=0):>12.1%}{double:>9.2%}" + (f"  loss limit hit {halted}" if halted else ""))


if __name__ == "__main__":
    main()
