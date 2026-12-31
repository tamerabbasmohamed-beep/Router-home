"""Daily run: analyse the market, decide, and (only with --execute) send paper orders."""
import argparse
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from .broker import PaperBroker
from .config import CONFIG, Config
from .strategy import analyse

NEW_YORK = ZoneInfo("America/New_York")


def finished_days(close: pd.Series, now: datetime) -> pd.Series:
    """Drop today's price while the market may still be open."""
    today = pd.Timestamp(now.date())
    return close[close.index < today] if now.time() < time(16, 15) else close[close.index <= today]


def decide(broker, cfg: Config, now: datetime) -> tuple[list[tuple], list[str]]:
    """Return (orders, report lines). Raises instead of trading on bad data."""
    orders, report = [], []
    account = broker.account()
    if account.get("trading_blocked") or account.get("account_blocked"):
        raise RuntimeError("the broker has blocked trading on this account")
    equity, cash = float(account["equity"]), float(account["cash"])
    peak = max(broker.peak_equity(), equity)
    halted = equity <= peak * (1 - cfg.max_drawdown)
    report.append(f"account ${equity:,.2f}, peak ${peak:,.2f}" + ("  LOSS LIMIT HIT: selling only" if halted else ""))

    positions, pending = broker.positions(), broker.open_order_symbols()
    start = (now - timedelta(days=cfg.sma_days * 4)).date().isoformat()
    for symbol in cfg.symbols:
        if symbol in pending:
            report.append(f"{symbol}: an order is already waiting, skipped")
            continue
        held = positions.get(symbol, 0) > 0
        if halted:  # must work even when price data is missing
            if held:
                orders.append(("sell", symbol))
                report.append(f"{symbol}: SELL (loss limit)")
            continue
        close = finished_days(broker.closes(symbol, start), now)
        a = analyse(close, cfg)
        if (now.date() - a["date"]).days > cfg.max_data_age_days:
            raise RuntimeError(f"{symbol}: last price is from {a['date']}, too old to trade on")
        action = "hold" if held else "stay in cash"
        if a["target"] and not held:
            usd = min(cfg.max_exposure * equity / len(cfg.symbols), cash)
            if usd >= cfg.min_order_usd:
                orders.append(("buy", symbol, usd, f"{symbol}-{a['date']}-buy"))
                cash -= usd
                action = f"BUY ${usd:,.2f}"
        elif not a["target"] and held:
            orders.append(("sell", symbol))
            action = "SELL"
        report.append(f"{symbol} {a['date']}: price {a['price']:.2f}, {cfg.sma_days}-day average "
                      f"{a['average']:.2f} ({a['distance']:+.1%}), 2-day RSI {a['rsi']:.0f} -> {action}")
    return orders, report


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true", help="send the orders to the paper account")
    args = p.parse_args(argv)
    broker = PaperBroker.from_env()
    orders, report = decide(broker, CONFIG, datetime.now(NEW_YORK))
    print("\n".join(report))
    if not args.execute:
        print("analysis only, no orders sent")
        return
    for side, symbol, *rest in orders:
        broker.buy(symbol, *rest) if side == "buy" else broker.sell_all(symbol)
        print(f"sent: {side} {symbol}")
    if not orders:
        print("no trade needed today")


if __name__ == "__main__":
    main()
