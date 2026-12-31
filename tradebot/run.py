"""Daily run: analyse the market, decide, and (only with --execute) send paper orders."""
import argparse
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from .broker import PaperBroker
from .config import APPROVED, PROFILES, Config
from .strategy import analyse

NEW_YORK = ZoneInfo("America/New_York")


def finished_days(prices: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Drop today's prices while the market may still be open."""
    today = pd.Timestamp(now.date())
    return prices[prices.index < today] if now.time() < time(16, 15) else prices[prices.index <= today]


def decide(broker, cfg: Config, now: datetime) -> tuple[list[tuple], list[str]]:
    """Return (orders, report lines). Raises instead of trading on bad data."""
    not_approved = [s for s in cfg.symbols if s not in APPROVED]
    if not_approved:
        raise RuntimeError(f"not on the approved list, refusing to trade: {', '.join(not_approved)}")
    account = broker.account()
    if account.get("trading_blocked") or account.get("account_blocked"):
        raise RuntimeError("the broker has blocked trading on this account")
    equity, cash = float(account["equity"]), float(account["cash"])
    if cash < 0:
        raise RuntimeError("the account owes money to the broker; the bot never trades with borrowed money")
    yesterday = float(account.get("last_equity") or equity)
    peak = max(broker.peak_equity(), equity)
    halted = equity <= peak * (1 - cfg.max_drawdown)
    paused = equity <= yesterday * (1 - cfg.max_daily_loss)
    report = [f"account ${equity:,.2f}, peak ${peak:,.2f}"]
    if halted:
        report.append("LOSS LIMIT HIT: selling everything, no more buying")
    elif paused:
        report.append(f"lost {1 - equity / yesterday:.1%} since yesterday: no new buys today")

    positions, pending = broker.positions(), broker.open_order_symbols()
    if any(value < 0 for value in positions.values()):
        raise RuntimeError("the account holds a short position; the bot only trades shares it owns")
    unsettled = broker.unsettled(now)
    # An order still waiting may be a buy, so count it as a full position.
    invested = sum(positions.values()) + sum(cfg.max_position * equity for s in pending if s not in positions)
    start = (now - timedelta(days=cfg.sma_days * 4)).date().isoformat()
    sells, candidates = [], []
    for symbol in cfg.symbols:
        if symbol in pending:
            report.append(f"{symbol}: an order is already waiting, skipped")
            continue
        held = positions.get(symbol, 0) > 0
        if held and symbol in unsettled:
            report.append(f"{symbol}: bought in the latest session, kept until the shares are fully ours")
            continue
        if halted:  # must work even when price data is missing
            if held:
                sells.append(("sell", symbol))
                report.append(f"{symbol}: SELL (loss limit)")
            continue
        a = analyse(finished_days(broker.prices(symbol, start), now), cfg)
        if (now.date() - a["date"]).days > cfg.max_data_age_days:
            raise RuntimeError(f"{symbol}: last price is from {a['date']}, too old to trade on")
        action = "hold" if held else "stay in cash"
        if a["target"] and not held:
            action = "buy signal"
            candidates.append((symbol, a["date"]))
        elif not a["target"] and held:
            sells.append(("sell", symbol))
            invested -= positions[symbol]
            action = "SELL"
        report.append(f"{symbol} {a['date']}: price {a['price']:.2f}, {cfg.sma_days}-day average "
                      f"{a['average']:.2f} ({a['distance']:+.1%}), 2-day RSI {a['rsi']:.0f} -> {action}")

    buys = []
    for symbol, day in [] if paused else candidates:
        usd = min(cfg.max_position * equity, cfg.max_exposure * equity - invested, cash)
        if usd < cfg.min_order_usd:
            report.append(f"{symbol}: not bought, the investment limit is used up")
            continue
        buys.append(("buy", symbol, usd, f"{symbol}-{day}-buy"))
        report.append(f"{symbol}: BUY ${usd:,.2f}")
        cash, invested = cash - usd, invested + usd
    return sells + buys, report


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true", help="send the orders to the paper account")
    p.add_argument("--profile", choices=PROFILES, default="slow", help="which set of rules to follow")
    args = p.parse_args(argv)
    broker = PaperBroker.from_env()
    if args.execute:
        broker.forbid_borrowing()
    orders, report = decide(broker, PROFILES[args.profile], datetime.now(NEW_YORK))
    print(f"rules: {args.profile}")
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
