"""Virtual Saudi portfolio: ten stocks picked every three months, followed against a Saudi fund.

Nothing here can place an order. The only saved state is the list of picks in
saudi_picks.json; the account is replayed from it with the prices that came after each pick.
"""
import argparse
import csv
import json
import time as clock
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

RIYADH = ZoneInfo("Asia/Riyadh")
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}.SR"
HERE = Path(__file__).parent
APPROVED_FILE, PICKS_FILE = HERE / "saudi_approved.csv", HERE / "saudi_picks.json"
APPROVED_DATE = date(2026, 3, 31)   # update together with saudi_approved.csv
MAX_LIST_AGE = 300                  # days; no new picks on an older Sharia list

FUND = "9400"                       # Yaqeen (formerly Falcom) Saudi Equity ETF, also on that list
STOCKS = 10
MOST_TRADED = 60                    # choose only among the most traded approved stocks
COST = 0.0028                       # each buy or sell: 0.155% commission, 15% VAT on it, 0.1% for the price gap
DAILY_LIMIT = 0.11                  # the exchange allows about 10% a day, so more is a data error
MONEY = 10_000


def approved() -> dict[str, str]:
    with open(APPROVED_FILE, encoding="utf-8") as f:
        return {r["code"]: r["name"] for r in csv.DictReader(line for line in f if not line.startswith("#"))}


def parse(payload: dict) -> pd.DataFrame:
    r = payload["chart"]["result"][0]
    if "timestamp" not in r:
        return pd.DataFrame(columns=["open", "close", "volume", "total"], dtype=float)
    q, days = r["indicators"]["quote"][0], pd.to_datetime(r["timestamp"], unit="s", utc=True)
    df = pd.DataFrame({k: q[k] for k in ("open", "close", "volume")},
                      index=days.tz_convert(RIYADH).tz_localize(None).normalize())
    df["total"] = r["indicators"]["adjclose"][0]["adjclose"]   # includes dividends
    df = df.dropna()
    return df[~df.index.duplicated()]


def download(code: str) -> pd.DataFrame:
    for wait in (2, 5, 10, None):
        r = requests.get(URL.format(code), headers={"User-Agent": "Mozilla/5.0"}, timeout=30,
                         params={"range": "3y", "interval": "1d"})
        if r.ok:
            return parse(r.json())
        if r.status_code == 404:
            return parse({"chart": {"result": [{}]}})  # unknown there: cannot be picked
        if wait is None or (r.status_code != 429 and r.status_code < 500):
            raise RuntimeError(f"{code}: no prices ({r.status_code})")
        clock.sleep(wait)


def finished(prices: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Drop today's prices while the Saudi market may still be open."""
    today = pd.Timestamp(now.date())
    return prices[prices.index < today] if now.time() < time(15, 30) else prices[prices.index <= today]


def growth(prices: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Growth of the stock with dividends, impossible jumps removed, and where those jumps were."""
    change = prices["total"].pct_change()
    broken = change.abs() > DAILY_LIMIT
    return (1 + change.mask(broken, 0.0).fillna(0.0)).cumprod(), broken


def rank(prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Best first: strong over the past year (skipping the last month) and calm day to day."""
    last_day = max(df.index[-1] for df in prices.values() if len(df))
    rows = {}
    for code, df in prices.items():
        if len(df) < 251 or (last_day - df.index[-1]).days > 7:
            continue
        g, broken = growth(df)
        if broken.iloc[-250:].any():
            continue  # its past year cannot be trusted
        rows[code] = {"traded": (df["close"] * df["volume"]).iloc[-126:].median(),
                      "year": g.iloc[-22] / g.iloc[-251] - 1,
                      "swings": g.pct_change().iloc[-250:].std() * 250 ** 0.5,
                      "price": df["close"].iloc[-1]}
    t = pd.DataFrame.from_dict(rows, orient="index").nlargest(MOST_TRADED, "traded")
    t["score"] = t["year"].rank(pct=True) + (-t["swings"]).rank(pct=True)
    return t.sort_values("score", ascending=False)


def replay(picks: list[dict], prices: dict[str, pd.DataFrame], money: float) -> pd.Series:
    """Account value per day. Each list is bought in equal parts at the first open after its day."""
    grown = {c: growth(df)[0] for c, df in prices.items()}
    days = pd.DatetimeIndex(sorted(set().union(*(df.index for df in prices.values()))))
    close = pd.DataFrame(grown).reindex(days).ffill()
    opens = pd.DataFrame({c: grown[c] * df["open"] / df["close"] for c, df in prices.items()}).reindex(days)
    opens = opens.fillna(close.shift())
    start = days[days > pd.Timestamp(picks[0]["decided"])]
    units, cash, curve = pd.Series(dtype=float), money, {}
    waiting = list(picks)
    for day in start:
        if waiting and day > pd.Timestamp(waiting[0]["decided"]):
            codes, at = waiting.pop(0)["codes"], opens.loc[day]
            old = units * at[units.index]
            value = cash + old.sum()
            new = pd.Series(value / len(codes), index=codes)
            fee = COST * new.sub(old, fill_value=0).abs().sum()
            units, cash = new * (1 - fee / value) / at[codes], 0.0
        curve[day] = cash + (units * close.loc[day, units.index]).sum()
    return pd.Series(curve, dtype=float)


def next_review(picks: list[dict]) -> date:
    return (pd.Timestamp(picks[-1]["decided"]) + pd.DateOffset(months=3)).date()


def pick(prices: dict[str, pd.DataFrame], now: datetime, picks: list[dict]) -> dict:
    if (now.date() - APPROVED_DATE).days > MAX_LIST_AGE:
        raise RuntimeError(f"the Sharia list is from {APPROVED_DATE}; update it before picking again")
    if picks and now.date() < next_review(picks):
        raise RuntimeError(f"the next review is on {next_review(picks)}")
    last = max(df.index[-1] for df in prices.values() if len(df)).date()
    if now.date() - last > timedelta(days=7):
        raise RuntimeError(f"last prices are from {last}, too old to use")
    table = rank(prices).head(STOCKS)
    if len(table) < STOCKS:
        raise RuntimeError(f"only {len(table)} stocks have usable prices")
    return {"decided": now.date().isoformat(), "prices_to": last.isoformat(), "codes": list(table.index)}


def report(picks: list[dict], prices: dict[str, pd.DataFrame], money: float = MONEY) -> str:
    names, codes = approved(), picks[-1]["codes"]
    lines = [f"المحفظة السعودية الوهمية، آخر قايمة {picks[-1]['decided']}، والمراجعة الجاية {next_review(picks)}"]
    curve = replay(picks, prices, money)
    if curve.empty:
        lines.append("لسه ما بدأتش: الشراء الوهمي على سعر افتتاح أول يوم تداول بعد القايمة")
    else:
        fund = replay([{**picks[0], "codes": [FUND]}], {FUND: prices[FUND]}, money)
        lines += [f"قيمة المحفظة: {curve.iloc[-1]:,.0f} ريال من {money:,.0f}",
                  f"لو نفس المبلغ في صندوق {FUND}: {fund.iloc[-1]:,.0f} ريال"]
    lines += [f"{c} {names.get(c, '')}: آخر سعر {prices[c]['close'].iloc[-1]:.2f}" for c in codes]
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pick", action="store_true", help="make and save the list for the next three months")
    args = p.parse_args(argv)
    now = datetime.now(RIYADH)
    picks = json.loads(PICKS_FILE.read_text()) if PICKS_FILE.exists() else []
    if not picks and not args.pick:
        raise SystemExit("no list yet, run with --pick")
    codes = set(approved()) if args.pick else set()
    codes |= {FUND} | {c for x in picks for c in x["codes"]}
    with ThreadPoolExecutor(8) as pool:
        prices = {c: finished(df, now) for c, df in zip(sorted(codes), pool.map(download, sorted(codes)))}
    if args.pick:
        picks.append(pick({c: df for c, df in prices.items() if c in approved()}, now, picks))
        PICKS_FILE.write_text(json.dumps(picks, indent=1) + "\n")
    print(report(picks, prices))


if __name__ == "__main__":
    main()
