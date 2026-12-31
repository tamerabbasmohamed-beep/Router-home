"""Minimal Alpaca client. It can only reach the paper (simulated money) account."""
import os
import time
from datetime import datetime, timedelta

import pandas as pd
import requests

PAPER_URL = "https://paper-api.alpaca.markets"  # deliberately not configurable
DATA_URL = "https://data.alpaca.markets"


def _new_york_date(moment: str) -> str:
    return pd.Timestamp(moment).tz_convert("America/New_York").date().isoformat()


class PaperBroker:
    def __init__(self, key: str, secret: str):
        self.http = requests.Session()
        self.http.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})

    @classmethod
    def from_env(cls) -> "PaperBroker":
        key, secret = os.getenv("ALPACA_KEY_ID"), os.getenv("ALPACA_SECRET_KEY")
        if not key or not secret:
            raise SystemExit("ALPACA_KEY_ID and ALPACA_SECRET_KEY are not set; nothing was traded.")
        return cls(key, secret)

    def _call(self, method: str, url: str, **kw):
        """Reads are retried on temporary failures. Orders are not: see _send()."""
        for wait in (1, 2, 4, None):
            try:
                r = self.http.request(method, url, timeout=30, **kw)
            except requests.RequestException as e:
                if method != "GET" or wait is None:
                    raise RuntimeError(f"{method} {url} failed: {type(e).__name__}") from e
            else:
                if method != "GET" or wait is None or (r.status_code != 429 and r.status_code < 500):
                    break
            time.sleep(wait)
        if not r.ok:
            raise RuntimeError(f"{method} {url} failed: {r.status_code} {r.text[:300]}")
        return r.json() if r.content else None

    def account(self) -> dict:
        return self._call("GET", f"{PAPER_URL}/v2/account")

    def forbid_borrowing(self) -> None:
        """Switch off margin, short selling and options, and check that the broker agreed."""
        wanted = {"max_margin_multiplier": "1", "no_shorting": True, "max_options_trading_level": 0}
        got = self._call("PATCH", f"{PAPER_URL}/v2/account/configurations", json=wanted)
        if (float(got.get("max_margin_multiplier", 0)) != 1 or got.get("no_shorting") is not True
                or got.get("max_options_trading_level") != 0):
            raise RuntimeError("the broker did not switch off margin, short selling and options; not trading")

    def _recent(self, now: datetime) -> tuple[list[str], list[dict]]:
        """Trading dates and orders of the last days."""
        week_ago = (now - timedelta(days=10)).date().isoformat()
        days = self._call("GET", f"{PAPER_URL}/v2/calendar",
                          params={"start": week_ago, "end": now.date().isoformat()})
        orders = self._call("GET", f"{PAPER_URL}/v2/orders", params={
            "status": "all", "after": f"{week_ago}T00:00:00Z", "limit": 500, "direction": "desc"})
        return sorted(d["date"] for d in days), orders

    def unsettled(self, now: datetime) -> set[str]:
        """Funds bought in the latest session. US shares settle one trading day later."""
        dates, orders = self._recent(now)
        return {o["symbol"] for o in orders if o["side"] == "buy" and o.get("filled_at")
                and _new_york_date(o["filled_at"]) >= dates[-1]}

    def unsettled_cash(self, now: datetime) -> float:
        """Money from sales in the latest session. It is in the balance but not received yet."""
        dates, orders = self._recent(now)
        return sum(float(o["filled_qty"]) * float(o["filled_avg_price"]) for o in orders
                   if o["side"] == "sell" and o.get("filled_at") and _new_york_date(o["filled_at"]) >= dates[-1])

    def failed_orders(self, now: datetime) -> list[str]:
        """Orders sent since the evening before the latest session that never filled."""
        dates, orders = self._recent(now)
        return [f"{o['side']} {o['symbol']} {o['status']}" for o in orders
                if o["status"] in ("rejected", "canceled", "expired", "suspended")
                and _new_york_date(o["submitted_at"]) >= dates[-2]]

    def positions(self) -> dict[str, float]:
        """Dollar value of each fund held."""
        rows = self._call("GET", f"{PAPER_URL}/v2/positions")
        return {p["symbol"]: float(p["market_value"]) for p in rows}

    def open_order_symbols(self) -> set[str]:
        rows = self._call("GET", f"{PAPER_URL}/v2/orders", params={"status": "open", "limit": 500})
        return {o["symbol"] for o in rows}

    def peak_equity(self) -> float:
        """Highest daily account value so far; the broker keeps it, so no local file is needed."""
        h = self._call("GET", f"{PAPER_URL}/v2/account/portfolio/history",
                       params={"period": "all", "timeframe": "1D"})
        return max((e for e in h["equity"] if e), default=0.0)

    def prices(self, symbol: str, start: str) -> pd.DataFrame:
        """Daily open, high, low and close, adjusted for splits and dividends, from the free IEX feed."""
        params = {"symbols": symbol, "timeframe": "1Day", "start": start, "limit": 10000,
                  "adjustment": "all", "feed": "iex"}
        bars: list[dict] = []
        while True:
            page = self._call("GET", f"{DATA_URL}/v2/stocks/bars", params=params)
            bars += (page.get("bars") or {}).get(symbol, [])
            if not page.get("next_page_token"):
                break
            params["page_token"] = page["next_page_token"]
        index = pd.to_datetime([b["t"] for b in bars], utc=True).tz_convert("America/New_York")
        rows = [[float(b[k]) for k in "ohlc"] for b in bars]
        return pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                            index=index.tz_localize(None).normalize())

    def _order_exists(self, order_id: str) -> bool:
        r = self.http.request("GET", f"{PAPER_URL}/v2/orders:by_client_order_id", timeout=30,
                              params={"client_order_id": order_id})
        if r.status_code not in (200, 404):
            raise RuntimeError(f"cannot tell whether order {order_id} was placed: {r.status_code}")
        return r.ok

    def buy(self, symbol: str, usd: float, order_id: str) -> None:
        self._send(symbol, usd, order_id, "buy")

    def sell_part(self, symbol: str, usd: float, order_id: str) -> None:
        self._send(symbol, usd, order_id, "sell")

    def _send(self, symbol: str, usd: float, order_id: str, side: str) -> None:
        """Send once; after a failure, resend only if the broker never received the order."""
        order = {"symbol": symbol, "notional": f"{usd:.2f}", "side": side, "type": "market",
                 "time_in_force": "day", "client_order_id": order_id}
        try:
            self._call("POST", f"{PAPER_URL}/v2/orders", json=order)
        except RuntimeError:
            time.sleep(2)
            if not self._order_exists(order_id):
                self._call("POST", f"{PAPER_URL}/v2/orders", json=order)

    def sell_all(self, symbol: str) -> None:
        self._call("DELETE", f"{PAPER_URL}/v2/positions/{symbol}")
