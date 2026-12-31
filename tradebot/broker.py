"""Minimal Alpaca client. It can only reach the paper (simulated money) account."""
import os

import pandas as pd
import requests

PAPER_URL = "https://paper-api.alpaca.markets"  # deliberately not configurable
DATA_URL = "https://data.alpaca.markets"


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
        r = self.http.request(method, url, timeout=30, **kw)
        if not r.ok:
            raise RuntimeError(f"{method} {url} failed: {r.status_code} {r.text[:300]}")
        return r.json() if r.content else None

    def account(self) -> dict:
        return self._call("GET", f"{PAPER_URL}/v2/account")

    def positions(self) -> dict[str, float]:
        rows = self._call("GET", f"{PAPER_URL}/v2/positions")
        return {p["symbol"]: float(p["qty"]) for p in rows}

    def open_order_symbols(self) -> set[str]:
        rows = self._call("GET", f"{PAPER_URL}/v2/orders", params={"status": "open", "limit": 500})
        return {o["symbol"] for o in rows}

    def peak_equity(self) -> float:
        """Highest daily account value so far; the broker keeps it, so no local file is needed."""
        h = self._call("GET", f"{PAPER_URL}/v2/account/portfolio/history",
                       params={"period": "all", "timeframe": "1D"})
        return max((e for e in h["equity"] if e), default=0.0)

    def closes(self, symbol: str, start: str) -> pd.Series:
        """Daily closes adjusted for splits and dividends, from the free IEX feed."""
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
        return pd.Series([float(b["c"]) for b in bars], index=index.tz_localize(None).normalize())

    def buy(self, symbol: str, usd: float, order_id: str) -> None:
        self._call("POST", f"{PAPER_URL}/v2/orders", json={
            "symbol": symbol, "notional": f"{usd:.2f}", "side": "buy", "type": "market",
            "time_in_force": "day", "client_order_id": order_id})

    def sell_all(self, symbol: str) -> None:
        self._call("DELETE", f"{PAPER_URL}/v2/positions/{symbol}")
