from datetime import datetime

import pandas as pd
import pytest

from tradebot import broker as broker_mod
from tradebot.backtest import simulate
from tradebot.config import Config
from tradebot.run import NEW_YORK, decide, finished_days, main
from tradebot.strategy import dip_positions, target_positions, trend_positions

CFG = Config(strategy="trend", sma_days=5, max_exposure=0.95)
CFG3 = Config(strategy="trend", sma_days=3, max_exposure=0.95)
NOW = datetime(2026, 3, 13, 18, 0, tzinfo=NEW_YORK)  # Friday, after the close


def series(values, end="2026-03-13"):
    return pd.Series([float(v) for v in values], index=pd.bdate_range(end=end, periods=len(values)))


UP, DOWN = series(range(100, 120)), series(range(120, 100, -1))


class FakeBroker:
    def __init__(self, close=UP, equity=1000, cash=1000, peak=1000, positions=None, pending=()):
        self.close, self.peak, self.pos, self.pending = close, peak, positions or {}, set(pending)
        self.acct = {"equity": str(equity), "cash": str(cash)}
        self.sent = []

    def account(self): return self.acct
    def positions(self): return self.pos
    def open_order_symbols(self): return self.pending
    def peak_equity(self): return self.peak
    def closes(self, symbol, start): return self.close
    def buy(self, *a): self.sent.append(("buy", *a))
    def sell_all(self, s): self.sent.append(("sell", s))


def test_signal_uses_no_future_data():
    close = series([100, 101, 103, 99, 95, 97, 104, 108, 103, 96, 90, 99, 107, 111])
    for cfg in (Config(strategy="trend", sma_days=3), Config(strategy="dip", sma_days=6, rsi_buy=60, exit_days=3)):
        full = target_positions(close, cfg)
        for i in range(1, len(close) + 1):
            assert target_positions(close.iloc[:i], cfg).iloc[-1] == full.iloc[i - 1]
        assert set(full) == {0, 1}


def test_dip_buys_a_drop_in_an_uptrend_and_sells_the_bounce():
    up = list(range(100, 130))
    assert list(dip_positions(series(up + [126, 123, 122, 130]), 20, 10, 5).iloc[-2:]) == [1, 0]
    # The same kind of drop below the long average is not bought.
    down = list(range(160, 130, -1))
    assert dip_positions(series(down + [126, 123, 122]), 20, 10, 5).sum() == 0


def test_unknown_strategy_is_refused():
    with pytest.raises(ValueError):
        target_positions(UP, Config(strategy="typo"))


def test_band_keeps_previous_decision():
    # After a clear uptrend, a close a hair under the average must not trigger a sale.
    close = series([100, 101, 102, 103, 104, 102.3])
    assert trend_positions(close, 5, 0.01).iloc[-1] == 1


def test_backtest_fills_one_day_after_the_signal_and_charges_costs():
    close = series([100, 100, 100, 110, 121, 133.1])
    cfg = Config(strategy="trend", sma_days=3, max_exposure=1.0)
    curve, gains, _ = simulate(close, cfg, 0.01, "2000")
    # Signal at 110, filled at 121, so only the last 10% rise is earned.
    assert gains == []  # still open
    assert curve.iloc[-1] == pytest.approx(0.99 * 1.1)


def test_backtest_loss_limit_sells_and_never_rebuys():
    close = series([100, 100, 100, 110, 110, 60, 60, 80, 100, 120, 140])
    curve, gains, halted = simulate(close, CFG3, 0, "2000")
    assert halted == close.index[5].date()
    assert len(gains) == 1 and gains[0] < 0 and curve.iloc[-1] == curve.iloc[6]


def test_buys_in_uptrend_within_exposure_limit():
    orders, _ = decide(FakeBroker(), CFG, NOW)
    assert orders == [("buy", "SPY", 950.0, "SPY-2026-03-13-buy")]


def test_never_spends_more_than_cash():
    orders, _ = decide(FakeBroker(equity=1000, cash=300), CFG, NOW)
    assert orders[0][2] == 300


@pytest.mark.parametrize("broker,expected", [
    (FakeBroker(positions={"SPY": 2}), []),                         # already holding
    (FakeBroker(DOWN, positions={"SPY": 2}), [("sell", "SPY")]),    # trend broke
    (FakeBroker(DOWN), []),                                         # stay in cash
    (FakeBroker(pending=["SPY"]), []),                              # no duplicate order
    (FakeBroker(DOWN, positions={"SPY": 2, "TSLA": 5}), [("sell", "SPY")]),  # leaves others alone
])
def test_decisions(broker, expected):
    assert decide(broker, CFG, NOW)[0] == expected


def test_loss_limit_sells_even_without_prices_and_blocks_buying():
    empty = series([])
    assert decide(FakeBroker(empty, equity=800, positions={"SPY": 2}), CFG, NOW)[0] == [("sell", "SPY")]
    assert decide(FakeBroker(equity=800), CFG, NOW)[0] == []


def test_refuses_stale_or_missing_prices():
    with pytest.raises(RuntimeError, match="too old"):
        decide(FakeBroker(series(range(100, 120), end="2026-03-02")), CFG, NOW)
    with pytest.raises(ValueError):
        decide(FakeBroker(series([100, 101])), CFG, NOW)


def test_unfinished_day_is_ignored():
    assert finished_days(UP, NOW.replace(hour=11)).index[-1] == pd.Timestamp("2026-03-12")
    assert finished_days(UP, NOW).index[-1] == pd.Timestamp("2026-03-13")


def test_orders_only_sent_with_execute(monkeypatch):
    fake = FakeBroker(DOWN, positions={"SPY": 1})
    fake.close.index = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=len(fake.close))
    monkeypatch.setattr("tradebot.run.CONFIG", CFG)
    monkeypatch.setattr("tradebot.run.PaperBroker.from_env", classmethod(lambda cls: fake))
    main([])
    assert fake.sent == []
    main(["--execute"])
    assert fake.sent == [("sell", "SPY")]


def test_client_only_talks_to_paper_account(monkeypatch):
    calls = []

    class Reply:
        ok, content = True, b"{}"
        def json(self): return {}

    b = broker_mod.PaperBroker("k", "s")
    monkeypatch.setattr(b.http, "request", lambda m, url, **kw: calls.append((m, url, kw)) or Reply())
    monkeypatch.setenv("APCA_API_BASE_URL", "https://api.alpaca.markets")
    b.buy("SPY", 12.345, "id1")
    b.sell_all("SPY")
    assert all(url.startswith("https://paper-api.alpaca.markets/") for _, url, _ in calls)
    assert calls[0][2]["json"]["time_in_force"] == "day"
