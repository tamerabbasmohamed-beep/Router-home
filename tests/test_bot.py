from datetime import datetime

import pandas as pd
import pytest
import requests

from tradebot import broker as broker_mod
from tradebot.backtest import parse_prices, simulate
from tradebot.config import APPROVED, PROFILES, Config
from tradebot.run import NEW_YORK, decide, finished_days, main
from tradebot.strategy import apply_stop, average_range, dip_positions, target_positions, trend_positions

@pytest.fixture(autouse=True)
def approve_test_symbols(monkeypatch):
    for s in ("SPY", "A", "B", "C"):
        monkeypatch.setitem(APPROVED, s, "test fund")


CFG = Config(symbols=("SPY",), strategy="trend", sma_days=5, max_position=0.95, max_exposure=0.95)
FAST = Config(symbols=("A",), strategy="trend", sma_days=3, max_position=1.0, max_exposure=1.0)
NOW = datetime(2026, 3, 13, 18, 0, tzinfo=NEW_YORK)  # Friday, after the close


def series(values, end="2026-03-13"):
    return pd.Series([float(v) for v in values], index=pd.bdate_range(end=end, periods=len(values)))


def frame(values, end="2026-03-13"):
    """Prices that open where the previous day closed."""
    c = series(values, end)
    o = c.shift().fillna(c)
    return pd.DataFrame({"open": o, "high": pd.concat([o, c], axis=1).max(axis=1),
                         "low": pd.concat([o, c], axis=1).min(axis=1), "close": c})


UP, DOWN = frame(range(100, 120)), frame(range(120, 100, -1))
WAVES = frame([100, 101, 103, 99, 95, 97, 104, 108, 103, 96, 90, 99, 107, 111])


class FakeBroker:
    def __init__(self, prices=UP, equity=1000, cash=1000, peak=1000, positions=None, pending=(), last=None, new=()):
        self.data, self.peak, self.pos, self.pending = prices, peak, positions or {}, set(pending)
        self.acct = {"equity": str(equity), "cash": str(cash), "last_equity": str(last or equity)}
        self.sent, self.new, self.locked = [], set(new), False

    def account(self): return self.acct
    def positions(self): return self.pos
    def open_order_symbols(self): return self.pending
    def peak_equity(self): return self.peak
    def unsettled(self, now): return self.new
    def forbid_borrowing(self): self.locked = True
    def prices(self, symbol, start): return self.data
    def buy(self, *a): self.sent.append(("buy", *a))
    def sell_all(self, s): self.sent.append(("sell", s))


# --- strategy

@pytest.mark.parametrize("cfg", [
    Config(strategy="trend", sma_days=3),
    Config(strategy="trend", sma_days=3, stop_atr=0.5),
    Config(strategy="dip", sma_days=6, rsi_buy=60, exit_days=3),
])
def test_signal_uses_no_future_data(cfg):
    full = target_positions(WAVES, cfg)
    for i in range(1, len(WAVES) + 1):
        assert target_positions(WAVES.iloc[:i], cfg).iloc[-1] == full.iloc[i - 1]
    assert set(full) == {0, 1}


def test_dip_buys_a_drop_in_an_uptrend_and_sells_the_bounce():
    up = list(range(100, 130))
    assert list(dip_positions(series(up + [126, 123, 122, 130]), 20, 10, 5).iloc[-2:]) == [1, 0]
    # The same kind of drop below the long average is not bought.
    down = list(range(160, 130, -1))
    assert dip_positions(series(down + [126, 123, 122]), 20, 10, 5).sum() == 0


def test_band_keeps_previous_decision():
    # After a clear uptrend, a close a hair under the average must not trigger a sale.
    assert trend_positions(series([100, 101, 102, 103, 104, 102.3]), 5, 0.01).iloc[-1] == 1


def test_stop_ends_the_trade_until_a_fresh_signal():
    prices = frame([100, 100, 100, 90, 100, 100, 100])
    prices["high"] += 1
    prices["low"] -= 1
    signal = pd.Series([0, 1, 1, 1, 1, 0, 1], index=prices.index)
    # Entry at the open of day 3 (100); the fall to 90 stops it; the recovery does not re-enter.
    assert list(apply_stop(signal, prices, 1.0)) == [0, 1, 1, 0, 0, 0, 1]
    assert list(apply_stop(signal, prices, 1000)) == list(signal)


def test_average_range_counts_overnight_gaps():
    p = pd.DataFrame({"open": [10, 20], "high": [11, 21], "low": [9, 19], "close": [10, 20]})
    assert average_range(p, days=1).iloc[-1] == 11  # from the 10 close to the 21 high


def test_unknown_strategy_is_refused():
    with pytest.raises(ValueError):
        target_positions(UP, Config(strategy="typo"))


# --- backtest

def test_backtest_fills_at_the_next_open_and_charges_costs():
    prices = frame([100, 100, 100, 110, 121, 133.1])
    prices.iloc[4, 0] = 115.0  # signal at the 110 close, filled at this open
    curve, gains, _ = simulate({"A": prices}, FAST, 0.01, "2000")
    assert gains == []  # still open
    assert curve.iloc[-1] == pytest.approx(0.99 * 133.1 / 115)


def test_backtest_loss_limit_sells_and_never_rebuys():
    prices = frame([100, 100, 100, 110, 110, 60, 60, 80, 100, 120, 140])
    curve, gains, halted = simulate({"A": prices}, FAST, 0, "2000")
    assert halted == prices.index[5].date()
    assert len(gains) == 1 and gains[0] < 0 and curve.iloc[-1] == curve.iloc[6]


def test_backtest_respects_total_exposure():
    cfg = Config(symbols=("A", "B", "C"), strategy="trend", sma_days=3, max_position=0.1, max_exposure=0.25)
    prices = {s: frame([100, 100, 100, 110, 110, 0.001]) for s in cfg.symbols}
    curve, _, _ = simulate(prices, cfg, 0, "2000")
    assert curve.iloc[-1] == pytest.approx(0.75, abs=1e-4)  # everything invested was lost, no more


def test_backtest_pauses_buying_after_a_bad_day():
    a = frame([100, 100, 100, 110, 110, 90, 90, 90])   # bought, then falls hard on day 6
    b = frame([100, 100, 100, 100, 100, 110, 120, 130])  # signals on that same day
    cfg = Config(symbols=("A", "B"), strategy="trend", sma_days=3, max_position=0.5, max_exposure=1.0)
    free, _, _ = simulate({"A": a, "B": b}, Config(**{**cfg.__dict__, "max_daily_loss": 1.0}), 0, "2000")
    held_back, _, _ = simulate({"A": a, "B": b}, cfg, 0, "2000")
    assert free.iloc[6] > held_back.iloc[6]      # not bought the next morning
    assert held_back.iloc[7] > held_back.iloc[6]  # bought one day later


def test_yahoo_prices_are_adjusted_on_every_column():
    payload = {"chart": {"result": [{"timestamp": [1767623400, 1767709800], "indicators": {
        "quote": [{"open": [10, 5], "high": [12, 6], "low": [8, 4], "close": [10, None], "volume": [1, 1]}],
        "adjclose": [{"adjclose": [5, None]}]}}]}}
    df = parse_prices(payload)
    assert df.iloc[0].tolist() == [5, 6, 4, 5] and len(df) == 1
    assert df.index[0] == pd.Timestamp("2026-01-05")


# --- daily decision

def test_buys_in_uptrend_within_limits():
    assert decide(FakeBroker(), CFG, NOW)[0] == [("buy", "SPY", 950.0, "SPY-2026-03-13-buy")]
    assert decide(FakeBroker(cash=300), CFG, NOW)[0][0][2] == 300


def test_total_exposure_is_shared_between_funds():
    cfg = Config(symbols=("A", "B", "C"), strategy="trend", sma_days=5, max_position=0.10, max_exposure=0.25)
    assert [o[2] for o in decide(FakeBroker(), cfg, NOW)[0]] == pytest.approx([100, 100, 50])
    # Money already in another fund, or in an order still waiting, counts too.
    assert [o[2] for o in decide(FakeBroker(positions={"X": 200}), cfg, NOW)[0]] == pytest.approx([50])
    assert [o[2] for o in decide(FakeBroker(pending=["A"]), cfg, NOW)[0]] == pytest.approx([100, 50])


@pytest.mark.parametrize("broker,expected", [
    (FakeBroker(positions={"SPY": 200}), []),                         # already holding
    (FakeBroker(DOWN, positions={"SPY": 200}), [("sell", "SPY")]),    # trend broke
    (FakeBroker(DOWN), []),                                           # stay in cash
    (FakeBroker(pending=["SPY"]), []),                                # no duplicate order
    (FakeBroker(DOWN, positions={"SPY": 200, "TSLA": 5}), [("sell", "SPY")]),  # leaves others alone
])
def test_decisions(broker, expected):
    assert decide(broker, CFG, NOW)[0] == expected


def test_daily_loss_blocks_buying_but_not_selling():
    assert decide(FakeBroker(equity=979, last=1000), CFG, NOW)[0] == []
    assert decide(FakeBroker(equity=981, last=1000), CFG, NOW)[0] != []
    assert decide(FakeBroker(DOWN, equity=979, last=1000, positions={"SPY": 9}), CFG, NOW)[0] == [("sell", "SPY")]


def test_loss_limit_sells_even_without_prices_and_blocks_buying():
    empty = UP.iloc[:0]
    assert decide(FakeBroker(empty, equity=800, positions={"SPY": 200}), CFG, NOW)[0] == [("sell", "SPY")]
    assert decide(FakeBroker(equity=800), CFG, NOW)[0] == []


def test_refuses_stale_or_missing_prices():
    with pytest.raises(RuntimeError, match="too old"):
        decide(FakeBroker(frame(range(100, 120), end="2026-03-02")), CFG, NOW)
    with pytest.raises(ValueError):
        decide(FakeBroker(frame([100, 101])), CFG, NOW)


def test_unfinished_day_is_ignored():
    assert finished_days(UP, NOW.replace(hour=11)).index[-1] == pd.Timestamp("2026-03-12")
    assert finished_days(UP, NOW).index[-1] == pd.Timestamp("2026-03-13")


def test_orders_only_sent_with_execute(monkeypatch):
    fake = FakeBroker(DOWN.copy(), positions={"SPY": 100})
    fake.data.index = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=len(fake.data))
    monkeypatch.setitem(PROFILES, "slow", CFG)
    monkeypatch.setattr("tradebot.run.PaperBroker.from_env", classmethod(lambda cls: fake))
    main([])
    assert fake.sent == [] and not fake.locked
    main(["--execute"])
    assert fake.sent == [("sell", "SPY")] and fake.locked


def test_both_profiles_can_buy_every_fund_within_the_same_total():
    short, slow = PROFILES["short"], PROFILES["slow"]
    assert (short.strategy, slow.strategy) == ("dip", "trend")
    assert short.max_exposure == slow.max_exposure == 0.20
    prices = frame(range(100, 400))
    orders, _ = decide(FakeBroker(prices), slow, NOW)
    assert [o[2] for o in orders] == pytest.approx([100, 100])


# --- only real shares, paid for in full

def test_only_approved_funds_are_configured_and_traded(monkeypatch):
    monkeypatch.delitem(APPROVED, "SPY")
    assert all(s in ("SPUS", "HLAL") for p in PROFILES.values() for s in p.symbols)
    with pytest.raises(RuntimeError, match="approved"):
        decide(FakeBroker(), CFG, NOW)


def test_refuses_leverage_debt_and_short_positions():
    with pytest.raises(ValueError):
        Config(max_exposure=1.5)
    with pytest.raises(RuntimeError, match="owes"):
        decide(FakeBroker(cash=-1), CFG, NOW)
    with pytest.raises(RuntimeError, match="short"):
        decide(FakeBroker(positions={"X": -100}), CFG, NOW)


def test_shares_are_not_sold_before_they_settle():
    held = {"SPY": 200}
    assert decide(FakeBroker(DOWN, positions=held, new=["SPY"]), CFG, NOW)[0] == []
    assert decide(FakeBroker(DOWN, positions=held, new=["SPY"], equity=700), CFG, NOW)[0] == []
    assert decide(FakeBroker(DOWN, positions=held), CFG, NOW)[0] == [("sell", "SPY")]


def test_backtest_holds_until_settlement():
    # Buy signal on day 4, filled on day 5, which also turns the signal off.
    prices = frame([100, 100, 100, 110, 80, 70, 60])
    curve, gains, _ = simulate({"A": prices}, Config(**{**FAST.__dict__, "max_drawdown": 1.0}), 0, "2000")
    assert gains == [pytest.approx(70 / 110 - 1)]  # sold at the day 7 open, not day 6 (80)


# --- broker client

class Reply:
    def __init__(self, code=200, body=None):
        self.status_code, self.ok, self.content, self.text = code, code < 400, b"x", ""
        self.body = body or {}

    def json(self): return self.body


def client(monkeypatch, *replies):
    b, calls, queue = broker_mod.PaperBroker("k", "s"), [], list(replies)

    def request(method, url, **kw):
        calls.append((method, url, kw))
        r = queue.pop(0) if queue else Reply()
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(b.http, "request", request)
    monkeypatch.setattr(broker_mod.time, "sleep", lambda s: None)
    return b, calls


def test_client_only_talks_to_paper_account(monkeypatch):
    monkeypatch.setenv("APCA_API_BASE_URL", "https://api.alpaca.markets")
    b, calls = client(monkeypatch)
    b.buy("SPY", 12.345, "id1")
    b.sell_all("SPY")
    assert all(url.startswith("https://paper-api.alpaca.markets/") for _, url, _ in calls)
    assert calls[0][2]["json"]["time_in_force"] == "day"


def test_reads_are_retried(monkeypatch):
    b, calls = client(monkeypatch, Reply(503), requests.ConnectionError(), Reply(200, {"equity": "5"}))
    assert b.account() == {"equity": "5"} and len(calls) == 3
    b, calls = client(monkeypatch, Reply(401))
    with pytest.raises(RuntimeError):
        b.account()
    assert len(calls) == 1


@pytest.mark.parametrize("lookup,posts", [(Reply(200), 1), (Reply(404), 2)])
def test_a_lost_buy_is_resent_only_if_it_never_arrived(monkeypatch, lookup, posts):
    b, calls = client(monkeypatch, requests.Timeout(), lookup)
    b.buy("SPY", 10, "id1")
    assert sum(m == "POST" for m, _, _ in calls) == posts


def test_a_buy_is_not_resent_when_its_fate_is_unknown(monkeypatch):
    b, calls = client(monkeypatch, requests.Timeout(), Reply(500))
    with pytest.raises(RuntimeError, match="cannot tell"):
        b.buy("SPY", 10, "id1")
    assert sum(m == "POST" for m, _, _ in calls) == 1


def test_borrowing_is_switched_off_or_nothing_is_traded(monkeypatch):
    good = {"max_margin_multiplier": "1", "no_shorting": True, "max_options_trading_level": 0}
    b, calls = client(monkeypatch, Reply(200, good))
    b.forbid_borrowing()
    assert calls[0][0] == "PATCH" and calls[0][2]["json"] == good
    for bad in ({**good, "max_margin_multiplier": "4"}, {**good, "no_shorting": False}, {}):
        b, _ = client(monkeypatch, Reply(200, bad))
        with pytest.raises(RuntimeError, match="not trading"):
            b.forbid_borrowing()


def test_unsettled_means_bought_in_the_latest_session(monkeypatch):
    # Run on a Monday holiday: Friday is still the latest session.
    calendar = [{"date": "2026-01-15"}, {"date": "2026-01-16"}]
    orders = [{"symbol": "NEW", "side": "buy", "filled_at": "2026-01-16T14:30:01Z"},
              {"symbol": "OLD", "side": "buy", "filled_at": "2026-01-15T14:30:01Z"},
              {"symbol": "SOLD", "side": "sell", "filled_at": "2026-01-16T14:30:01Z"},
              {"symbol": "WAIT", "side": "buy", "filled_at": None}]
    b, _ = client(monkeypatch, Reply(200, calendar), Reply(200, orders))
    assert b.unsettled(datetime(2026, 1, 19, 18, 0, tzinfo=NEW_YORK)) == {"NEW"}
