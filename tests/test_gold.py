import inspect
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from tradebot import gold
from tradebot.backtest import simulate
from tradebot.run import NEW_YORK

NOW = datetime(2026, 3, 13, 18, 0, tzinfo=NEW_YORK)  # Friday, after the close


def prices(n=600, drift=0.0003, seed=1):
    steps = np.random.default_rng(seed).normal(drift, 0.01, n)
    close = pd.Series(4000 * np.exp(np.cumsum(steps)), index=pd.bdate_range(end="2026-03-13", periods=n))
    return pd.DataFrame({k: close for k in ("open", "high", "low", "close")})


def run(p, cfg, start, money=1.0):
    want, trend = (s.loc[start:] for s in gold.signals(p, cfg))
    return gold.replay(p["close"].loc[start:], want, trend, cfg, money)


def test_virtual_account_matches_the_backtest():
    p = prices(drift=0.0005)
    for cfg in (gold.GOLD, replace(gold.GOLD, sma_days=200, rebalance_step=0.10)):
        start = str(p.index[350].date())
        a = run(p, cfg, start)
        curve, _, halted = simulate({gold.SYMBOL: p}, cfg, gold.COST, start)
        assert not halted and a.value == pytest.approx(curve.iloc[-1], rel=0.01)  # settlement days differ
        assert a.cash >= -1e-9 and a.grams >= 0 and len(a.curve) == len(curve)


def test_first_day_is_an_alert_and_fills_the_next_day():
    p = prices(drift=0.002)
    first = gold.alert(p, "2026-03-13", 1000, NOW)
    assert first.startswith("تنبيه شراء") and "1,000 كاش" in first
    a = run(p, gold.GOLD, str(p.index[-2].date()), 1000)
    assert [t[1] for t in a.trades] == ["buy"] and a.cash < 1000


def test_loss_limit_sells_everything_until_the_trend_is_up():
    close = pd.Series([100, 100, 70, 70, 70, 80, 90, 90.0], index=pd.bdate_range("2026-01-01", periods=8))
    cfg, want = replace(gold.GOLD, max_daily_loss=1.0), close * 0 + 1.0
    out = gold.replay(close, want, want * 0, cfg, 1000)
    assert [t[1] for t in out.trades] == ["buy", "sell"] and out.halted and out.grams == 0
    back = gold.replay(close, want, close >= 80, cfg, 1000)
    assert [t[1] for t in back.trades] == ["buy", "sell", "buy"] and not back.halted
    assert back.trades[2][0] == close.index[6].date()  # the day after the trend turned up


def test_bad_prices_stop_the_alert():
    with pytest.raises(RuntimeError, match="too old"):
        gold.alert(prices().iloc[:-10], "2026-01-05", 1000, NOW)
    with pytest.raises(ValueError, match="need more"):
        gold.alert(prices(n=250), "2026-01-05", 1000, NOW)


def test_gold_code_has_no_way_to_trade():
    source = inspect.getsource(gold)
    assert "broker" not in source and "requests" not in source
