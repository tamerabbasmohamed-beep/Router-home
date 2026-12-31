import inspect
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from tradebot import gold
from tradebot.backtest import simulate
from tradebot.run import NEW_YORK
from tradebot.strategy import target_positions

NOW = datetime(2026, 3, 13, 18, 0, tzinfo=NEW_YORK)  # Friday, after the close


def prices(n=600, drift=0.0003, seed=1):
    steps = np.random.default_rng(seed).normal(drift, 0.01, n)
    close = pd.Series(4000 * np.exp(np.cumsum(steps)), index=pd.bdate_range(end="2026-03-13", periods=n))
    return pd.DataFrame({k: close for k in ("open", "high", "low", "close")})


@pytest.mark.parametrize("drift", [0.0005, -0.002])  # the second one falls until the loss limit
def test_virtual_account_matches_the_backtest(drift):
    p = prices(drift=drift)
    start = str(p.index[250].date())
    a = gold.replay(p["close"].loc[start:], target_positions(p, gold.GOLD).loc[start:], gold.GOLD, 1.0)
    curve, _, halted = simulate({gold.SYMBOL: p}, gold.GOLD, gold.COST, start)
    assert a.value == pytest.approx(curve.iloc[-1], rel=0.01)  # share settlement days differ slightly
    assert a.halted == bool(halted) == (drift < 0)
    assert a.cash >= -1e-9 and a.grams >= 0


def test_first_day_is_an_alert_and_fills_the_next_day():
    p = prices(drift=0.002)
    first = gold.alert(p, "2026-03-13", 1000, NOW)
    assert first.startswith("تنبيه شراء") and "1,000 كاش" in first
    a = gold.replay(p["close"].iloc[-2:], target_positions(p, gold.GOLD).iloc[-2:], gold.GOLD, 1000)
    assert [t[1] for t in a.trades] == ["buy"] and a.cash < 1000


def test_loss_limit_sells_everything_and_stays_out():
    close = pd.Series([100, 100, 70, 70, 200, 200.0], index=pd.bdate_range("2026-01-01", periods=6))
    a = gold.replay(close, close * 0 + 1.0, replace(gold.GOLD, max_daily_loss=1.0), 1000)
    assert [t[1] for t in a.trades] == ["buy", "sell"]
    assert a.halted and a.grams == 0


def test_bad_prices_stop_the_alert():
    with pytest.raises(RuntimeError, match="too old"):
        gold.alert(prices().iloc[:-10], "2026-01-05", 1000, NOW)
    with pytest.raises(ValueError, match="need more"):
        gold.alert(prices(n=150), "2026-01-05", 1000, NOW)


def test_gold_code_has_no_way_to_trade():
    source = inspect.getsource(gold)
    assert "broker" not in source and "requests" not in source
