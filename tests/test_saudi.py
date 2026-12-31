from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from tradebot import saudi

NOW = datetime(2026, 12, 31, 12, 0, tzinfo=saudi.RIYADH)


def stock(daily=0.0, noise=0.0, days=300, end="2026-12-30", volume=1000.0):
    ix = pd.bdate_range(end=end, periods=days)
    c = 100 * np.cumprod(1 + daily + noise * np.where(np.arange(days) % 2, 1, -1))
    return pd.DataFrame({"open": c, "close": c, "volume": volume, "total": c}, index=ix)


def market(n=12):
    return {str(1000 + i): stock(daily=i * 1e-4, noise=0.001) for i in range(n)}


def flat(values, start="2027-01-01"):
    c = np.array(values, float)
    return pd.DataFrame({"open": c, "close": c, "volume": 1.0, "total": c},
                        index=pd.date_range(start, periods=len(c)))


def test_ranking_prefers_strong_and_calm():
    t = saudi.rank({"strong": stock(0.001, 0.001), "wild": stock(0.001, 0.02), "weak": stock(-0.001, 0.02)})
    assert t.index[0] == "strong" and t.index[-1] == "weak"


def test_broken_old_and_thin_stocks_are_left_out(monkeypatch):
    broken = stock(0.001)
    broken.loc[broken.index[-50]:, "total"] *= 3
    assert "x" not in saudi.rank({"x": broken, "ok": stock()}).index
    assert "x" not in saudi.rank({"x": stock(end="2026-11-30"), "ok": stock()}).index
    assert "x" not in saudi.rank({"x": stock(days=200), "ok": stock()}).index
    monkeypatch.setattr(saudi, "MOST_TRADED", 1)
    assert list(saudi.rank({"x": stock(0.001, volume=1), "ok": stock()}).index) == ["ok"]


def test_impossible_jump_does_not_change_growth():
    p = stock(0.001)
    fixed = p.copy()
    fixed.loc[fixed.index[100]:, "total"] *= 0.25
    assert saudi.growth(fixed)[0].iloc[-1] == pytest.approx(saudi.growth(p)[0].iloc[-1], rel=0.002)


def test_pick_rules(monkeypatch):
    first = saudi.pick(market(), NOW, [])
    assert len(first["codes"]) == 10 and first["codes"][0] == "1011" and first["decided"] == "2026-12-31"
    with pytest.raises(RuntimeError, match="next review is on 2027-03-31"):
        saudi.pick(market(), NOW, [first])
    with pytest.raises(RuntimeError, match="too old"):
        saudi.pick({c: df.iloc[:-20] for c, df in market().items()}, NOW, [])
    with pytest.raises(RuntimeError, match="only 5"):
        saudi.pick(market(5), NOW, [])
    monkeypatch.setattr(saudi, "MAX_LIST_AGE", 10)
    with pytest.raises(RuntimeError, match="Sharia list"):
        saudi.pick(market(), NOW, [])


def test_replay_buys_after_the_decision_and_pays_costs():
    prices = {"A": flat([50, 100, 110, 110]), "B": flat([100, 100, 100, 90])}
    curve = saudi.replay([{"decided": "2027-01-01", "codes": ["A", "B"]}], prices, 1000)
    # Bought on 2 January at 100, not on the decision day at 50.
    keep = 1000 * (1 - saudi.COST)
    assert curve.tolist() == pytest.approx([keep, keep * 1.05, keep * 1.0])


def test_replay_changes_list_and_pays_only_for_what_changed():
    prices = {c: flat([100] * 6) for c in "ABC"}
    picks = [{"decided": "2027-01-01", "codes": ["A", "B"]}, {"decided": "2027-01-03", "codes": ["A", "C"]}]
    curve = saudi.replay(picks, prices, 1000)
    once = 1000 * (1 - saudi.COST)
    assert curve.iloc[-1] == pytest.approx(once * (1 - saudi.COST))  # half sold and half bought


def test_unfinished_day_is_ignored():
    p = stock(end="2026-12-31")
    assert saudi.finished(p, NOW).index[-1] == pd.Timestamp("2026-12-30")
    assert saudi.finished(p, NOW.replace(hour=16)).index[-1] == pd.Timestamp("2026-12-31")


def test_only_listed_stocks():
    names = saudi.approved()
    assert {"2222", "1120", "7010"} <= set(names)
    assert not {"1180", "1010", "1060", "4280", "4011"} & set(names)      # not on the list
    assert not any(c.startswith(("8", "9")) for c in names)               # insurers and funds


def test_download_treats_unknown_stock_as_no_prices(monkeypatch):
    class Reply:
        ok, status_code = False, 404
    monkeypatch.setattr(saudi.requests, "get", lambda *a, **k: Reply())
    assert saudi.download("0000").empty
    assert saudi.rank({"x": saudi.download("0000"), "ok": stock()}).index.tolist() == ["ok"]
