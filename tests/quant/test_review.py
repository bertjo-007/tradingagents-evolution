"""Trade review: counts and shares from stored trades, and round trips rebuilt
from a paper ledger that add up to the account's result."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from tradingagents_quant.config import QuantConfig
from tradingagents_quant.data.ingest import ingest
from tradingagents_quant.data.snapshot import SnapshotStore
from tradingagents_quant.paper import ledger
from tradingagents_quant.paper.account import open_account
from tradingagents_quant.paper.runner import run_account, summary
from tradingagents_quant.review import backtest_trades, paper_trades, review
from tradingagents_quant.sim.persist import save
from tradingagents_quant.sim.runner import run_backtest
from tradingagents_quant.store.db import Database
from tradingagents_quant.strategy.spec import ExitSpec, StrategySpec

from .fixtures import FakeProvider, synthetic_bars, yahoo_frame


def _t(pnl, reason="exit_signal", regime="up/normal", bars=10, day="2020-01-01", symbol="SPY"):
    return {"pnl": pnl, "return_pct": pnl / 1000, "holding_bars": bars, "exit_reason": reason,
            "entry_regime": regime, "entry_date": day, "symbol": symbol}


def test_nothing_closed_is_said_plainly():
    r = review([_t(0.0, reason="open")])
    assert r["trades"] == 0 and r["open"] == 1 and r["findings"] == ["no closed trade to review"]


def test_counts_groups_and_streaks():
    trades = ([_t(100, day=f"2020-01-0{i}") for i in range(1, 4)]
              + [_t(-50, reason="stop_loss", regime="down/high", bars=3, day=f"2020-02-0{i}")
                 for i in range(1, 7)]
              + [_t(0.0, reason="open", day="2020-03-01")])
    r = review(trades, costs=60.0)
    assert (r["trades"], r["open"], r["wins"], r["losses"]) == (9, 1, 3, 6)
    assert r["win_rate"] == pytest.approx(1 / 3)
    assert r["pnl"] == pytest.approx(0.0) and r["gross_loss"] == pytest.approx(-300)
    assert r["longest_losing_streak"] == 6
    assert r["by_exit"]["stop_loss"]["trades"] == 6 and r["by_exit"]["stop_loss"]["win_rate"] == 0
    assert list(r["by_exit"])[0] == "stop_loss"  # worst first
    assert r["worst"][0]["pnl"] == -50 and r["best"][0]["pnl"] == 100
    assert r["cost_share"] == pytest.approx(1.0)  # 60 of a gross 60
    text = " | ".join(r["findings"])
    assert "costs took 100% of the gross result" in text
    assert "6 losing trades in a row" in text and "only 9 closed trades" in text


def test_a_group_is_called_out_only_when_it_carries_more_than_its_share():
    even = [_t(-10, reason=r, day=f"2020-01-{i + 10}") for i, r in
            enumerate(["exit_signal", "stop_loss"] * 20)]
    assert not any(f.startswith("exit ") for f in review(even)["findings"])
    skewed = even + [_t(-200, reason="time_stop", day=f"2020-03-{i + 10}") for i in range(4)]
    found = [f for f in review(skewed)["findings"] if f.startswith("exit time_stop")]
    assert found and "of the losses from" in found[0]


DAYS = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2015-01-05", periods=700)]
CONFIG = QuantConfig.model_validate({"universe": {"symbols": ["SPY"]},
                                     "risk": {"max_position_weight": 1.0}})


@pytest.fixture
def store():
    db = Database(":memory:")
    db.migrate()
    s = SnapshotStore(db)
    closes = synthetic_bars(700, seed=9, drift=0.0003)["close"]
    ingest(s, symbols=("SPY",), start=DAYS[0], end=DAYS[-1],
           fetch=FakeProvider({"SPY": yahoo_frame(DAYS, list(closes))}), source="fixture",
           source_version="fixture 1", config=CONFIG, now=datetime(2030, 1, 1, tzinfo=UTC))
    return s


SPEC = StrategySpec(name="tf", rule="trend_following", params={"window": 20}, symbols=("SPY",),
                    exits=ExitSpec(stop_loss="percent", stop_value=0.05))


def test_a_backtest_review_reads_its_stored_trades(store):
    bt = run_backtest(store, SPEC, CONFIG)
    run_id = save(store.db, bt)
    trades, costs = backtest_trades(store.db, run_id)
    r = review(trades, costs=costs)
    assert r["trades"] == bt.metrics["trades"] and costs == bt.metrics["total_costs"]
    assert set(r["by_exit"]) == set(bt.metrics["exit_reasons"])
    assert sum(g["trades"] for g in r["by_regime"].values()) == r["trades"]
    with pytest.raises(KeyError):
        backtest_trades(store.db, "bt-none")


def test_paper_round_trips_add_up_to_the_accounts_result(store):
    """Run once to find the last day the account is flat, then run a twin up to
    that day: its whole result must be the sum of its closed round trips."""
    first = open_account(store, name="probe", spec=SPEC, config=CONFIG, start=DAYS[300])
    run_account(store, first, CONFIG)
    flat = [e["date"] for e in ledger.entries(store.db, first.account_id, ("day",))
            if not e["positions"]]
    fills = {e["date"] for e in ledger.entries(store.db, first.account_id, ("fill",))}
    end = max(d for d in flat if d in fills)  # flat after a closing fill
    twin = open_account(store, name="twin", spec=SPEC, config=CONFIG, start=DAYS[300])
    run_account(store, twin, CONFIG, until=end)
    trades, costs = paper_trades(store.db, twin.account_id)
    assert trades and all(t["exit_reason"] != "open" for t in trades)
    result = summary(store, twin)["equity"] - twin.initial_cash
    assert sum(t["pnl"] for t in trades) == pytest.approx(result, abs=1e-6)
    assert costs > 0
    assert {t["exit_reason"] for t in trades} <= {"exit_signal", "stop_loss"}
