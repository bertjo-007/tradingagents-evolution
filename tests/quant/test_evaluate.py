"""Agent evaluation: outcomes read from the snapshot, calibration measures,
forward decisions kept apart from historical ones."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pandas as pd
import pytest
from typer.testing import CliRunner

from tradingagents_quant import cli
from tradingagents_quant.config import QuantConfig
from tradingagents_quant.data.ingest import ingest
from tradingagents_quant.data.snapshot import SnapshotStore
from tradingagents_quant.evaluate import calibration, evaluate, outcomes
from tradingagents_quant.store.db import Database

from .fixtures import FakeProvider, synthetic_bars, yahoo_frame

N = 400
DAYS = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-02", periods=N)]
SPY = list(synthetic_bars(N, seed=1, drift=0.0004)["close"])
NVDA = list(synthetic_bars(N, seed=2, drift=0.0008, vol=0.02)["close"])
CONFIG = QuantConfig.model_validate({"universe": {"symbols": ["SPY", "NVDA"]}})


def _store(db):
    s = SnapshotStore(db)
    ingest(s, symbols=("SPY", "NVDA"), start=DAYS[0], end=DAYS[-1],
           fetch=FakeProvider({"SPY": yahoo_frame(DAYS, SPY), "NVDA": yahoo_frame(DAYS, NVDA)}),
           source="fixture", source_version="fixture 1", config=CONFIG,
           now=datetime(2030, 1, 1, tzinfo=UTC))
    return s


@pytest.fixture
def store():
    db = Database(":memory:")
    db.migrate()
    return _store(db)


def _decide(db, n, symbol, day, rating, gate="approved", created=None):
    db.execute(
        "INSERT INTO agent_decisions (decision_id, created_at, symbol, trade_date, final_rating, "
        "gate_status, snapshot_id, reports_sha256, decisions_json, verdict_json, sim_order_json, "
        "data_quality_json, config_fingerprint, code_version) VALUES "
        "(?, ?, ?, ?, ?, ?, NULL, 'x', '{}', ?, '{}', '{}', NULL, 'test')",
        (f"ad-{n}", created or f"{day}T21:00:00Z", symbol, day, rating, gate,
         json.dumps({"reasons": []})))


def _ret(closes, i, h=5):
    return closes[i + h] / closes[i] - 1


def test_outcomes_are_read_from_the_snapshot(store):
    db = store.db
    _decide(db, 1, "NVDA", DAYS[250], "Buy")
    _decide(db, 2, "SPY", DAYS[200], "Sell")
    _decide(db, 3, "NVDA", DAYS[-3], "Buy")  # not five days of data after it yet
    _decide(db, 4, "QQQ", DAYS[100], "Buy")  # not in the snapshot
    _decide(db, 5, "NVDA", DAYS[100], "Hold", created="2031-01-01T00:00:00Z")
    _decide(db, 6, "NVDA", DAYS[100], "Buy")
    by_id = {o.decision_id: o for o in outcomes(store, CONFIG)}
    nvda = by_id["ad-1"]
    assert nvda.status == "settled" and nvda.forward
    assert nvda.ret == pytest.approx(_ret(NVDA, 250))
    assert nvda.alpha == pytest.approx(_ret(NVDA, 250) - _ret(SPY, 250))
    spy = by_id["ad-2"]  # the benchmark itself: measured against cash
    assert spy.benchmark_ret == 0 and spy.alpha == pytest.approx(_ret(SPY, 200))
    assert by_id["ad-3"].status == "pending" and by_id["ad-4"].status == "no_data"
    assert not by_id["ad-5"].forward  # made long after its date: historical
    assert nvda.baseline_long in (True, False)
    assert by_id["ad-6"].baseline_long is None  # the baseline's 200-day line is still warming up


def test_historical_decisions_never_enter_the_headline(store):
    for i in range(10):
        _decide(store.db, i, "NVDA", DAYS[50 + 10 * i], "Buy", created="2031-01-01T00:00:00Z")
    result = evaluate(store, CONFIG)
    assert result["forward"]["decisions"] == 0 and result["historical"]["settled"] == 10
    assert any("historical" in n for n in result["notes"])
    assert any("no conclusion" in n for n in result["notes"])


def _outcome(rating, alpha, ret=None, baseline=True, gate="approved"):
    from tradingagents_quant.evaluate import Outcome

    return Outcome("x", "NVDA", "2020-01-01", rating, gate, True, "settled",
                   ret=alpha if ret is None else ret, benchmark_ret=0.0, alpha=alpha,
                   baseline_long=baseline)


def test_a_rating_that_orders_the_outcomes_is_calibrated():
    ratings = ["Sell", "Underweight", "Hold", "Overweight", "Buy"] * 8
    alphas = {"Sell": -0.03, "Underweight": -0.01, "Hold": 0.0005, "Overweight": 0.01, "Buy": 0.03}
    c = calibration([_outcome(r, alphas[r] + 0.0001 * i) for i, r in enumerate(ratings)])
    assert c["rank_ic"]["ic"] > 0.9 and c["rank_ic"]["low"] > 0.5
    assert c["brier"]["skill"] > 0 and c["brier"]["reference"] == 0.25
    assert c["hit_rate"]["rate"] == 1.0 and c["hit_rate"]["calls"] == 32
    assert list(c["by_rating"]) == ["Buy", "Overweight", "Hold", "Underweight", "Sell"]


def test_a_rating_that_says_nothing_is_not_called_informative():
    c = calibration([_outcome("Hold", a) for a in (-0.02, 0.01, 0.03, -0.01, 0.0)])
    assert c["rank_ic"]["ic"] is None and "the same" in c["rank_ic"]["note"]
    assert c["brier"]["skill"] == pytest.approx(0.0)
    assert "hit_rate" not in c


def test_the_veto_is_judged_paired_against_the_signal_alone():
    items = [_outcome("Sell", -0.05, ret=-0.04), _outcome("Sell", 0.02, ret=0.03),
             _outcome("Buy", 0.01, ret=0.02), _outcome("Sell", -0.01, ret=-0.02, baseline=False)]
    ab = calibration(items)["veto_ab"]
    # Vetoes act only where the signal was long: +0.04 and -0.03; the rest are zero.
    assert ab["n"] == 4 and ab["acted"] == 2
    assert ab["mean"] == pytest.approx((0.04 - 0.03) / 4)
    gate = calibration(items + [_outcome("Buy", -0.02, gate="blocked")])["gate"]
    assert gate["blocked"] == {"n": 1, "mean_alpha": -0.02}


def test_the_command_line_says_what_there_is(tmp_path):
    folder = tmp_path / "data"
    db = Database(folder / "taq.sqlite3")
    db.migrate()
    _store(db)
    _decide(db, 1, "NVDA", DAYS[100], "Buy")
    db.close()
    result = CliRunner().invoke(cli.app, ["evaluate"], env={"TAQ_DATA_DIR": str(folder)})
    assert result.exit_code == 0, result.output
    assert "forward decisions: 1 (1 settled" in result.output
    assert "no conclusion" in result.output
