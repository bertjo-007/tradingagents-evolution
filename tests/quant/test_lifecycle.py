"""The strategy lifecycle: derived from evidence, never set by hand, and no
step to paper trading without a validation."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pandas as pd
import pytest
from typer.testing import CliRunner

from tradingagents_quant import cli, lifecycle
from tradingagents_quant.config import QuantConfig
from tradingagents_quant.data.ingest import ingest
from tradingagents_quant.data.snapshot import SnapshotStore
from tradingagents_quant.lifecycle import LifecycleError
from tradingagents_quant.paper.account import open_account
from tradingagents_quant.paper.runner import run_account
from tradingagents_quant.sim.persist import save
from tradingagents_quant.sim.runner import run_backtest
from tradingagents_quant.sim.walkforward import WalkForwardDesign, run_walkforward
from tradingagents_quant.store.db import Database
from tradingagents_quant.strategy.spec import StrategySpec

from .fixtures import FakeProvider, synthetic_bars, trending_closes, yahoo_frame

N = 2600
DAYS = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2010-01-04", periods=N)]
CONFIG = QuantConfig.model_validate({"universe": {"symbols": ["SPY", "TLT"]}})
FRAMES = {"SPY": yahoo_frame(DAYS, trending_closes(N)),
          # A steady riser: being out of it only costs. Trend following cannot win here.
          "TLT": yahoo_frame(DAYS, list(synthetic_bars(N, seed=5, drift=0.0006, vol=0.008)["close"]))}


def _design(symbol="SPY"):
    return WalkForwardDesign(rule="trend_following", symbols=(symbol,),
                             grid={"window": [50, 100]}, train_years=3, validation_years=1,
                             test_years=1, min_oos_trades=0)


def _ingest(store):
    ingest(store, symbols=("SPY", "TLT"), start=DAYS[0], end=DAYS[-1],
           fetch=FakeProvider(FRAMES), source="fixture", source_version="fixture 1",
           config=CONFIG, now=datetime(2030, 1, 1, tzinfo=UTC))


@pytest.fixture
def store():
    db = Database(":memory:")
    db.migrate()
    s = SnapshotStore(db)
    _ingest(s)
    return s


@pytest.fixture
def validated(store):
    report = run_walkforward(store, _design(), CONFIG)
    assert report.verdict == "validated", report.reasons
    return report.experiment_id


def test_a_version_moves_on_only_with_evidence(store, validated):
    db = store.db
    spec = StrategySpec(name="tf", rule="trend_following", params={"window": 50},
                        symbols=("SPY",))
    assert lifecycle.stage_of(db, lifecycle.deployable_version(db, validated)).stage == "validation"
    save(db, run_backtest(store, spec, CONFIG))
    stage = lifecycle.stage_of(db, spec.version_hash())
    assert stage.stage == "backtesting" and "no validation" in stage.reasons[0]

    version = lifecycle.deployable_version(db, validated)
    stage = lifecycle.stage_of(db, version)
    assert stage.evidence["validated_by"] == validated and "ready for paper" in stage.reasons[0]

    account = lifecycle.promote(store, validated, name="tf-paper", config=CONFIG,
                                start=DAYS[2300])
    assert lifecycle.stage_of(db, version).stage == "paper"
    run_account(store, account, CONFIG)
    after = lifecycle.stage_of(db, version)
    assert after.stage in ("paper", "under_review")
    assert account.spec.version_hash() == version


def test_only_a_validated_experiment_goes_to_paper(store):
    failed = run_walkforward(store, _design("TLT"), CONFIG)
    assert failed.verdict != "validated"
    with pytest.raises(LifecycleError, match="not validated"):
        lifecycle.promote(store, failed.experiment_id, name="x", config=CONFIG)
    with pytest.raises(LifecycleError, match="no experiment"):
        lifecycle.promote(store, "wf-none", name="x", config=CONFIG)
    assert store.db.query_one("SELECT COUNT(*) FROM paper_accounts")[0] == 0


def test_a_paper_account_without_validation_is_exploratory(store):
    spec = StrategySpec(name="guess", rule="breakout", symbols=("SPY",))
    open_account(store, name="try", spec=spec, config=CONFIG, start=DAYS[-50])
    stage = lifecycle.stage_of(store.db, spec.version_hash())
    assert stage.stage == "research"
    assert any("exploratory, not a promotion" in r for r in stage.reasons)
    assert not lifecycle.is_validated(store.db, spec.version_hash())


def test_a_suspended_paper_account_puts_the_version_under_review(store, validated):
    tight = QuantConfig.model_validate({"universe": {"symbols": ["SPY", "TLT"]},
                                        "risk": {"max_drawdown": 0.01}})
    account = lifecycle.promote(store, validated, name="tight", config=tight, start=DAYS[2000])
    run_account(store, account, tight)
    stage = lifecycle.stage_of(store.db, lifecycle.deployable_version(store.db, validated))
    assert stage.stage == "under_review"
    assert any("suspended at its drawdown limit" in r for r in stage.reasons)
    with pytest.raises(LifecycleError, match="under_review"):
        lifecycle.promote(store, validated, name="again", config=CONFIG)


def test_a_suspension_by_hand_is_recorded_with_its_reason(store, validated):
    db = store.db
    version = lifecycle.deployable_version(db, validated)
    with pytest.raises(LifecycleError, match="needs a reason"):
        lifecycle.record_review(db, version, "suspend", "  ")
    with pytest.raises(LifecycleError, match="not suspended"):
        lifecycle.record_review(db, version, "reinstate", "fine")
    with pytest.raises(LifecycleError, match="no strategy version"):
        lifecycle.record_review(db, "0" * 16, "suspend", "x")
    lifecycle.record_review(db, version, "suspend", "data vendor under review")
    stage = lifecycle.stage_of(db, version)
    assert stage.stage == "suspended" and "data vendor under review" in stage.reasons[0]
    with pytest.raises(LifecycleError, match="suspended"):
        lifecycle.promote(store, validated, name="x", config=CONFIG)
    lifecycle.record_review(db, version, "reinstate", "vendor checked")
    assert lifecycle.stage_of(db, version).stage == "validation"
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        db.execute("UPDATE strategy_reviews SET reason = 'x'")


def test_versions_used_only_as_benchmarks_are_not_listed(store, validated):
    names = {s.name for s in lifecycle.stages(store.db)}
    assert "trend_following walk-forward" in names
    assert not any(n.startswith("buy_and_hold") for n in names)
    assert {s.stage for s in lifecycle.stages(store.db)} <= set(lifecycle.STAGES)


# -- command line ----------------------------------------------------------------------


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_provider", lambda: (FakeProvider(FRAMES), "fixture", "fixture 1"))
    env = {"TAQ_DATA_DIR": str(tmp_path / "data"), "TAQ_UNIVERSE_SYMBOLS": "SPY,TLT"}

    def invoke(*args):
        return CliRunner().invoke(cli.app, list(args), env=env)

    invoke.db = lambda: Database(tmp_path / "data" / "taq.sqlite3")
    assert invoke("ingest", "--symbols", "SPY,TLT", "--end", DAYS[-1]).exit_code == 0
    return invoke


def test_the_command_line_refuses_an_unvalidated_paper_account(run):
    refused = run("paper", "open", "--name", "x", "--strategy", "breakout")
    assert refused.exit_code == 2 and "not validated" in refused.output
    assert "--exploratory" in refused.output
    opened = run("paper", "open", "--name", "x", "--strategy", "breakout", "--exploratory")
    assert opened.exit_code == 0 and "exploratory" in opened.output


def test_the_command_line_promotes_and_lists(run):
    wf = run("walkforward", "--strategy", "trend_following", "--symbol", "SPY", "--grid",
             "window=50,100", "--train-years", "3", "--validation-years", "1",
             "--test-years", "1", "--min-trades", "0")
    assert wf.exit_code == 0, wf.output
    db = run.db()
    (experiment,) = [r[0] for r in db.query("SELECT experiment_id FROM experiments")]
    db.close()
    listing = run("lifecycle")
    assert listing.exit_code == 0 and "validation" in listing.output
    promoted = run("lifecycle", "promote", "--experiment", experiment, "--name", "tf",
                   "--start", DAYS[2400])
    assert promoted.exit_code == 0, promoted.output
    assert "PAPER TRADE — NOT REAL MONEY" in promoted.output
    assert "paper" in run("lifecycle").output
    db = run.db()
    version = lifecycle.deployable_version(db, experiment)
    db.close()
    suspended = run("lifecycle", "suspend", "--version", version, "--reason", "review")
    assert suspended.exit_code == 0 and "now suspended" in suspended.output
    assert run("lifecycle", "reinstate", "--version", version, "--reason", "ok").exit_code == 0
