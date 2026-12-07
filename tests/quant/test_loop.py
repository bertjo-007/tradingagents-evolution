"""The research loop: a free deterministic stage, a paid agent stage only on
request, a record of every pass, and no way to change its own limits."""

from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime

import pandas as pd
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from tradingagents_quant import cli
from tradingagents_quant.bridge.runner import AgentRun
from tradingagents_quant.config import QuantConfig, load_config
from tradingagents_quant.data.ingest import ingest
from tradingagents_quant.data.snapshot import SnapshotStore
from tradingagents_quant.errors import ConfigError
from tradingagents_quant.loop import candidates, run_research, runs, screen
from tradingagents_quant.paper.account import open_account
from tradingagents_quant.store.db import Database
from tradingagents_quant.strategy.spec import StrategySpec

from .fixtures import FakeProvider, synthetic_bars, yahoo_frame

N = 600
DAYS = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2016-01-04", periods=N)]
LAST = date.fromisoformat(DAYS[-1])
FRAMES = {
    "SPY": yahoo_frame(DAYS, list(synthetic_bars(N, seed=1, drift=0.001, vol=0.004)["close"])),
    "QQQ": yahoo_frame(DAYS, list(synthetic_bars(N, seed=2, drift=0.002, vol=0.004)["close"])),
    "TLT": yahoo_frame(DAYS, list(synthetic_bars(N, seed=3, drift=-0.001, vol=0.004)["close"])),
}
CONFIG = QuantConfig.model_validate({"universe": {"symbols": list(FRAMES)}})


def _fill(db):
    s = SnapshotStore(db)
    ingest(s, symbols=tuple(FRAMES), start=DAYS[0], end=DAYS[-1], fetch=FakeProvider(FRAMES),
           source="fixture", source_version="fixture 1", config=CONFIG,
           now=datetime(2030, 1, 1, tzinfo=UTC))
    return s


@pytest.fixture
def store():
    db = Database(":memory:")
    db.migrate()
    return _fill(db)


class FakeAgents:
    """Stands in for the agent graph: records who was asked, answers on script."""

    def __init__(self, stop_at: str | None = None):
        self.asked: list[tuple[str, str, str]] = []
        self.stop_at = stop_at

    def __call__(self, cfg, symbol, day, *, mode):
        self.asked.append((symbol, day, mode))
        run = AgentRun(symbol, day, mode, rating="Buy", tokens=1000,
                       verdict={"status": "approved", "decision_id": f"ad-{symbol}"})
        if symbol == self.stop_at:
            run.error, run.error_type = "BudgetExceeded: day budget", "BudgetExceeded"
        return run


def test_the_screen_orders_up_regimes_by_momentum(store):
    rows, notes = screen(store, store.latest().snapshot_id)
    assert {r["symbol"] for r in rows} == set(FRAMES) and notes == []
    by = {r["symbol"]: r for r in rows}
    assert by["TLT"]["trend"] in ("down", "strong_down")
    assert "trend_following" in by["QQQ"]["long_rules"]
    assert not {"buy_and_hold", "cash"} & set(by["QQQ"]["long_rules"])
    order = [r["symbol"] for r in candidates(rows)]
    assert order == ["QQQ", "SPY"]  # TLT is falling; QQQ rose faster than SPY


def test_a_pass_without_agents_costs_nothing_and_is_recorded(store):
    spec = StrategySpec(name="tf", rule="trend_following", params={"window": 30},
                        symbols=("SPY",))
    open_account(store, name="explore", spec=spec, config=CONFIG, start=DAYS[400])
    agents = FakeAgents()
    run = run_research(store, CONFIG, agent_runner=agents, today=LAST)
    assert run.status == "complete" and agents.asked == []
    s = run.summary
    assert s["candidates"] == ["QQQ", "SPY"] and s["agents"] == []
    (paper,) = s["paper"]
    assert paper["name"] == "explore" and paper["days"] == N - 400 and paper["review"]
    assert {x["stage"] for x in s["lifecycle"]} == {"research"}
    (stored,) = runs(store.db)
    assert stored["run_id"] == run.run_id and stored["summary"]["candidates"] == ["QQQ", "SPY"]
    assert stored["config_fingerprint"] == CONFIG.fingerprint()
    again = run_research(store, CONFIG, today=LAST)
    assert again.summary["paper"][0]["days"] == 0
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        store.db.execute("UPDATE research_runs SET status = 'failed'")


def test_agents_cost_money_and_need_a_confirmation(store):
    agents = FakeAgents()
    with pytest.raises(ConfigError, match="costs money"):
        run_research(store, CONFIG, agents=2, agent_runner=agents, agent_mode="record")
    assert agents.asked == [] and runs(store.db) == []
    replay = run_research(store, CONFIG, agents=1, agent_runner=agents, agent_mode="replay",
                          today=LAST)
    assert replay.status == "complete" and agents.asked == [("QQQ", DAYS[-1], "replay")]


def test_only_the_top_candidates_are_analysed_until_the_budget_stops(store):
    agents = FakeAgents(stop_at="QQQ")
    run = run_research(store, CONFIG, agents=3, confirm=True, agent_runner=agents,
                       agent_mode="record", today=LAST)
    assert [a[0] for a in agents.asked] == ["QQQ"]  # stopped at the first
    assert run.status == "stopped"
    assert any("token budget" in n for n in run.summary["notes"])
    fine = FakeAgents()
    run = run_research(store, CONFIG, agents=3, confirm=True, agent_runner=fine,
                       agent_mode="record", today=LAST)
    assert [a[0] for a in fine.asked] == ["QQQ", "SPY"]
    assert any("2 candidate(s) for 3" in n for n in run.summary["notes"])


def test_the_loop_cannot_change_its_own_limits(tmp_path, store):
    path = tmp_path / "taq.toml"
    path.write_text("[risk]\nmax_drawdown = 0.2\n", encoding="utf-8")
    cfg = load_config(path, environ={})
    before, text = cfg.fingerprint(), path.read_bytes()

    def greedy(config, symbol, day, *, mode):
        config.risk.max_drawdown = 0.9  # an analysis that wants more room
        raise AssertionError("unreachable: the configuration is immutable")

    with pytest.raises(ValidationError):
        cfg.risk.max_drawdown = 0.9
    run = run_research(store, cfg, agents=1, confirm=True, agent_runner=greedy,
                       agent_mode="record", today=LAST)
    assert cfg.risk.max_drawdown == 0.2 and cfg.fingerprint() == before
    assert path.read_bytes() == text
    assert run.status == "stopped"
    assert any("ValidationError" in e for e in run.summary["errors"])


def test_a_pass_without_data_fails_and_says_why():
    db = Database(":memory:")
    db.migrate()
    run = run_research(SnapshotStore(db), CONFIG, today=LAST)
    assert run.status == "failed" and "taq ingest" in run.summary["errors"][0]
    assert runs(db)[0]["status"] == "failed"


def test_old_data_is_pointed_out(store):
    run = run_research(store, CONFIG, today=date(2030, 1, 1))
    assert run.summary["data_age_days"] > 1000
    assert any("taq ingest" in n for n in run.summary["notes"])


def test_the_command_line_runs_and_lists_passes(tmp_path):
    folder = tmp_path / "data"
    db = Database(folder / "taq.sqlite3")
    db.migrate()
    _fill(db)
    db.close()
    env = {"TAQ_DATA_DIR": str(folder)}
    runner = CliRunner()
    empty = runner.invoke(cli.app, ["research", "list"], env=env)
    assert "no research pass yet" in empty.output
    result = runner.invoke(cli.app, ["research", "run"], env=env)
    assert result.exit_code == 0, result.output
    assert "PAPER TRADE — NOT REAL MONEY" in result.output
    assert "3 instruments, 2 in an up regime: QQQ, SPY" in result.output
    refused = runner.invoke(cli.app, ["research", "run", "--agents", "1"], env=env)
    assert refused.exit_code == 2 and "costs money" in refused.output
    listing = runner.invoke(cli.app, ["research", "list"], env=env)
    assert listing.exit_code == 0 and "complete" in listing.output
