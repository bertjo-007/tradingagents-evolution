"""The research loop: one pass, started by hand or by a scheduler.

A pass is a funnel with two stages, so that the expensive part only runs
where the cheap part points:

1. **Deterministic, free.** For every instrument in the latest snapshot, the
   pass records the market regime, which library rules are long at the last
   bar, and the 12-1 month momentum. Instruments in an up regime, ordered by
   momentum, are the candidates. This ordering decides where analysis is
   spent; it is not a trading signal and it is not validated. Every paper
   account is then advanced over the days it has not seen, and the pass notes
   where each strategy version stands in its lifecycle and what the trade
   review of each account finds.
2. **Agents, paid, optional.** Only if asked for (``agents > 0``) and, unless
   the run replays recorded answers, only with an explicit confirmation: the
   agent graph analyses the top candidates, each checked by the risk gate,
   within the token budget per run and per day. A budget stop ends the stage,
   not the pass.

The pass reads the configuration and changes nothing in it. The configuration
is immutable (frozen), and no function here writes a file other than the
database. Risk limits are the configuration's.

Each pass is stored once, when it ends, in ``research_runs`` (append-only).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from tradingagents_quant import PAPER_LABEL
from tradingagents_quant.data.snapshot import SnapshotStore
from tradingagents_quant.errors import ConfigError, QuantError
from tradingagents_quant.store.db import utc_now

UP = ("up", "strong_up")
SKIP_RULES = ("buy_and_hold", "cash")


@dataclass
class ResearchRun:
    run_id: str
    started_at: str
    status: str = "complete"
    finished_at: str = ""
    snapshot_id: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)


def screen(store: SnapshotStore, snapshot_id: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Regime, long rules and momentum of every instrument at its last bar."""
    from tradingagents_quant import regime
    from tradingagents_quant.sim.prices import signal_frame
    from tradingagents_quant.sim.runner import load_market
    from tradingagents_quant.strategy.library import RULES

    rows, notes = [], []
    for info in store.get(snapshot_id).series:
        try:
            market = load_market(store, snapshot_id, info.symbol, end=None)[0]
        except QuantError as exc:
            notes.append(f"{info.symbol} left out of the screen: {exc}")
            continue
        signals = signal_frame(market, "total_return")
        labels = regime.classify(signals)
        long_rules = []
        for key, rule in RULES.items():
            if key in SKIP_RULES:
                continue
            value = float(rule.signal(signals, {}).iloc[-1])
            if not math.isnan(value) and value > 0:
                long_rules.append(key)
        tr = signals["close"].to_numpy()
        momentum = float(tr[-22] / tr[-253] - 1.0) if len(tr) >= 253 else None
        rows.append({"symbol": info.symbol, "as_of": signals.index[-1].strftime("%Y-%m-%d"),
                     "trend": labels["trend"].iloc[-1],
                     "volatility": labels["volatility"].iloc[-1],
                     "momentum_12_1": momentum, "long_rules": long_rules})
    return rows, notes


def candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Instruments in an up regime with a momentum figure, strongest first."""
    up = [r for r in rows if r["trend"] in UP and r["momentum_12_1"] is not None]
    return sorted(up, key=lambda r: (-r["momentum_12_1"], r["symbol"]))


def run_research(
    store: SnapshotStore, config, *, agents: int = 0, confirm: bool = False,
    agent_mode: str | None = None, agent_runner: Callable[..., Any] | None = None,
    today: date | None = None,
) -> ResearchRun:
    from tradingagents_quant import lifecycle
    from tradingagents_quant.paper.account import list_accounts
    from tradingagents_quant.paper.runner import run_account
    from tradingagents_quant.provenance import code_version
    from tradingagents_quant.review import paper_trades, review

    mode = agent_mode or config.agents.llm_cache
    if agents < 0:
        raise ConfigError("the number of agent analyses cannot be negative")
    if agents and mode != "replay" and not confirm:
        from tradingagents_quant.bridge.runner import cost_warning

        raise ConfigError(f"{cost_warning(config)}, for {agents} analyses. Confirm it, or "
                          "replay recorded answers.")
    started = utc_now()
    run = ResearchRun("rr-" + hashlib.sha256(f"{started}|{time.time_ns()}".encode())
                      .hexdigest()[:12], started)
    s: dict[str, Any] = {"label": PAPER_LABEL, "notes": [], "errors": []}
    run.summary = s
    db = store.db
    try:
        snap = store.latest()
        if snap is None:
            raise QuantError("no snapshot yet: run `taq ingest` first")
        run.snapshot_id = snap.snapshot_id
        # 1. the free, deterministic stage
        rows, notes = screen(store, snap.snapshot_id)
        s["notes"] += notes
        s["screen"] = rows
        chosen = candidates(rows)
        s["candidates"] = [r["symbol"] for r in chosen]
        today = today or date.today()
        last = max((r["as_of"] for r in rows), default=None)
        if last is not None:
            age = (today - date.fromisoformat(last)).days
            s["data_age_days"] = age
            if age > config.data.max_stale_days:
                s["notes"].append(f"the latest bar is {age} days old; run `taq ingest` (or "
                                  "`taq research run --ingest`) for current data")
        s["paper"] = []
        for account in list_accounts(db):
            try:
                p = run_account(store, account, config)
                trades, costs = paper_trades(db, account.account_id)
                s["paper"].append({
                    "name": account.name, "days": len(p.days), "status": p.status,
                    "equity": None if math.isnan(p.equity) else p.equity,
                    "fills": len(p.fills), "risk_refusals": p.risk_refusals,
                    "review": review(trades, costs=costs)["findings"]})
            except QuantError as exc:
                s["errors"].append(f"paper account {account.name}: {exc}")
        s["lifecycle"] = [{"name": x.name, "version": x.version, "stage": x.stage,
                           "reasons": list(x.reasons)} for x in lifecycle.stages(db)]
        # 2. the paid, optional stage
        s["agents"] = []
        if agents:
            if agent_runner is None:
                from tradingagents_quant.bridge.runner import run_agent as agent_runner
            for row in chosen[:agents]:
                try:
                    a = agent_runner(config, row["symbol"], row["as_of"], mode=mode)
                except Exception as exc:  # one analysis failing does not end the pass
                    s["errors"].append(f"agent analysis of {row['symbol']}: "
                                       f"{type(exc).__name__}: {exc}")
                    continue
                s["agents"].append(a.to_dict())
                if a.budget_stop:
                    run.status = "stopped"
                    s["notes"].append(f"token budget reached at {row['symbol']}; the remaining "
                                      "candidates were not analysed")
                    break
                if a.error:
                    s["errors"].append(f"agent analysis of {row['symbol']}: {a.error}")
            if len(chosen) < agents:
                s["notes"].append(f"{len(chosen)} candidate(s) for {agents} requested analyses")
        if s["errors"] and run.status == "complete":
            run.status = "stopped"
    except QuantError as exc:
        run.status = "failed"
        s["errors"].append(str(exc))
    run.finished_at = utc_now()
    db.execute(
        "INSERT INTO research_runs (run_id, started_at, finished_at, status, snapshot_id, "
        "config_fingerprint, code_version, summary_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (run.run_id, run.started_at, run.finished_at, run.status, run.snapshot_id,
         config.fingerprint(), code_version(), json.dumps(s, default=str)))
    return run


def runs(db, limit: int = 50) -> list[dict[str, Any]]:
    return [{**{k: r[k] for k in ("run_id", "started_at", "finished_at", "status",
                                   "snapshot_id", "config_fingerprint", "code_version")},
             "summary": json.loads(r["summary_json"])}
            for r in db.query("SELECT * FROM research_runs ORDER BY started_at DESC LIMIT ?",
                              (limit,))]
