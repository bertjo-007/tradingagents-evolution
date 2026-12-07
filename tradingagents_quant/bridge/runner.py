"""One agent analysis, checked by the risk gate: what ``taq agent`` and the
research loop both run.

The agent framework is imported inside the function only, so that importing
this module neither loads a ``.env`` nor pulls in langchain (see
docs/ARCHITEKTUR.md, import boundary).
"""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from tradingagents_quant import paths
from tradingagents_quant.errors import ConfigError

MODES = ("record", "replay", "off")


@dataclass
class AgentRun:
    symbol: str
    date: str
    mode: str
    rating: str | None = None
    verdict: dict[str, Any] = field(default_factory=dict)
    sim_order: dict[str, Any] = field(default_factory=dict)
    calls: int = 0
    cached_calls: int = 0
    tokens: int = 0
    cache: dict[str, int] | None = None
    report_dir: str | None = None
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    error_type: str | None = None

    @property
    def budget_stop(self) -> bool:
        return self.error_type == "BudgetExceeded"

    def to_dict(self) -> dict[str, Any]:
        return {"symbol": self.symbol, "date": self.date, "mode": self.mode,
                "rating": self.rating, "gate": self.verdict.get("status"),
                "decision_id": self.verdict.get("decision_id"),
                "reasons": self.verdict.get("reasons", []), "calls": self.calls,
                "cached_calls": self.cached_calls, "tokens": self.tokens, "error": self.error}


def cost_warning(cfg) -> str:
    a = cfg.agents
    return (f"this run calls {a.llm_provider} ({a.quick_model} / {a.deep_model}) and costs "
            f"money: up to {a.max_tokens_per_run:,} tokens per analysis, at most "
            f"{a.max_tokens_per_day:,} per day")


def graph_config(cfg) -> dict:
    """The agent framework's configuration from [agents]."""
    import copy

    from tradingagents.default_config import DEFAULT_CONFIG

    config = copy.deepcopy(DEFAULT_CONFIG)
    config.update(
        llm_provider=cfg.agents.llm_provider, quick_think_llm=cfg.agents.quick_model,
        deep_think_llm=cfg.agents.deep_model, max_debate_rounds=cfg.agents.max_debate_rounds,
        max_risk_discuss_rounds=cfg.agents.max_risk_discuss_rounds)
    return config


def run_agent(cfg, symbol: str, date: str, *, mode: str, analysts: Sequence[str] = (),
              save: bool = False, environ: MutableMapping[str, str] | None = None) -> AgentRun:
    """Run the agent graph once. A model, budget or replay stop ends this run
    and is returned as ``error``; it is never raised."""
    from tradingagents_quant.bridge import llm

    if mode not in MODES:
        raise ConfigError(f"the cache mode must be record, replay or off, not {mode!r}")
    environ = os.environ if environ is None else environ
    run = AgentRun(symbol.upper(), date, mode)
    if (cfg.agents.llm_provider == "google" and not environ.get("GOOGLE_API_KEY")
            and environ.get("GEMINI_API_KEY")):
        environ["GOOGLE_API_KEY"] = environ["GEMINI_API_KEY"]  # this process only
        run.notes.append("GOOGLE_API_KEY taken from GEMINI_API_KEY for this run (not stored)")
    run_id = "ag-" + hashlib.sha256(f"{run.symbol}|{date}|{time.time_ns()}".encode()).hexdigest()[:10]
    cache, budget = llm.install(paths.db_path(paths.data_home()), mode=mode, run_id=run_id,
                                max_run=cfg.agents.max_tokens_per_run,
                                max_day=cfg.agents.max_tokens_per_day)
    chosen = tuple(analysts) or cfg.agents.analysts
    try:
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        graph = TradingAgentsGraph(selected_analysts=chosen, config=graph_config(cfg),
                                   callbacks=[budget])
        state, run.rating = graph.propagate(run.symbol, date)
        if save:
            run.report_dir = str(graph.save_reports(state, run.symbol))
        run.verdict = dict(state.get("risk_verdict") or {})
        run.sim_order = dict(state.get("sim_order") or {})
    except Exception as exc:  # a model, budget or replay stop ends the run, not the program
        run.error, run.error_type = f"{type(exc).__name__}: {exc}", type(exc).__name__
    finally:
        llm.uninstall()
    run.calls, run.cached_calls, run.tokens = budget.calls, budget.cached_calls, budget.run_tokens
    if cache is not None:
        run.cache = {"hits": cache.hits, "misses": cache.misses, "stored": cache.stored}
    return run
