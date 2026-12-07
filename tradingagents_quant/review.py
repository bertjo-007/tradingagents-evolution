"""Trade review: where a strategy made and lost its money.

Deterministic arithmetic on stored trades, no model. It answers the questions
a review starts with. Which exits cost the most? In which market regime were
the losing trades entered? Do short trades lose more than long ones? How much
of the result went to costs? What were the worst trades, and how long was the
longest run of losses? The findings it states are counts and shares, never
explanations.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from tradingagents_quant.store.db import Database

HOLDING_BUCKETS = ((5, "1-5 bars"), (20, "6-20 bars"), (60, "21-60 bars"), (None, "over 60 bars"))
# A group is called out when it carries this much more of the loss than of the trades.
CONCENTRATION = 1.5
MIN_GROUP = 3


def _bucket(bars: int) -> str:
    for limit, label in HOLDING_BUCKETS:
        if limit is None or bars <= limit:
            return label
    return HOLDING_BUCKETS[-1][1]  # pragma: no cover


def _groups(trades: list[dict[str, Any]], key) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl": 0.0,
                                                          "loss": 0.0, "returns": []})
    for t in trades:
        g = out[key(t)]
        g["trades"] += 1
        g["wins"] += t["pnl"] > 0
        g["pnl"] += t["pnl"]
        g["loss"] += min(t["pnl"], 0.0)
        g["returns"].append(t["return_pct"])
    return {k: {"trades": g["trades"], "win_rate": g["wins"] / g["trades"], "pnl": g["pnl"],
                "loss": g["loss"], "avg_return": sum(g["returns"]) / len(g["returns"])}
            for k, g in sorted(out.items(), key=lambda kv: kv[1]["pnl"])}


def review(trades: list[dict[str, Any]], *, costs: float | None = None) -> dict[str, Any]:
    """Review closed trades. Each needs ``pnl``, ``return_pct``, ``holding_bars``,
    ``exit_reason`` and ``entry_date``; ``entry_regime`` and ``symbol`` if known."""
    closed = [t for t in trades if t.get("exit_reason") != "open"]
    out: dict[str, Any] = {"trades": len(closed), "open": len(trades) - len(closed),
                           "findings": []}
    if not closed:
        out["findings"].append("no closed trade to review")
        return out
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]
    total_loss = sum(t["pnl"] for t in losses)
    gross_profit = sum(t["pnl"] for t in wins)
    streak = longest = 0
    for t in sorted(closed, key=lambda t: t["entry_date"]):
        streak = streak + 1 if t["pnl"] <= 0 else 0
        longest = max(longest, streak)
    out.update({
        "wins": len(wins), "losses": len(losses), "win_rate": len(wins) / len(closed),
        "pnl": sum(t["pnl"] for t in closed), "gross_profit": gross_profit,
        "gross_loss": total_loss, "longest_losing_streak": longest,
        "avg_win": gross_profit / len(wins) if wins else None,
        "avg_loss": total_loss / len(losses) if losses else None,
        "by_exit": _groups(closed, lambda t: t["exit_reason"]),
        "by_holding": _groups(closed, lambda t: _bucket(int(t["holding_bars"]))),
        "worst": sorted(closed, key=lambda t: t["pnl"])[:5],
        "best": sorted(closed, key=lambda t: -t["pnl"])[:3],
    })
    if any(t.get("entry_regime") for t in closed):
        out["by_regime"] = _groups(closed, lambda t: t.get("entry_regime") or "unknown")
    if any(t.get("symbol") for t in closed):
        out["by_symbol"] = _groups(closed, lambda t: t.get("symbol") or "?")
    if costs is not None:
        out["costs"] = costs
        gross = out["pnl"] + costs
        out["cost_share"] = costs / gross if gross > 0 else None
    out["findings"] = _findings(out, len(closed), total_loss)
    return out


def _findings(r: dict[str, Any], n: int, total_loss: float) -> list[str]:
    found = []
    if total_loss < 0:
        for title, groups in (("exit", r["by_exit"]), ("entry regime", r.get("by_regime", {})),
                              ("holding period", r["by_holding"]),
                              ("instrument", r.get("by_symbol", {}))):
            for name, g in groups.items():
                loss_share = g["loss"] / total_loss
                trade_share = g["trades"] / n
                if (g["trades"] >= MIN_GROUP and loss_share >= 0.25
                        and loss_share >= CONCENTRATION * trade_share):
                    found.append(f"{title} {name}: {loss_share:.0%} of the losses from "
                                 f"{trade_share:.0%} of the trades ({g['trades']} trades, "
                                 f"win rate {g['win_rate']:.0%})")
    if r.get("cost_share") is not None and r["cost_share"] >= 0.25:
        found.append(f"costs took {r['cost_share']:.0%} of the gross result")
    if r["longest_losing_streak"] >= 5:
        found.append(f"{r['longest_losing_streak']} losing trades in a row")
    if n < 30:
        found.append(f"only {n} closed trades: shares and win rates are rough")
    return found or ["no group of trades stands out"]


# -- sources ---------------------------------------------------------------------------


def backtest_trades(db: Database, run_id: str) -> tuple[list[dict[str, Any]], float | None]:
    run = db.query_one("SELECT symbol, metrics_json FROM backtest_runs WHERE run_id = ?",
                       (run_id,))
    if run is None:
        raise KeyError(run_id)
    metrics = json.loads(run["metrics_json"] or "{}")
    trades = [dict(t) for t in db.query("SELECT * FROM backtest_trades WHERE run_id = ? "
                                        "ORDER BY n", (run_id,))]
    if "," not in run["symbol"]:
        for t in trades:
            t["symbol"] = run["symbol"]
    return trades, metrics.get("total_costs")


def paper_trades(db: Database, account_id: str) -> tuple[list[dict[str, Any]], float]:
    """Round trips rebuilt from the ledger's fills: a trade opens when a
    position goes from flat to long and closes when it is flat again."""
    from tradingagents_quant.paper import ledger

    fills = ledger.entries(db, account_id, ("fill",))
    days = [e["date"] for e in ledger.entries(db, account_id, ("day",))]
    index = {d: i for i, d in enumerate(days)}
    open_: dict[str, dict[str, Any]] = {}
    trades: list[dict[str, Any]] = []
    costs = 0.0
    for f in fills:
        costs += f["commission"] + abs(f["price"] - f["reference"]) * f["shares"]
        flow = f["shares"] * f["price"] * (1 if f["side"] == "sell" else -1) - f["commission"]
        t = open_.get(f["symbol"])
        if f["side"] == "buy":
            if t is None:
                t = open_[f["symbol"]] = {"symbol": f["symbol"], "entry_date": f["date"],
                                          "shares": 0.0, "flow": 0.0, "invested": 0.0}
            t["shares"] += f["shares"]
            t["invested"] += f["shares"] * f["price"] + f["commission"]
            t["flow"] += flow
            continue
        if t is None:  # pragma: no cover - a sell without a position cannot be filled
            continue
        t["shares"] -= f["shares"]
        t["flow"] += flow
        if t["shares"] <= 1e-9:
            open_.pop(f["symbol"])
            trades.append({"symbol": t["symbol"], "entry_date": t["entry_date"],
                           "exit_date": f["date"], "exit_reason": f["reason"],
                           "pnl": t["flow"], "return_pct": t["flow"] / t["invested"],
                           "holding_bars": index.get(f["date"], 0)
                           - index.get(t["entry_date"], 0)})
    for t in open_.values():
        trades.append({"symbol": t["symbol"], "entry_date": t["entry_date"], "exit_date": None,
                       "exit_reason": "open", "pnl": 0.0, "return_pct": 0.0, "holding_bars": 0})
    return trades, costs
