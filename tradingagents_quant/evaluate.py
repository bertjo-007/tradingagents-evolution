"""Does the agents' rating carry information? Calibration against what followed.

For every recorded agent decision, the outcome is read from the latest
snapshot. That is the total return from the close of the trade date to the
close ``horizon`` trading days later, and the same for the benchmark. The
difference is the alpha. For a decision on the benchmark itself, alpha is
measured against cash.

Measured, in the plan's terms:

- **Rank-IC**: Spearman correlation of the rating (Sell -1 ... Buy +1) with the
  alpha, with a 95 % interval (Fisher z).
- **Brier score** of the rating read as a probability that alpha is positive
  (``p = 0.5 + score / 4``: Buy 0.75, Overweight 0.625, Hold 0.5, ...), against
  the 0.25 of always saying 0.5. This mapping is a convention stated here, not
  something fitted.
- **Hit rate** of the directional calls (Buy/Overweight vs Underweight/Sell),
  with a Wilson interval.
- **Gate**: mean alpha of decisions the risk gate approved and blocked.
- **Paired A/B**: the deterministic signal (trend following, defaults) alone
  against the same signal with the agents as a veto (no position when they
  say Underweight or Sell). Both use the same bars and dates, and the
  difference is tested per decision.

Only **forward** decisions count for the headline. A decision is forward when
it was made within three days of its trade date. A decision made later about
an earlier date is historical. The model has seen how that period ended, and
news archives are not point-in-time. Historical decisions are reported apart,
never pooled with forward ones.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from tradingagents_quant.data.snapshot import SnapshotStore
from tradingagents_quant.errors import QuantError

SCORE = {"Buy": 1.0, "Overweight": 0.5, "Hold": 0.0, "Underweight": -0.5, "Sell": -1.0}
FORWARD_DAYS = 3
MIN_HEADLINE = 30
BASELINE_RULE = "trend_following"


@dataclass
class Outcome:
    decision_id: str
    symbol: str
    trade_date: str
    rating: str | None
    gate: str
    forward: bool
    status: str  # settled | pending | no_data
    ret: float | None = None
    benchmark_ret: float | None = None
    alpha: float | None = None
    baseline_long: bool | None = None


def _forward(created_at: str, trade_date: str) -> bool:
    try:
        made = date.fromisoformat(created_at[:10])
        return made <= date.fromisoformat(trade_date) + timedelta(days=FORWARD_DAYS)
    except ValueError:
        return False


def outcomes(store: SnapshotStore, config, *, horizon: int = 5) -> list[Outcome]:
    from tradingagents_quant.sim.prices import signal_frame
    from tradingagents_quant.sim.runner import load_market
    from tradingagents_quant.strategy.library import RULES

    snap = store.latest()
    rows = store.db.query("SELECT decision_id, created_at, symbol, trade_date, final_rating, "
                          "gate_status FROM agent_decisions ORDER BY trade_date, created_at")
    if snap is None:
        return [Outcome(r["decision_id"], r["symbol"], r["trade_date"], r["final_rating"],
                        r["gate_status"], _forward(r["created_at"], r["trade_date"]), "no_data")
                for r in rows]
    markets: dict[str, pd.DataFrame | None] = {}

    def market(symbol: str) -> pd.DataFrame | None:
        if symbol not in markets:
            try:
                markets[symbol] = load_market(store, snap.snapshot_id, symbol, end=None)[0]
            except QuantError:
                markets[symbol] = None
        return markets[symbol]

    def forward_return(m: pd.DataFrame, day: str) -> tuple[float | None, int | None, str]:
        pos = int(m.index.searchsorted(pd.Timestamp(day), side="right")) - 1
        if pos < 0:
            return None, None, "no_data"
        if pos + horizon >= len(m):
            return None, pos, "pending"
        tr = m["tr_close"].to_numpy()
        return float(tr[pos + horizon] / tr[pos] - 1.0), pos, "settled"

    baselines: dict[str, pd.Series] = {}
    out = []
    bench = config.universe.benchmark
    for r in rows:
        o = Outcome(r["decision_id"], r["symbol"], r["trade_date"], r["final_rating"],
                    r["gate_status"], _forward(r["created_at"], r["trade_date"]), "no_data")
        m = market(r["symbol"])
        if m is not None:
            o.ret, pos, o.status = forward_return(m, r["trade_date"])
            if pos is not None:
                if r["symbol"] not in baselines:
                    baselines[r["symbol"]] = RULES[BASELINE_RULE].signal(
                        signal_frame(m, "total_return"), {})
                value = baselines[r["symbol"]].iloc[pos]
                o.baseline_long = bool(value > 0) if not math.isnan(value) else None
        if o.status == "settled":
            if r["symbol"] == bench:
                o.benchmark_ret = 0.0
            else:
                b = market(bench)
                o.benchmark_ret = forward_return(b, r["trade_date"])[0] if b is not None else None
            o.alpha = o.ret - o.benchmark_ret if o.benchmark_ret is not None else None
            if o.alpha is None:
                o.status = "no_data"
        out.append(o)
    return out


# -- statistics ------------------------------------------------------------------------


def _wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def _rank_ic(scores: list[float], alphas: list[float]) -> dict[str, Any]:
    n = len(scores)
    out: dict[str, Any] = {"n": n, "ic": None, "low": None, "high": None}
    if n < 4:
        return out
    a = pd.Series(scores).rank().to_numpy()
    b = pd.Series(alphas).rank().to_numpy()
    if np.std(a) == 0 or np.std(b) == 0:
        out["note"] = "every rating (or every outcome) is the same: no correlation to measure"
        return out
    ic = float(np.corrcoef(a, b)[0, 1])
    z, se = math.atanh(max(min(ic, 0.999999), -0.999999)), 1 / math.sqrt(n - 3)
    q = NormalDist().inv_cdf(0.975)
    out.update(ic=ic, low=math.tanh(z - q * se), high=math.tanh(z + q * se))
    return out


def _paired(diffs: list[float]) -> dict[str, Any]:
    acted = [d for d in diffs if d != 0]
    out: dict[str, Any] = {"n": len(diffs), "acted": len(acted), "mean": None, "t": None,
                           "p": None}
    if len(diffs) < 2:
        return out
    mean = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    out["mean"] = mean
    if sd > 0:
        t = mean / (sd / math.sqrt(len(diffs)))
        out.update(t=t, p=2 * (1 - NormalDist().cdf(abs(t))))
    return out


def calibration(items: list[Outcome]) -> dict[str, Any]:
    settled = [o for o in items if o.status == "settled" and o.rating in SCORE]
    out: dict[str, Any] = {"decisions": len(items), "settled": len(settled),
                           "pending": sum(o.status == "pending" for o in items),
                           "no_data": sum(o.status == "no_data" for o in items)}
    if not settled:
        return out
    scores = [SCORE[o.rating] for o in settled]
    alphas = [o.alpha for o in settled]
    out["rank_ic"] = _rank_ic(scores, alphas)
    probs = [0.5 + s / 4 for s in scores]
    brier = float(np.mean([(p - (a > 0)) ** 2 for p, a in zip(probs, alphas, strict=True)]))
    out["brier"] = {"score": brier, "reference": 0.25, "skill": 1 - brier / 0.25}
    calls = [(s, a) for s, a in zip(scores, alphas, strict=True) if s != 0]
    if calls:
        hits = sum((s > 0) == (a > 0) for s, a in calls)
        low, high = _wilson(hits, len(calls))
        out["hit_rate"] = {"calls": len(calls), "hits": hits, "rate": hits / len(calls),
                           "low": low, "high": high}
    by_rating: dict[str, list[float]] = {}
    for o in settled:
        by_rating.setdefault(o.rating, []).append(o.alpha)
    out["by_rating"] = {k: {"n": len(v), "mean_alpha": float(np.mean(v))}
                        for k, v in sorted(by_rating.items(), key=lambda kv: -SCORE[kv[0]])}
    gate = {}
    for status in ("approved", "blocked"):
        g = [o.alpha for o in settled if o.gate == status]
        gate[status] = {"n": len(g), "mean_alpha": float(np.mean(g)) if g else None}
    out["gate"] = gate
    pairs = [o for o in settled if o.baseline_long is not None]
    diffs = []
    for o in pairs:
        base = 1.0 if o.baseline_long else 0.0
        veto = base if o.rating not in ("Underweight", "Sell") else 0.0
        diffs.append((veto - base) * o.ret)
    out["veto_ab"] = _paired(diffs)
    return out


def evaluate(store: SnapshotStore, config, *, horizon: int = 5) -> dict[str, Any]:
    items = outcomes(store, config, horizon=horizon)
    forward = [o for o in items if o.forward]
    historical = [o for o in items if not o.forward]
    head = calibration(forward)
    notes = []
    if head.get("settled", 0) < MIN_HEADLINE:
        notes.append(f"{head.get('settled', 0)} settled forward decisions; below "
                     f"{MIN_HEADLINE} no conclusion is drawn, the numbers are shown as they are")
    if historical:
        notes.append(f"{len(historical)} historical decision(s) (made after their date) are "
                     "reported apart: the model may know how that period ended")
    return {"horizon": horizon, "benchmark": config.universe.benchmark,
            "forward": head, "historical": calibration(historical) if historical else None,
            "outcomes": [asdict(o) for o in items], "notes": notes}
