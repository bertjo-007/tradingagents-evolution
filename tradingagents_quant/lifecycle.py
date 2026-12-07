"""Where a strategy version stands: research, backtesting, validation, paper,
under review or suspended.

The stage is never set by hand and never stored as a label. It is derived,
each time, from what the database holds: backtests, walk-forward verdicts,
paper accounts and their ledgers, and the suspensions a person recorded. So
no step can be skipped. A version is in validation only if a walk-forward
experiment validated it, and in paper only if it is validated *and* trades in
a paper account. A paper account on a version that was never validated is
exploratory and does not move the version on.

The stages, in order:

- ``research``: the specification exists, nothing has been run.
- ``backtesting``: backtests or walk-forward trials exist, no validation.
- ``validation``: the version is the choice of the last fold of a walk-forward
  experiment whose verdict is ``validated``. Ready for paper trading.
- ``paper``: validated and running in an active paper account.
- ``under_review``: validated, but the evidence turned. A paper account was
  suspended at its drawdown limit or fell further than the experiment's worst
  out-of-sample fold allows, or a later experiment on the same rule and
  instruments failed.
- ``suspended``: a person suspended the version, or one of its paper accounts
  halted on unexplained data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from tradingagents_quant.errors import QuantError
from tradingagents_quant.store.db import Database, utc_now

STAGES = ("research", "backtesting", "validation", "paper", "under_review", "suspended")
# Paper drawdown beyond this multiple of the worst out-of-sample fold drawdown
# is outside what the validation showed.
DRAWDOWN_TOLERANCE = 1.5


class LifecycleError(QuantError):
    """A lifecycle step the evidence does not support."""


@dataclass(frozen=True)
class Stage:
    version: str
    name: str
    rule: str
    stage: str
    reasons: tuple[str, ...]
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "name": self.name, "rule": self.rule,
                "stage": self.stage, "reasons": list(self.reasons), "evidence": self.evidence}


# -- evidence ----------------------------------------------------------------------


def deployable_version(db: Database, experiment_id: str) -> str | None:
    """The version the experiment would deploy: the choice of its last fold."""
    row = db.query_one(
        "SELECT strategy_version FROM experiment_trials WHERE experiment_id = ? AND "
        "segment = 'test' ORDER BY fold DESC LIMIT 1", (experiment_id,))
    return row[0] if row else None


def validations(db: Database) -> dict[str, dict[str, Any]]:
    """Each validated version with the experiment that validated it (the latest)."""
    out: dict[str, dict[str, Any]] = {}
    rows = db.query("SELECT experiment_id, created_at, rule, symbols, summary_json FROM "
                    "experiments WHERE status = 'complete' AND verdict = 'validated' "
                    "ORDER BY created_at")
    for r in rows:
        version = deployable_version(db, r["experiment_id"])
        if version is None:
            continue
        summary = json.loads(r["summary_json"] or "{}")
        worst = [abs(f["test"]["max_drawdown"]) for f in summary.get("folds", [])
                 if isinstance(f.get("test", {}).get("max_drawdown"), int | float)]
        out[version] = {"experiment_id": r["experiment_id"], "created_at": r["created_at"],
                        "rule": r["rule"], "symbols": r["symbols"],
                        "worst_oos_drawdown": max(worst) if worst else None}
    return out


def _accounts(db: Database, version: str) -> list[dict[str, Any]]:
    from tradingagents_quant.paper.account import latest_state

    out = []
    for a in db.query("SELECT account_id, name FROM paper_accounts WHERE strategy_version = ?",
                      (version,)):
        latest = latest_state(db, a["account_id"])
        status, drawdown = "active", 0.0
        if latest is not None:
            status = latest["status"]
            peak = latest["state"].get("peak_equity") or 0.0
            drawdown = 1.0 - latest["state"]["equity"] / peak if peak > 0 else 0.0
        out.append({"name": a["name"], "status": status, "drawdown": drawdown})
    return out


def _manual(db: Database, version: str) -> dict[str, Any] | None:
    row = db.query_one("SELECT action, reason, created_at FROM strategy_reviews WHERE "
                       "strategy_version = ? ORDER BY seq DESC LIMIT 1", (version,))
    return dict(row) if row else None


def is_benchmark(db: Database, version: str) -> bool:
    """Used only as a benchmark: never backtested on its own, never traded."""
    own = db.query_one(
        "SELECT (SELECT COUNT(*) FROM backtest_runs WHERE strategy_version = ?1 AND "
        "parent_run_id IS NULL) + (SELECT COUNT(*) FROM experiment_trials WHERE "
        "strategy_version = ?1 AND segment != 'benchmark') + (SELECT COUNT(*) FROM "
        "paper_accounts WHERE strategy_version = ?1)", (version,))[0]
    return own == 0 and _runs(db, version) > 0


def _runs(db: Database, version: str) -> int:
    return db.query_one(
        "SELECT (SELECT COUNT(*) FROM backtest_runs WHERE strategy_version = ?1) + "
        "(SELECT COUNT(*) FROM experiment_trials WHERE strategy_version = ?1)", (version,))[0]


# -- stages ------------------------------------------------------------------------


def stage_of(db: Database, version: str, *,
             validated: dict[str, dict[str, Any]] | None = None) -> Stage:
    row = db.query_one("SELECT name, rule FROM strategy_versions WHERE version_hash = ?",
                       (version,))
    if row is None:
        raise LifecycleError(f"no strategy version {version}")
    validated = validations(db) if validated is None else validated
    accounts = _accounts(db, version)
    manual = _manual(db, version)
    evidence: dict[str, Any] = {"accounts": accounts}

    def stage(name: str, *reasons: str) -> Stage:
        return Stage(version, row["name"], row["rule"], name, tuple(reasons), evidence)

    if manual and manual["action"] == "suspend":
        evidence["suspended_at"] = manual["created_at"]
        return stage("suspended", f"suspended by hand: {manual['reason']}")
    halted = [a["name"] for a in accounts if a["status"] == "halted"]
    if halted:
        return stage("suspended", f"paper account(s) {', '.join(halted)} halted on "
                                  "unexplained data")

    v = validated.get(version)
    if v is not None:
        evidence["validated_by"] = v["experiment_id"]
        review = []
        later = db.query(
            "SELECT experiment_id FROM experiments WHERE rule = ? AND symbols = ? AND "
            "status = 'complete' AND verdict = 'failed_validation' AND created_at > ?",
            (v["rule"], v["symbols"], v["created_at"]))
        if later:
            review.append(f"a later experiment on the same rule and instruments failed "
                          f"({later[-1]['experiment_id']})")
        for a in accounts:
            if a["status"] == "suspended":
                review.append(f"paper account {a['name']} suspended at its drawdown limit")
            elif (v["worst_oos_drawdown"] is not None
                  and a["drawdown"] > DRAWDOWN_TOLERANCE * v["worst_oos_drawdown"]):
                review.append(
                    f"paper account {a['name']} is {a['drawdown']:.1%} below its peak, more "
                    f"than {DRAWDOWN_TOLERANCE}x the worst out-of-sample fold "
                    f"({v['worst_oos_drawdown']:.1%})")
        if review:
            return stage("under_review", *review)
        live = [a["name"] for a in accounts if a["status"] == "active"]
        if live:
            return stage("paper", f"validated by {v['experiment_id']}; trading in paper "
                                  f"account(s) {', '.join(live)}")
        return stage("validation", f"validated by {v['experiment_id']}; ready for paper "
                                   "trading (`taq lifecycle promote`)")

    runs = _runs(db, version)
    reasons = []
    if accounts:
        reasons.append(f"paper account(s) {', '.join(a['name'] for a in accounts)} trade it "
                       "without validation: exploratory, not a promotion")
    if runs:
        evidence["runs"] = runs
        return stage("backtesting", f"{runs} backtest run(s) or trial(s), no validation",
                     *reasons)
    return stage("research", "no backtest or walk-forward of this exact version", *reasons)


def stages(db: Database) -> list[Stage]:
    """Every strategy version except those only ever used as a benchmark."""
    validated = validations(db)
    out = []
    for r in db.query("SELECT version_hash FROM strategy_versions ORDER BY first_seen DESC"):
        if not is_benchmark(db, r[0]):
            out.append(stage_of(db, r[0], validated=validated))
    return out


def is_validated(db: Database, version: str) -> bool:
    return version in validations(db)


# -- steps a person takes -----------------------------------------------------------


def promote(store, experiment_id: str, *, name: str, config, initial_cash: float | None = None,
            start: str | None = None):
    """Open a paper account on the version a validated experiment chose."""
    from tradingagents_quant.paper.account import open_account
    from tradingagents_quant.strategy.spec import StrategySpec

    db = store.db
    row = db.query_one("SELECT verdict, status FROM experiments WHERE experiment_id = ?",
                       (experiment_id,))
    if row is None:
        raise LifecycleError(f"no experiment {experiment_id}")
    if row["status"] != "complete" or row["verdict"] != "validated":
        raise LifecycleError(f"{experiment_id} is not validated (verdict {row['verdict']}); "
                             "only a validated strategy goes to paper trading")
    version = deployable_version(db, experiment_id)
    current = stage_of(db, version)
    if current.stage in ("suspended", "under_review"):
        raise LifecycleError(f"version {version} is {current.stage}: "
                             + "; ".join(current.reasons))
    spec_row = db.query_one("SELECT spec_json FROM strategy_versions WHERE version_hash = ?",
                            (version,))
    spec = StrategySpec.model_validate(json.loads(spec_row[0]))
    if spec.version_hash() != version:  # pragma: no cover - a changed spec model
        raise LifecycleError(f"the stored specification no longer hashes to {version}")
    return open_account(store, name=name, spec=spec, config=config, initial_cash=initial_cash,
                        start=start)


def record_review(db: Database, version: str, action: str, reason: str) -> None:
    if action not in ("suspend", "reinstate"):
        raise LifecycleError(f"unknown action {action!r}")
    if not reason.strip():
        raise LifecycleError("a suspension or reinstatement needs a reason")
    if db.query_one("SELECT 1 FROM strategy_versions WHERE version_hash = ?", (version,)) is None:
        raise LifecycleError(f"no strategy version {version}")
    manual = _manual(db, version)
    if action == "reinstate" and not (manual and manual["action"] == "suspend"):
        raise LifecycleError(f"version {version} is not suspended by hand")
    db.execute("INSERT INTO strategy_reviews (strategy_version, created_at, action, reason) "
               "VALUES (?, ?, ?, ?)", (version, utc_now(), action, reason.strip()))
