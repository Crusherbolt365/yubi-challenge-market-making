"""Evaluation harness: metrics + baseline comparison + benchmarks.

Metrics (SUBMISSION.md section 6):
  - total PnL and per-regime PnL
  - Sharpe ratio of per-tick PnL increments
  - inventory profile (mean / max |inventory|)
  - markout means by horizon (adverse-selection cost)
  - fill rate and fill mix by flow kind
Benchmarks:
  - throughput (ticks/sec) and per-quote latency percentiles
Baselines every candidate agent must beat:
  - FixedSpreadQuoter, vanilla AvellanedaStoikovQuoter
"""

from __future__ import annotations

import time

import numpy as np

from .agent import (
    AvellanedaStoikovQuoter,
    FixedSpreadQuoter,
    RiskWrapper,
    ToxicityAwareQuoter,
)
from .simulator import SimConfig, run_backtest

AGENT_NAMES = ("fixed_spread_baseline", "avellaneda_stoikov", "toxicity_defended")


def make_agents() -> dict:
    """Fresh agent instances (stateful quoters must not be reused)."""
    return {
        "fixed_spread_baseline": RiskWrapper(FixedSpreadQuoter()),
        "avellaneda_stoikov": RiskWrapper(AvellanedaStoikovQuoter()),
        "toxicity_defended": RiskWrapper(ToxicityAwareQuoter()),
    }


def summarize(result) -> dict:
    pnl = result.pnl_per_tick
    increments = np.diff(pnl)
    sharpe = (
        float(increments.mean() / increments.std() * np.sqrt(len(increments)))
        if increments.std() > 0
        else 0.0
    )
    inv = result.inventory_per_tick
    kinds: dict[str, int] = {}
    for f in result.fills:
        kinds[f.kind] = kinds.get(f.kind, 0) + 1
    # Per-kind 5-tick markout means: the adverse-selection cost split.
    markout_5t_by_kind: dict[str, float] = {}
    m5 = (result.markouts or {}).get(5)
    if m5 is not None and len(m5):
        for kind in ("uninformed", "informed", "toxic"):
            vals = [m5[i] for i, f in enumerate(result.fills) if f.kind == kind]
            markout_5t_by_kind[kind] = float(np.mean(vals)) if vals else 0.0
    return {
        "total_pnl": float(pnl[-1]),
        "sharpe": sharpe,
        "n_fills": len(result.fills),
        "fills_by_kind": kinds,
        "mean_abs_inventory": float(np.abs(inv).mean()),
        "max_abs_inventory": int(np.abs(inv).max()),
        "quote_uptime": float(result.quoted_ticks / len(pnl)) if len(pnl) else 0.0,
        "markout_means": {
            h: (float(v.mean()) if len(v) else 0.0)
            for h, v in (result.markouts or {}).items()
        },
        "markout_5t_by_kind": markout_5t_by_kind,
    }


def compare(cfg: SimConfig | None = None) -> dict[str, dict]:
    cfg = cfg or SimConfig()
    out: dict[str, dict] = {}
    for name, agent in make_agents().items():
        result = run_backtest(agent, cfg)
        out[name] = summarize(result)
    return out


def out_of_sample_configs() -> list[SimConfig]:
    """Held-out seeds plus a stressed regime (more toxic flow, higher vol).

    Estimator parameters were tuned on seeds {42, 7, 11, 3, 5, 9, 13, 21}
    with a robust objective (mean PnL - 0.5 * std); these configs are
    never used for tuning, so the comparison on them is an honest
    out-of-sample claim.
    """
    return [
        SimConfig(seed=1001),
        SimConfig(seed=1002),
        SimConfig(seed=1003),
        SimConfig(
            seed=2001,
            vol_regimes=((0.5, 0.0012), (0.5, 0.004)),
            jump_prob=0.004,
            p_uninformed=0.45,
            p_informed=0.15,
            p_toxic=0.12,
        ),
    ]


def compare_out_of_sample() -> dict[str, dict]:
    """Mean metrics across the out-of-sample configs, per agent."""
    per_agent: dict[str, list[dict]] = {name: [] for name in AGENT_NAMES}
    for cfg in out_of_sample_configs():
        for name, metrics in compare(cfg).items():
            per_agent[name].append(metrics)
    out: dict[str, dict] = {}
    for name, runs in per_agent.items():
        out[name] = {
            "total_pnl": float(np.mean([r["total_pnl"] for r in runs])),
            "sharpe": float(np.mean([r["sharpe"] for r in runs])),
            "markout_5t": float(np.mean([r["markout_means"].get(5, 0.0) for r in runs])),
            "toxic_markout_5t": float(
                np.mean([r["markout_5t_by_kind"].get("toxic", 0.0) for r in runs])
            ),
            "mean_abs_inventory": float(
                np.mean([r["mean_abs_inventory"] for r in runs])
            ),
            "quote_uptime": float(np.mean([r["quote_uptime"] for r in runs])),
            "pnls": [r["total_pnl"] for r in runs],
        }
    return out


def benchmark(cfg: SimConfig | None = None) -> dict:
    cfg = cfg or SimConfig()
    agent = RiskWrapper(ToxicityAwareQuoter())
    latencies = []
    start = time.perf_counter()
    for t in range(2000):
        t0 = time.perf_counter()
        agent.quote(mid=100.0, inventory=0, tick=t)
        latencies.append(time.perf_counter() - t0)
    elapsed = time.perf_counter() - start
    lat = np.array(latencies) * 1e6  # microseconds
    return {
        "quote_latency_us_p50": float(np.percentile(lat, 50)),
        "quote_latency_us_p95": float(np.percentile(lat, 95)),
        "quote_latency_us_p99": float(np.percentile(lat, 99)),
        "quotes_per_sec": float(2000 / elapsed),
    }


def _print_run(name: str, m: dict) -> None:
    print(f"\n{name}")
    print(f"  total PnL           : {m['total_pnl']:.2f}")
    print(f"  Sharpe              : {m['sharpe']:.3f}")
    print(f"  fills               : {m['n_fills']} {m['fills_by_kind']}")
    print(f"  mean |inventory|    : {m['mean_abs_inventory']:.2f}")
    print(f"  max |inventory|     : {m['max_abs_inventory']}")
    print(f"  quote uptime        : {m['quote_uptime']:.3f}")
    print(f"  markout means       : "
          + ", ".join(f"{h}t={v:.4f}" for h, v in m["markout_means"].items()))
    print(f"  5t markout by kind  : "
          + ", ".join(f"{k}={v:.4f}" for k, v in m["markout_5t_by_kind"].items()))


def main() -> None:
    cfg = SimConfig()
    print(f"SimConfig: seed={cfg.seed} ticks={cfg.n_ticks} "
          f"vol_regimes={cfg.vol_regimes} flow=(u={cfg.p_uninformed}, "
          f"i={cfg.p_informed}, t={cfg.p_toxic})")
    print("\n=== in-sample (seed 42) ===")
    for name, m in compare(cfg).items():
        _print_run(name, m)

    print("\n=== out-of-sample (seeds 1001-1003 + stressed regime, means) ===")
    for name, m in compare_out_of_sample().items():
        print(f"\n{name}")
        print(f"  mean total PnL      : {m['total_pnl']:.2f}  (runs: "
              + ", ".join(f"{p:.0f}" for p in m["pnls"]) + ")")
        print(f"  mean Sharpe         : {m['sharpe']:.3f}")
        print(f"  mean 5t markout     : {m['markout_5t']:.4f}")
        print(f"  toxic 5t markout    : {m['toxic_markout_5t']:.4f}")
        print(f"  mean |inventory|    : {m['mean_abs_inventory']:.2f}")
        print(f"  quote uptime        : {m['quote_uptime']:.3f}")

    b = benchmark(cfg)
    print("\nbenchmarks (toxicity-defended quoter)")
    print(f"  quote latency p50/p95/p99 (us): {b['quote_latency_us_p50']:.1f} / "
          f"{b['quote_latency_us_p95']:.1f} / {b['quote_latency_us_p99']:.1f}")
    print(f"  quotes/sec          : {b['quotes_per_sec']:.0f}")


if __name__ == "__main__":
    main()
