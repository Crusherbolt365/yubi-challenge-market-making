"""Invariant, edge-case, and determinism tests.

Each test names the system invariant it proves (SUBMISSION.md section 5).
Tests for the toxicity-defense layer are stubbed as build targets and
become real as that layer lands.
"""

import numpy as np
import pytest

from src.agent import (
    AvellanedaStoikovQuoter,
    FixedSpreadQuoter,
    RiskLimits,
    RiskWrapper,
    ToxicityAwareQuoter,
    ToxicityEstimator,
)
from src.simulator import SimConfig, run_backtest


def wrapped(quoter=None, **limit_kwargs):
    return RiskWrapper(quoter or AvellanedaStoikovQuoter(), RiskLimits(**limit_kwargs))


# --- Quoting invariants -------------------------------------------------

def test_bid_below_ask_always():
    agent = wrapped()
    for inv in (-50, -10, 0, 10, 50):
        q = agent.quote(mid=100.0, inventory=inv, tick=0)
        if q is not None:
            assert q.bid < q.ask


def test_spread_within_bounds():
    limits = RiskLimits(min_spread=0.02, max_spread=2.0)
    agent = RiskWrapper(FixedSpreadQuoter(half_spread=0.001), limits)
    q = agent.quote(mid=100.0, inventory=0, tick=0)
    assert q.ask - q.bid >= limits.min_spread - 1e-9
    assert q.ask - q.bid <= limits.max_spread + 1e-9


def test_inventory_cap_pulls_increasing_side():
    agent = wrapped(inventory_cap=10)
    q = agent.quote(mid=100.0, inventory=10, tick=0)
    assert q is None or q.bid_size == 0
    q = agent.quote(mid=100.0, inventory=-10, tick=0)
    assert q is None or q.ask_size == 0


def test_kill_switch_pulls_quotes():
    agent = wrapped(kill_switch_loss=5.0)
    agent.note_markout(-3.0)
    assert agent.quote(mid=100.0, inventory=0, tick=0) is not None
    agent.note_markout(-3.0)
    assert agent.quote(mid=100.0, inventory=0, tick=0) is None


def test_long_inventory_skews_quotes_down():
    q0 = AvellanedaStoikovQuoter().quote(mid=100.0, inventory=0, tick=0)
    q_long = AvellanedaStoikovQuoter().quote(mid=100.0, inventory=40, tick=0)
    assert q_long.bid < q0.bid and q_long.ask < q0.ask


# --- Backtest invariants ------------------------------------------------

def test_deterministic_replay():
    cfg = SimConfig(seed=7, n_ticks=2_000)
    r1 = run_backtest(wrapped(), cfg)
    r2 = run_backtest(wrapped(), cfg)
    assert np.array_equal(r1.pnl_per_tick, r2.pnl_per_tick)
    assert len(r1.fills) == len(r2.fills)


def test_accounting_identity_and_inventory_cap():
    cfg = SimConfig(seed=11, n_ticks=5_000)
    limits = RiskLimits(inventory_cap=20)
    agent = RiskWrapper(AvellanedaStoikovQuoter(), limits)
    result = run_backtest(agent, cfg)
    # Cap invariant holds exactly: partial-size capping means a fill can
    # never push |inventory| past the cap.
    assert np.abs(result.inventory_per_tick).max() <= limits.inventory_cap
    # Accounting identity: final PnL = cash + inventory * final mid,
    # reconstructed independently from the fills.
    cash = sum(-f.side * f.price * f.size for f in result.fills)
    inv = sum(f.side * f.size for f in result.fills)
    assert inv == int(result.inventory_per_tick[-1])
    from src.simulator import generate_mid_prices
    mid = generate_mid_prices(np.random.default_rng(cfg.seed), cfg)
    assert result.pnl_per_tick[-1] == pytest.approx(cash + inv * float(mid[-1]), abs=1e-6)


def test_no_double_fills():
    cfg = SimConfig(seed=3, n_ticks=5_000)
    result = run_backtest(wrapped(), cfg)
    # Regenerate the identical flow (deterministic) and check fills never
    # outnumber the orders that could have produced them, per tick or total.
    from src.simulator import generate_flow, generate_mid_prices
    rng = np.random.default_rng(cfg.seed)
    mid = generate_mid_prices(rng, cfg)
    flow = generate_flow(rng, mid, cfg)
    assert len(result.fills) <= len(flow)
    orders_per_tick: dict[int, int] = {}
    for o in flow:
        orders_per_tick[o.tick] = orders_per_tick.get(o.tick, 0) + 1
    fills_per_tick: dict[int, int] = {}
    for f in result.fills:
        fills_per_tick[f.tick] = fills_per_tick.get(f.tick, 0) + 1
    for tick, count in fills_per_tick.items():
        assert count <= orders_per_tick.get(tick, 0)


def test_edge_empty_flow_market():
    cfg = SimConfig(seed=5, n_ticks=1_000, p_uninformed=0.0, p_informed=0.0, p_toxic=0.0)
    result = run_backtest(wrapped(), cfg)
    assert result.fills == []
    assert float(result.pnl_per_tick[-1]) == 0.0


def test_edge_volatility_spike_market_completes():
    cfg = SimConfig(seed=9, n_ticks=3_000, vol_regimes=((1.0, 0.02),), jump_prob=0.05)
    result = run_backtest(wrapped(), cfg)
    assert np.isfinite(result.pnl_per_tick).all()


def test_kill_switch_recovers_after_decay():
    agent = wrapped(kill_switch_loss=5.0)
    agent.note_markout(-6.0)
    assert agent.quote(mid=100.0, inventory=0, tick=0) is None
    # Decayed loss falls back below the threshold: quoting resumes.
    assert agent.quote(mid=100.0, inventory=0, tick=5_000) is not None


# --- Toxicity defenses ----------------------------------------------------

def test_toxicity_score_rises_under_toxic_flow():
    est = ToxicityEstimator()
    # Benign flow: fills earn their spread, score stays near zero.
    for _ in range(50):
        score = est.update(fill_side=1, markout=+0.10, flow_imbalance=0.0)
    assert score < 0.1
    spread0, size0, skew0 = est.quote_adjustments()
    assert spread0 == pytest.approx(1.0, abs=0.3)
    # Toxic flow: agent-buys keep getting picked off (adverse markouts,
    # one-sided sell pressure). Score must climb and defenses engage.
    for _ in range(50):
        score = est.update(fill_side=1, markout=-0.30, flow_imbalance=-0.8)
    assert score > 0.5
    spread1, size1, skew1 = est.quote_adjustments()
    assert spread1 > spread0 + 0.5   # wider spread
    assert size1 < size0 - 0.2       # smaller size
    assert skew1 < 0                 # buys are toxic -> quotes skew down


def test_estimator_is_deterministic():
    seq = [(1, -0.20, -0.5), (-1, +0.05, 0.2), (1, -0.35, -0.9), (-1, -0.10, 0.4)]
    e1, e2 = ToxicityEstimator(), ToxicityEstimator()
    for side, mk, imb in seq * 10:
        assert e1.update(side, mk, imb) == e2.update(side, mk, imb)
    assert e1.quote_adjustments() == e2.quote_adjustments()


def test_defended_agent_beats_baselines_out_of_sample():
    from src.evaluate import compare_out_of_sample

    oos = compare_out_of_sample()
    defended = oos["toxicity_defended"]
    as_base = oos["avellaneda_stoikov"]
    fixed = oos["fixed_spread_baseline"]
    # Aggregate out-of-sample claim (held-out seeds + stressed regime):
    # the defended agent earns more and bleeds less to toxic flow.
    assert defended["total_pnl"] > as_base["total_pnl"]
    assert defended["total_pnl"] > fixed["total_pnl"]
    assert defended["toxic_markout_5t"] >= as_base["toxic_markout_5t"]
