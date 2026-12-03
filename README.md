# Yubi Challenge — Problem 3: Adversarial Market-Making Agent

An automated market-making agent that quotes profitably while staying
resilient to adverse selection and toxic order flow, evaluated in a
deterministic market simulator with uninformed, informed, and toxic
order-flow populations.

## Run it (one command)

```bash
make run        # simulate -> quote -> evaluate on sample data (< 3 min)
make test       # invariant + edge-case + determinism test suite
make bench      # baseline comparison + latency/throughput benchmarks
make docker     # same, inside the pinned container
```

Requires Python 3.12. Dependencies are pinned in `pyproject.toml`
(numpy 2.1.3; pytest 8.3.4 for tests). `pip install .[test]` reproduces
the environment exactly.

## Architecture

```
src/
  simulator.py   Mid-price process (GBM + vol regimes + jumps), three-population
                 order flow (uninformed / informed / toxic), fill model with
                 markout measurement. Single seeded RNG => exact replay.
  agent.py       Quoters: fixed-spread baseline, Avellaneda-Stoikov
                 inventory-aware quoting, toxicity-defense layer (online
                 markout/flow-imbalance estimator), and a RiskWrapper that
                 enforces spread bounds, inventory caps, and a kill-switch
                 in the quoting path.
  evaluate.py    Metrics (PnL, Sharpe, inventory profile, markouts by
                 horizon, fill mix), baseline comparison, and latency /
                 throughput benchmarks.
tests/
  test_invariants.py   One test per system invariant, plus edge cases
                       (empty flow, volatility spike) and replay determinism.
```

## Execution flow

1. The simulator generates a mid-price path and an order-flow stream.
2. Each tick, the agent quotes bid/ask + sizes from (mid, inventory, tick);
   the RiskWrapper enforces hard limits before the quote reaches the market.
3. Arriving orders fill against the quote; every fill is marked out over
   1/5/30 ticks to measure adverse selection.
4. The evaluator reports PnL, Sharpe, inventory, markouts, and fill mix
   against two baselines (fixed-spread, vanilla Avellaneda-Stoikov) and
   benchmarks quoting latency/throughput.

## Invariants (each proven by a test)

- Bid < ask on every quote; spread within [min, max] bounds
- |Inventory| ≤ cap (inventory-increasing side pulled at the cap)
- No double-fills; exact cash/inventory accounting per fill
- Kill-switch pulls quotes when decayed cumulative markout loss breaches threshold, resumes after decay
- Deterministic replay: same seed + flow ⇒ identical fills and PnL

See `SUBMISSION.md` for the full technical write-up, benchmarks, and the
AI assistance audit log.
