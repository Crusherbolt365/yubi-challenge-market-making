# SUBMISSION

**Problem:** Problem 3 — Adversarial Market-Making Agent
**Candidate Name:** Vidhan Gupta
**Institution & Roll Identifier:** VIT Bhopal | 23BSA10043
**GitHub Repository Link:** https://github.com/Crusherbolt365/yubi-challenge-market-making
**Target Commit Hash:** 90094d9b21c6f31381f054dab16e936062ed87e2 (frozen content commit)

## 1. Problem Definition
A market maker earns the spread from uninformed flow but bleeds to informed/toxic flow trading ahead of moves — adverse selection. The task: quote around mid, bound inventory risk, defend against toxic flow without surrendering spread income. Success: PnL, Sharpe, markouts (the direct adverse-selection measure), hard invariants every tick.

## 2. Solution Approach with Use Case
Each tick the agent quotes bid/ask+sizes around mid; each fill is marked out after 5 ticks (did mid move against us?). An online toxicity estimator turns markouts + order-flow imbalance into a score in [0, 1]; as it rises, the quoter widens spread, shrinks size, skews quotes away from the side being picked off. A risk wrapper enforces spread bounds, inventory cap, kill-switch. Trade-offs: model-based over learned quoting (interpretable, invariant-friendly); realized markouts as the toxicity signal (causal, label-free).

## 3. User Interface Design
Console-first: `make run` prints PnL, Sharpe, markouts, inventory, uptime, OOS table per agent — what a live tournament leaderboard would render.

## 4. System Architecture & Technical Approach
Simulator: GBM mid-price, two vol regimes, jumps; flow: uninformed (55%), informed (10%, trades ahead), toxic (5%, bursts ahead of jumps). Fills are price-sensitive: P = exp(−dist/θ) by kind (θ = 0.08/0.25; toxic crosses anything within 0.60 of mid). Quoting: Avellaneda–Stoikov r = s − qγσ²τ, δ = γσ²τ + (2/γ)·ln(1 + γ/κ). Toxicity: adv = clip((−m₅ − 0.02)/0.15, 0, 1) per fill; score = 0.75·EWMA₀.₀₇(adv) + 0.25·|flow imbalance|; signed pressure EWMA(side·adv) identifies the toxic side. Adjustments: spread ×(1 + 4·score), size ×(1 − 0.75·score), skew = −pressure·0.35·score. The quoter infers fills from inventory deltas, computing markouts from observed mids — fully causal, O(1) state, exact replay, one seeded RNG.

## 5. Invariants, Concurrency & Edge Conditions
Invariants, each tested in `tests/test_invariants.py`: bid < ask, spread in bounds; |inventory| ≤ cap (partial-size capping); no double-fills; accounting identity from fills; kill-switch pull at decayed-loss threshold, resume after decay; deterministic replay; estimator determinism, toxicity response; defended agent beats baselines out-of-sample. Edge cases: empty flow, 10× vol spike with jumps (finite PnL). Concurrency: single-threaded deterministic event loop; quoting ~6.5µs; bit-exact replay outweighs parallelism.

## 6. Empirical Benchmarks & Performance Metrics
20,000 ticks/run, Python 3.12, numpy 2.1.3, single thread. All agents share one RiskWrapper (cap 50; kill-switch 25, decay 0.999). Tuning seeds {42, 7, 11, 3, 5, 9, 13, 21}; OOS = held-out {1001–1003} + stressed regime (12% toxic flow, higher vol/jumps).

| Agent | PnL s42 | Sharpe | Toxic mk5 | Uptime | OOS PnL | OOS tox |
|---|---|---|---|---|---|---|
| Fixed-spread | −537 | −0.78 | −0.033 | 0.69 | +214 | −0.046 |
| Avellaneda–Stoikov | +844 | 5.59 | +0.041 | 0.85 | +647 | +0.021 |
| Toxicity-defended | +1,509 | 5.55 | +0.114 | 1.00 | +869 | +0.096 |

Quote latency p50/p99 = 6.5µs / 15.2µs; ~148k quotes/sec.

## 7. Trade-Off Analysis & Scalability Limits
Defenses buy PnL (+34% over AS OOS), adverse-selection reduction (toxic markout 0.096 vs 0.021) at small inventory cost (mean |inventory| 5.75 vs 4.42; OOS Sharpe 3.75 vs 3.93). The EWMA horizon trades responsiveness against noise: faster adaptation catches bursts sooner, widens on benign variance. Widening escapes toxic flow only when widening + skew exceed the 0.60 toxic band. At 10× flow/symbols the Python loop bottlenecks first; remediation: vectorized flow generation, event-driven quoting, per-symbol sharding (O(1) state/symbol).

## 8. AI Assistance Audit Log (Mandatory)
Tool: Muse (Meta AI assistant), pair-building under candidate direction — scaffold, toxicity implementation, harness wiring, tuning scripts, this draft. Each component was accepted only after tests + out-of-sample benchmarks verified it. Four AI flaws were caught and fixed:
1. **Mis-scaled AS spread + price-insensitive fills (scaffold).** The first AS implementation had an ad-hoc 0.01 scale factor (spreads ~8× too tight; AS lost to the naive baseline), and every order filled regardless of distance. Diagnosis: the baseline comparison. Fix: price-sensitive fills; AS recalibrated in absolute price units; partial-size capping.
2. **Inert kill-switch.** The kill-switch existed but the harness never fed it realized markouts; its one-way accumulator would eventually kill any quoter. Fix: harness feeds 5-tick markouts; accumulator decays per tick (circuit breaker with recovery); pull/recovery tests added.
3. **Overfit tuning.** Coordinate descent on 3 seeds (train PnL 1,240) degraded out-of-sample results (756.6 → 605.9; stressed 568 → 203). Diagnosis: noisy objective; one seed drove the mean. Fix: 8-seed robust objective (mean − 0.5σ), held-out validation gate; shipped parameters sit on a plateau (top-5 within 3%), pass it (OOS 868.8, stressed 1,105).
4. **Broken Docker build.** The Dockerfile ran `pip install` before copying `src/`, so setuptools failed the wheel build — a container-build failure. Fix: copy `src/` first; verified by simulating the build layers.
