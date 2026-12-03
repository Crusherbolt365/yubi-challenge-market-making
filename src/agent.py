"""Market-making agents.

Layers:
  1. FixedSpreadQuoter      -- naive baseline; the benchmark to beat.
  2. AvellanedaStoikovQuoter-- inventory-aware quoting (reservation price
                               skewed by inventory, volatility-scaled spread).
  3. ToxicityAwareQuoter    -- AS quoting defended by an online toxicity
                               estimate (EWMA of adverse 5-tick markouts +
                               order-flow imbalance): widen spreads, shrink
                               size, and skew quotes away from the toxic
                               side as the score rises.

Every quoter is wrapped by RiskWrapper, which enforces the hard invariants
in the quoting path itself (not as afterthoughts):
  - bid < ask, spread within [min_spread, max_spread]
  - |inventory| <= inventory_cap (partial-size capping: a fill can never
    push |inventory| past the cap)
  - kill-switch: decayed cumulative markout loss at/above a threshold
    pulls quotes; quoting resumes once the loss decays below it
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float
    bid_size: int
    ask_size: int


@dataclass(frozen=True)
class RiskLimits:
    min_spread: float = 0.02
    max_spread: float = 2.0
    inventory_cap: int = 50
    quote_size: int = 3
    kill_switch_loss: float = 25.0  # decayed markout loss that pulls quotes
    kill_switch_decay: float = 0.999  # per-tick decay of accumulated loss


class FixedSpreadQuoter:
    """Baseline: constant half-spread around mid, fixed size."""

    def __init__(self, half_spread: float = 0.05, size: int = 3):
        self.half_spread = half_spread
        self.size = size

    def quote(self, mid: float, inventory: int, tick: int) -> Quote:
        return Quote(
            bid=mid - self.half_spread,
            ask=mid + self.half_spread,
            bid_size=self.size,
            ask_size=self.size,
        )


class AvellanedaStoikovQuoter:
    """Inventory-aware quoting (Avellaneda & Stoikov, 2008).

    Reservation price:  r = s - q * gamma * sigma^2 * (T - t)
    Optimal spread:     d = gamma * sigma^2 * (T - t)
                            + (2 / gamma) * ln(1 + gamma / kappa)

    where s = mid, q = inventory, gamma = risk aversion, sigma = ABSOLUTE
    per-tick price volatility (price units, not relative), kappa = fill-
    intensity decay (1/price), (T - t) = time to horizon (scaled to [0, 1]).
    Long inventory shifts both quotes down (encourages selling, discourages
    buying); higher volatility widens the spread.

    Calibration note: kappa must match the simulator's fill decay
    (theta_uninformed) or the spread term is meaningless — fitting kappa
    to observed fill rates is part of the build, and the first scaffold
    run (mis-scaled spread) is logged in SUBMISSION.md's AI audit log.
    """

    def __init__(
        self,
        gamma: float = 0.5,
        kappa: float = 8.0,
        sigma: float = 0.2,
        horizon_ticks: int = 20_000,
        size: int = 3,
    ):
        self.gamma = gamma
        self.kappa = kappa
        self.sigma = sigma
        self.horizon_ticks = horizon_ticks
        self.size = size

    def quote(self, mid: float, inventory: int, tick: int) -> Quote:
        tau = max(self.horizon_ticks - tick, 1) / self.horizon_ticks
        reservation = mid - inventory * self.gamma * self.sigma**2 * tau
        spread = (
            self.gamma * self.sigma**2 * tau
            + (2.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa)
        )
        half = spread / 2.0
        return Quote(
            bid=reservation - half,
            ask=reservation + half,
            bid_size=self.size,
            ask_size=self.size,
        )


class ToxicityEstimator:
    """Online adverse-selection (toxicity) estimate from realized markouts.

    Design:
      - Each completed fill markout (5-tick) is scored for adversity:
        adv = clip((-markout - dead_zone) / adverse_scale, 0, 1). The
        dead-zone ignores markouts within noise of zero; adverse_scale
        sets what counts as a fully toxic fill (a 0.15 adverse move,
        roughly one AS half-spread beyond the dead-zone).
      - Toxicity is an EWMA of adv (effective memory ~1/alpha fills),
        blended with the magnitude of order-flow imbalance so one-sided
        pressure raises the score before markouts fully confirm it.
      - A signed EWMA of (fill_side * adv) tracks WHICH side is toxic:
        positive pressure means agent-buys are being picked off, so the
        quoting layer skews both quotes down (buy less, sell more).
      - Output score in [0, 1]; quote_adjustments maps it monotonically
        to (spread multiplier, size multiplier, skew): higher toxicity
        => wider spread, smaller size, quotes skewed away from the
        toxic side.

    The estimator is causal: it consumes only completed markouts and
    past flow. `window` is retained from the interface stub as the
    nominal horizon the EWMA approximates.

    Parameter calibration: defaults were selected on 8 training seeds
    by a robust objective (mean PnL - 0.5 * std) and validated on
    held-out seeds plus a stressed regime (see SUBMISSION.md section
    6). An earlier coordinate-descent fit on 3 seeds overfit and was
    rejected by the validation gate; that episode is in the AI audit
    log (section 8).
    """

    def __init__(
        self,
        window: int = 200,
        ewma_alpha: float = 0.07,
        adverse_scale: float = 0.15,
        dead_zone: float = 0.02,
        imbalance_weight: float = 0.25,
        max_spread_mult: float = 5.0,
        min_size_mult: float = 0.25,
        max_skew: float = 0.35,
    ):
        self.window = window
        self.ewma_alpha = ewma_alpha
        self.adverse_scale = adverse_scale
        self.dead_zone = dead_zone
        self.imbalance_weight = imbalance_weight
        self.max_spread_mult = max_spread_mult
        self.min_size_mult = min_size_mult
        self.max_skew = max_skew
        self.score = 0.0
        self._markout_tox = 0.0
        self._pressure = 0.0
        self._imbalance = 0.0

    def update(self, fill_side: int, markout: float, flow_imbalance: float) -> float:
        adv = min(max((-markout - self.dead_zone) / self.adverse_scale, 0.0), 1.0)
        a = self.ewma_alpha
        self._markout_tox += a * (adv - self._markout_tox)
        self._pressure += a * (fill_side * adv - self._pressure)
        self._imbalance = min(max(flow_imbalance, -1.0), 1.0)
        blended = (1.0 - self.imbalance_weight) * self._markout_tox + (
            self.imbalance_weight * abs(self._imbalance)
        )
        self.score = min(max(blended, 0.0), 1.0)
        return self.score

    def quote_adjustments(self) -> tuple[float, float, float]:
        """Return (spread_multiplier, size_multiplier, skew) for the score."""
        s = self.score
        spread_mult = 1.0 + (self.max_spread_mult - 1.0) * s
        size_mult = 1.0 - (1.0 - self.min_size_mult) * s
        skew = -self._pressure * self.max_skew * s
        return spread_mult, size_mult, skew


class ToxicityAwareQuoter:
    """Avellaneda-Stoikov quoting defended by the toxicity estimator.

    The quoter learns only from what a real desk could observe: its own
    quotes, its inventory, and the mid-price path. Fills are inferred
    from inventory deltas between ticks (exact here: at most one order
    arrives per tick and fills execute at the quoter's own bid/ask);
    5-tick markouts are computed when the horizon mid is observed.
    Everything is causal — no fill, price, or flow information from the
    future enters a quote.

    Order-flow imbalance is the EWMA of signed fill volume (order side:
    +1 buy pressure against the ask, -1 sell pressure against the bid),
    normalized by the EWMA of unsigned volume, clipped to [-1, 1].
    """

    def __init__(
        self,
        base: AvellanedaStoikovQuoter | None = None,
        estimator: ToxicityEstimator | None = None,
        markout_horizon: int = 5,
        flow_alpha: float = 0.05,
    ):
        self.base = base or AvellanedaStoikovQuoter()
        self.estimator = estimator or ToxicityEstimator()
        self.markout_horizon = markout_horizon
        self.flow_alpha = flow_alpha
        self._last_quote: Quote | None = None
        self._last_inventory = 0
        self._pending: list[tuple[int, int, float]] = []  # (complete_tick, side, price)
        self._flow_ewma = 0.0
        self._vol_ewma = 0.0

    def _imbalance(self) -> float:
        if self._vol_ewma <= 1e-9:
            return 0.0
        return min(max(self._flow_ewma / self._vol_ewma, -1.0), 1.0)

    def quote(self, mid: float, inventory: int, tick: int) -> Quote:
        # 1. Infer the fill (if any) against last tick's quote.
        if self._last_quote is not None:
            delta = inventory - self._last_inventory
            if delta != 0:
                side = 1 if delta > 0 else -1  # agent side
                price = self._last_quote.bid if side == 1 else self._last_quote.ask
                size = abs(delta)
                self._pending.append((tick - 1 + self.markout_horizon, side, price))
                order_side = -side
                self._flow_ewma += self.flow_alpha * (order_side * size - self._flow_ewma)
                self._vol_ewma += self.flow_alpha * (size - self._vol_ewma)

        # 2. Complete markouts whose horizon mid is now observed.
        imbalance = self._imbalance()
        still_pending: list[tuple[int, int, float]] = []
        for complete_tick, side, price in self._pending:
            if complete_tick <= tick:
                self.estimator.update(side, side * (mid - price), imbalance)
            else:
                still_pending.append((complete_tick, side, price))
        self._pending = still_pending

        # 3. Base AS quote, defended: widen, shrink, skew with toxicity.
        base = self.base.quote(mid=mid, inventory=inventory, tick=tick)
        spread_mult, size_mult, skew = self.estimator.quote_adjustments()
        center = (base.bid + base.ask) / 2.0 + skew
        half = (base.ask - base.bid) / 2.0 * spread_mult
        size = max(1, round(base.bid_size * size_mult))
        q = Quote(bid=center - half, ask=center + half, bid_size=size, ask_size=size)
        self._last_quote = q
        self._last_inventory = inventory
        return q


class RiskWrapper:
    """Enforces hard risk invariants around any quoter.

    The kill-switch accumulates adverse (negative) markouts with a
    per-tick decay, so it acts as a circuit breaker against toxic
    bursts: quotes pull while decayed loss is at/above the threshold
    and resume once it decays back below. A one-way accumulator would
    eventually kill every quoter on a long run regardless of current
    conditions; the decay makes the switch respond to RECENT adverse
    selection, which is the risk it exists to bound.
    """

    def __init__(self, inner, limits: RiskLimits = RiskLimits()):
        self.inner = inner
        self.limits = limits
        self.cumulative_markout_loss = 0.0
        self.killed = False
        self._last_tick = 0

    def note_markout(self, markout: float) -> None:
        """Feed realized markouts so the kill-switch can react."""
        if markout < 0:
            self.cumulative_markout_loss += -markout
        self.killed = self.cumulative_markout_loss >= self.limits.kill_switch_loss

    def quote(self, mid: float, inventory: int, tick: int) -> Quote | None:
        dt = max(tick - self._last_tick, 0)
        if dt:
            self.cumulative_markout_loss *= self.limits.kill_switch_decay**dt
            self._last_tick = tick
            self.killed = self.cumulative_markout_loss >= self.limits.kill_switch_loss
        if self.killed:
            return None
        q = self.inner.quote(mid=mid, inventory=inventory, tick=tick)

        spread = q.ask - q.bid
        if spread < self.limits.min_spread:
            pad = (self.limits.min_spread - spread) / 2.0
            q = Quote(q.bid - pad, q.ask + pad, q.bid_size, q.ask_size)
        elif spread > self.limits.max_spread:
            center = (q.bid + q.ask) / 2.0
            half = self.limits.max_spread / 2.0
            q = Quote(center - half, center + half, q.bid_size, q.ask_size)

        # Partial-size capping: a fill can never push |inventory| past the
        # cap, so the cap invariant holds exactly (not just on average).
        bid_size = max(0, min(q.bid_size, self.limits.inventory_cap - inventory))
        ask_size = max(0, min(q.ask_size, self.limits.inventory_cap + inventory))
        if bid_size == 0 and ask_size == 0:
            return None
        return Quote(q.bid, q.ask, bid_size, ask_size)
