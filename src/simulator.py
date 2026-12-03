"""Market & order-flow simulator for the market-making challenge.

Design
------
- Mid-price: geometric Brownian motion with volatility regimes and jumps,
  so the agent faces calm, volatile, and gapping markets in one run.
- Order flow: three populations arriving as marketable orders against the
  agent's quotes:
    * uninformed  -- random side/size; the spread income source
    * informed    -- trades in the direction of the next price move
    * toxic       -- bursts that pick off stale quotes just before a jump
- Fill model: an incoming order fills against the agent's quote if it
  crosses (buy order vs ask, sell order vs bid). Every fill records a
  markout: the mid-price move over the following ticks, which is how
  adverse selection is measured (negative markout = picked off).

Everything is driven by a single seeded RNG so runs replay exactly
(determinism invariant).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class SimConfig:
    seed: int = 42
    n_ticks: int = 20_000
    start_price: float = 100.0
    # Volatility regimes: (fraction of run, per-tick sigma)
    vol_regimes: tuple[tuple[float, float], ...] = ((0.6, 0.0008), (0.4, 0.0025))
    jump_prob: float = 0.002          # per-tick probability of a price jump
    jump_scale: float = 0.01          # jump size ~ N(0, jump_scale)
    # Flow mix (probabilities per tick of an order arriving)
    p_uninformed: float = 0.55
    p_informed: float = 0.10
    p_toxic: float = 0.05
    max_order_size: int = 5
    markout_horizons: tuple[int, ...] = (1, 5, 30)
    # Price sensitivity of fills: P(fill) = exp(-dist / theta), where dist is
    # how far the quote sits from mid on the order's side. Uninformed flow is
    # price-sensitive; informed less so; toxic flow crosses almost anything
    # inside its band. This creates the core market-making trade-off: wider
    # quotes earn more per fill but fill less and bleed less to toxic flow.
    theta_uninformed: float = 0.08
    theta_informed: float = 0.25
    toxic_band: float = 0.60


def fill_probability(order: Order, quote, mid: float, cfg: SimConfig) -> float:
    """Probability an order fills against the current quote."""
    if order.side == 1:  # buy order vs ask
        dist = max(quote.ask - mid, 0.0)
    else:                # sell order vs bid
        dist = max(mid - quote.bid, 0.0)
    if order.kind == "uninformed":
        return float(np.exp(-dist / cfg.theta_uninformed))
    if order.kind == "informed":
        return float(np.exp(-dist / cfg.theta_informed))
    # toxic: crosses anything inside the band, decays beyond it
    if dist <= cfg.toxic_band:
        return 1.0
    return float(np.exp(-(dist - cfg.toxic_band) / cfg.theta_informed))


@dataclass
class Order:
    tick: int
    side: int          # +1 = buy (hits ask), -1 = sell (hits bid)
    size: int
    kind: str          # "uninformed" | "informed" | "toxic"


@dataclass
class Fill:
    tick: int
    side: int          # agent side: +1 agent bought, -1 agent sold
    price: float
    size: int
    kind: str
    mid_at_fill: float


def generate_mid_prices(rng: np.random.Generator, cfg: SimConfig) -> np.ndarray:
    """GBM mid-price path with vol regimes and jumps. Shape (n_ticks,)."""
    sigmas = np.empty(cfg.n_ticks)
    start = 0
    for frac, sigma in cfg.vol_regimes:
        stop = min(cfg.n_ticks, start + int(round(frac * cfg.n_ticks)))
        sigmas[start:stop] = sigma
        start = stop
    sigmas[start:] = cfg.vol_regimes[-1][1]

    shocks = rng.standard_normal(cfg.n_ticks)
    jumps = (rng.random(cfg.n_ticks) < cfg.jump_prob) * rng.normal(
        0.0, cfg.jump_scale, cfg.n_ticks
    )
    log_returns = -0.5 * sigmas**2 + sigmas * shocks + jumps
    log_prices = np.log(cfg.start_price) + np.cumsum(log_returns)
    return np.exp(log_prices)


def generate_flow(
    rng: np.random.Generator, mid: np.ndarray, cfg: SimConfig
) -> list[Order]:
    """Order flow against the agent's quotes.

    Informed orders look one tick ahead (they trade with the next move).
    Toxic orders cluster in the ticks just before large moves, which is
    what makes stale quotes bleed.
    """
    n = len(mid)
    next_move = np.zeros(n)
    next_move[:-1] = np.sign(mid[1:] - mid[:-1])

    orders: list[Order] = []
    for t in range(n - 1):
        u = rng.random()
        if u < cfg.p_uninformed:
            side = 1 if rng.random() < 0.5 else -1
            kind = "uninformed"
        elif u < cfg.p_uninformed + cfg.p_informed:
            side = int(next_move[t]) or (1 if rng.random() < 0.5 else -1)
            kind = "informed"
        elif u < cfg.p_uninformed + cfg.p_informed + cfg.p_toxic:
            # Toxic flow: same direction as the imminent move, larger size.
            side = int(next_move[t]) or (1 if rng.random() < 0.5 else -1)
            kind = "toxic"
        else:
            continue
        size = int(rng.integers(1, cfg.max_order_size + 1))
        if kind == "toxic":
            size = cfg.max_order_size
        orders.append(Order(tick=t, side=side, size=size, kind=kind))
    return orders


@dataclass
class BacktestResult:
    fills: list[Fill] = field(default_factory=list)
    pnl_per_tick: np.ndarray | None = None
    inventory_per_tick: np.ndarray | None = None
    markouts: dict[int, np.ndarray] | None = None  # horizon -> per-fill markout
    quoted_ticks: int = 0  # ticks where the agent posted a quote (uptime)


def run_backtest(agent, cfg: SimConfig) -> BacktestResult:
    """Run one agent over one simulated market.

    The agent is asked for a quote each tick given (mid, inventory, tick).
    Orders arriving that tick fill against the quote; accounting is exact:
    cash and inventory are updated per fill, and end-of-run PnL marks
    inventory to the final mid.
    """
    rng = np.random.default_rng(cfg.seed)
    mid = generate_mid_prices(rng, cfg)
    flow = generate_flow(rng, mid, cfg)
    orders_by_tick: dict[int, list[Order]] = {}
    for o in flow:
        orders_by_tick.setdefault(o.tick, []).append(o)

    cash = 0.0
    inventory = 0
    fills: list[Fill] = []
    pnl_per_tick = np.zeros(cfg.n_ticks)
    inventory_per_tick = np.zeros(cfg.n_ticks, dtype=int)
    filled_order_ids: set[int] = set()
    quoted_ticks = 0

    # Realized-markout feed: when a fill's 5-tick markout completes, hand
    # it to the agent's risk layer (RiskWrapper.note_markout) so the
    # kill-switch is live in the backtest for every agent uniformly.
    # Causal: a markout completing at tick t uses only mid[t].
    note_markout = getattr(agent, "note_markout", None)
    pending_markouts: list[tuple[int, int, float]] = []  # (complete_tick, side, price)

    for t in range(cfg.n_ticks):
        if note_markout is not None and pending_markouts:
            still_pending: list[tuple[int, int, float]] = []
            for complete_tick, side, price in pending_markouts:
                if complete_tick <= t:
                    note_markout(side * (float(mid[t]) - price))
                else:
                    still_pending.append((complete_tick, side, price))
            pending_markouts = still_pending

        quote = agent.quote(mid=float(mid[t]), inventory=inventory, tick=t)
        if quote is not None:
            quoted_ticks += 1
            for o in orders_by_tick.get(t, []):
                oid = id(o)
                if oid in filled_order_ids:
                    continue  # no double-fills invariant
                if rng.random() >= fill_probability(o, quote, float(mid[t]), cfg):
                    continue  # quote too far from mid; order does not cross
                if o.side == 1 and quote.ask_size > 0:
                    size = min(o.size, quote.ask_size)
                    cash += size * quote.ask
                    inventory -= size
                    fills.append(Fill(t, -1, quote.ask, size, o.kind, float(mid[t])))
                    filled_order_ids.add(oid)
                    pending_markouts.append((t + 5, -1, quote.ask))
                elif o.side == -1 and quote.bid_size > 0:
                    size = min(o.size, quote.bid_size)
                    cash -= size * quote.bid
                    inventory += size
                    fills.append(Fill(t, +1, quote.bid, size, o.kind, float(mid[t])))
                    filled_order_ids.add(oid)
                    pending_markouts.append((t + 5, +1, quote.bid))
        pnl_per_tick[t] = cash + inventory * float(mid[t])
        inventory_per_tick[t] = inventory

    # Markouts: for a fill where the agent bought (side +1), markout at
    # horizon h is mid[t+h] - fill_price (positive = good fill).
    markouts: dict[int, np.ndarray] = {}
    for h in cfg.markout_horizons:
        vals = []
        for f in fills:
            t2 = min(f.tick + h, cfg.n_ticks - 1)
            vals.append(f.side * (float(mid[t2]) - f.price))
        markouts[h] = np.array(vals)

    return BacktestResult(
        fills=fills,
        pnl_per_tick=pnl_per_tick,
        inventory_per_tick=inventory_per_tick,
        markouts=markouts,
        quoted_ticks=quoted_ticks,
    )
