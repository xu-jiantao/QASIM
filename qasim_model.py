"""
QASIM: Quality-Aware Stackelberg Incentive Mechanism for Federated Learning
============================================================================
Core model and equilibrium solver.

Two-level Stackelberg game:
  - Leader (Server): chooses per-client unit price vector p = (p_1,...,p_N)
  - Followers (Clients): each chooses (x_i, y_i) — data quantity & quality
        x_i >= 0 : number of training samples contributed
        y_i in (0,1)   : per-sample quality (e.g., labeling effort)

Client i utility:
    U_i(x_i, y_i; p_i) = p_i * x_i * y_i - (theta_i/2)*x_i^2 - mu_i * y_i/(1-y_i)

Server utility (separable, log-concave aggregator):
    U_s(p) = V * sum_i log(1 + x_i*(p_i) * y_i*(p_i)) - sum_i p_i * x_i*(p_i)*y_i*(p_i)

Reference: paper "QASIM: ..." (this work, 2026).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Callable
from scipy.optimize import brentq, minimize_scalar


# ---------------------------------------------------------------------------
# Client type
# ---------------------------------------------------------------------------
@dataclass
class ClientType:
    theta: float       # computation cost coefficient (>0)
    mu: float          # privacy/quality cost coefficient (>0)
    x_max: float = np.inf  # capacity cap (optional)


# ---------------------------------------------------------------------------
# Client best response
# ---------------------------------------------------------------------------
def participation_threshold(theta: float, mu: float) -> float:
    """Minimum p_i for interior participation: p_i > (3 sqrt(3 mu*theta))/2.

    Derivation: f(y) = p^2 y (1-y)^2 - mu*theta has unique max at y=1/3,
    f(1/3) = 4 p^2 / 27 - mu*theta > 0  <=>  p > (3 sqrt(3 mu theta))/2
    """
    return 1.5 * np.sqrt(3.0 * mu * theta)


def client_best_response(p_i: float, ct: ClientType) -> Tuple[float, float, float]:
    """Compute (x_i*, y_i*, U_i*) given price p_i and client type ct.

    Returns (0, 0, 0) when client opts out.
    """
    p_thresh = participation_threshold(ct.theta, ct.mu)
    if p_i <= p_thresh + 1e-12:
        return 0.0, 0.0, 0.0

    # f(y) = p^2 y (1-y)^2 - mu*theta = 0
    f = lambda y: p_i ** 2 * y * (1.0 - y) ** 2 - ct.mu * ct.theta

    # The maximizer is the root in (1/3, 1).
    try:
        # f(1/3) > 0, f(1)= -mu*theta < 0 => root in (1/3, 1)
        y_star = brentq(f, 1.0 / 3.0 + 1e-9, 1.0 - 1e-9, xtol=1e-12)
    except ValueError:
        # numerical safeguard
        return 0.0, 0.0, 0.0

    x_star = (p_i * y_star) / ct.theta
    if x_star > ct.x_max:
        # capacity binding: x_i = x_max, re-solve y
        x_star = ct.x_max
        # FOC for y at fixed x: p*x - mu/(1-y)^2 = 0  =>  y = 1 - sqrt(mu/(p*x))
        inside = ct.mu / (p_i * x_star)
        if inside >= 1.0:
            y_star = 0.0
        else:
            y_star = 1.0 - np.sqrt(inside)

    u_i = (
        p_i * x_star * y_star
        - 0.5 * ct.theta * x_star ** 2
        - ct.mu * (y_star / (1.0 - y_star + 1e-12))
    )
    return x_star, y_star, u_i


def quality_contribution(p_i: float, ct: ClientType) -> float:
    """q_i = x_i * y_i"""
    x, y, _ = client_best_response(p_i, ct)
    return x * y


# ---------------------------------------------------------------------------
# Server optimal pricing
# ---------------------------------------------------------------------------
def server_utility_per_client(p_i: float, ct: ClientType, V: float) -> float:
    """U_s^i(p_i) = V * log(1 + q_i*(p_i)) - p_i * q_i*(p_i)"""
    q = quality_contribution(p_i, ct)
    return V * np.log1p(q) - p_i * q


def optimal_price_for_client(ct: ClientType, V: float,
                             p_lo: float = 0.0, p_hi: float = None) -> Tuple[float, float]:
    """Server's optimal price for one client (separable problem)."""
    if p_hi is None:
        # heuristic upper bound: high price stops being profitable
        p_hi = max(50.0, 50.0 * np.sqrt(ct.mu * ct.theta) + 5.0 * V)
    # We need price >= participation threshold otherwise contribution = 0
    p_thr = participation_threshold(ct.theta, ct.mu)
    # Use bounded scalar minimization on -U_s
    res = minimize_scalar(
        lambda p: -server_utility_per_client(p, ct, V),
        bounds=(max(p_lo, p_thr) + 1e-6, p_hi),
        method="bounded",
        options={"xatol": 1e-6},
    )
    p_star = float(res.x)
    u_star = -float(res.fun)
    # Compare with non-participation: U_s = 0 at p=0
    if u_star < 0:
        return 0.0, 0.0
    return p_star, u_star


def solve_stackelberg(client_types: list[ClientType], V: float) -> dict:
    """Find Stackelberg equilibrium for full system."""
    N = len(client_types)
    p_star = np.zeros(N)
    x_star = np.zeros(N)
    y_star = np.zeros(N)
    q_star = np.zeros(N)
    u_clients = np.zeros(N)
    u_server_per_i = np.zeros(N)

    for i, ct in enumerate(client_types):
        p_i, u_i_s = optimal_price_for_client(ct, V)
        p_star[i] = p_i
        u_server_per_i[i] = u_i_s
        if p_i > 0:
            xi, yi, u_i = client_best_response(p_i, ct)
            x_star[i] = xi
            y_star[i] = yi
            q_star[i] = xi * yi
            u_clients[i] = u_i

    u_server = float(np.sum(u_server_per_i))
    u_total_client = float(np.sum(u_clients))
    welfare = u_server + u_total_client
    return dict(
        p=p_star, x=x_star, y=y_star, q=q_star,
        u_server=u_server, u_server_per_i=u_server_per_i,
        u_clients=u_clients, u_total_client=u_total_client,
        welfare=welfare,
    )


# ---------------------------------------------------------------------------
# Baseline mechanisms
# ---------------------------------------------------------------------------
def solve_uniform_pricing(client_types: list[ClientType], V: float) -> dict:
    """Baseline: single uniform price p* shared by all clients."""
    def total_server_utility(p):
        return sum(server_utility_per_client(p, ct, V) for ct in client_types)

    # search range
    p_hi = max(50.0,
               50.0 * max(np.sqrt(ct.mu * ct.theta) for ct in client_types) + 5.0 * V)
    res = minimize_scalar(
        lambda p: -total_server_utility(p),
        bounds=(1e-6, p_hi),
        method="bounded",
        options={"xatol": 1e-6},
    )
    p_uni = float(res.x)
    N = len(client_types)
    p_star = np.full(N, p_uni)
    x_star = np.zeros(N); y_star = np.zeros(N); q_star = np.zeros(N)
    u_clients = np.zeros(N); u_server_per_i = np.zeros(N)
    for i, ct in enumerate(client_types):
        x, y, u = client_best_response(p_uni, ct)
        x_star[i], y_star[i], q_star[i] = x, y, x * y
        u_clients[i] = u
        u_server_per_i[i] = server_utility_per_client(p_uni, ct, V)
    return dict(
        p=p_star, x=x_star, y=y_star, q=q_star,
        u_server=float(u_server_per_i.sum()),
        u_server_per_i=u_server_per_i,
        u_clients=u_clients,
        u_total_client=float(u_clients.sum()),
        welfare=float(u_server_per_i.sum() + u_clients.sum()),
    )


def solve_quantity_only(client_types: list[ClientType], V: float,
                        y0: float = 0.5) -> dict:
    """Baseline: server pays only on quantity (no quality bonus).

    Clients deliver a regulated default quality y0 (e.g., minimum labelling effort).
    Effective contribution to the model is q_eff = y0 * x.
    Client pays the (fixed) privacy cost mu * y0/(1-y0) upon participation.
    Server's per-client utility: V * log(1 + y0 * x*(p)) - p * x*(p).
    """
    N = len(client_types)
    p_star = np.zeros(N); x_star = np.zeros(N)
    y_star = np.full(N, y0); q_star = np.zeros(N)
    u_clients = np.zeros(N); u_server_per_i = np.zeros(N)
    privacy_lump = lambda mu: mu * y0 / (1.0 - y0)

    for i, ct in enumerate(client_types):
        # Client BR: x*(p) = p/theta
        # Server FOC: V*y0/(1 + y0*p/theta) * (1/theta) - 2p/theta = 0
        # => V*y0 = 2p(1 + y0 p / theta) = 2p + 2 y0 p^2 / theta
        # => 2 y0 p^2 + 2 theta p - V theta y0 = 0
        # p = [-2 theta + sqrt(4 theta^2 + 8 y0^2 V theta)] / (4 y0)
        disc = ct.theta ** 2 + 2.0 * y0 ** 2 * V * ct.theta
        p = (-ct.theta + np.sqrt(disc)) / (2.0 * y0)
        if p <= 0:
            continue
        x = p / ct.theta
        u_i = p * x - 0.5 * ct.theta * x ** 2 - privacy_lump(ct.mu)
        if u_i < 0:
            # Client refuses to participate
            continue
        p_star[i] = p
        x_star[i] = x
        q_star[i] = y0 * x
        u_clients[i] = u_i
        u_server_per_i[i] = V * np.log1p(y0 * x) - p * x
    return dict(
        p=p_star, x=x_star, y=y_star, q=q_star,
        u_server=float(u_server_per_i.sum()),
        u_server_per_i=u_server_per_i,
        u_clients=u_clients,
        u_total_client=float(u_clients.sum()),
        welfare=float(u_server_per_i.sum() + u_clients.sum()),
    )


def solve_equal_budget(client_types: list[ClientType], V: float,
                       budget: float = None) -> dict:
    """Baseline: server allocates fixed total budget B equally across clients (per-unit price)."""
    if budget is None:
        # Match the QASIM total expenditure baseline (heuristic)
        ref = solve_stackelberg(client_types, V)
        budget = float(np.sum(ref["p"] * ref["q"]))
    N = len(client_types)
    # Equal price: p_i = budget/N divided proportionally? We give each client price p_i such
    # that p_i * q_i*(p_i) = budget/N. Solve per-client.
    p_star = np.zeros(N); x_star = np.zeros(N); y_star = np.zeros(N); q_star = np.zeros(N)
    u_clients = np.zeros(N); u_server_per_i = np.zeros(N)
    target_spend = budget / N
    for i, ct in enumerate(client_types):
        # spend(p) = p * q(p) — monotone in p above participation threshold
        def spend(p):
            return p * quality_contribution(p, ct)
        p_thr = participation_threshold(ct.theta, ct.mu)
        try:
            # find p such that spend(p)=target_spend
            p_hi_root = max(p_thr * 5.0, 100.0)
            while spend(p_hi_root) < target_spend and p_hi_root < 1e6:
                p_hi_root *= 2.0
            p = brentq(lambda p: spend(p) - target_spend,
                       p_thr + 1e-6, p_hi_root, xtol=1e-6)
        except ValueError:
            p = p_thr + 1e-3
        p_star[i] = p
        x, y, u = client_best_response(p, ct)
        x_star[i] = x; y_star[i] = y; q_star[i] = x*y
        u_clients[i] = u
        u_server_per_i[i] = server_utility_per_client(p, ct, V)
    return dict(
        p=p_star, x=x_star, y=y_star, q=q_star,
        u_server=float(u_server_per_i.sum()),
        u_server_per_i=u_server_per_i,
        u_clients=u_clients,
        u_total_client=float(u_clients.sum()),
        welfare=float(u_server_per_i.sum() + u_clients.sum()),
    )


# ---------------------------------------------------------------------------
# Iterative best-response dynamics (algorithm convergence study)
# ---------------------------------------------------------------------------
def best_response_dynamics(client_types: list[ClientType], V: float,
                           T: int = 50, p_init: float | None = None,
                           damping: float = 0.4,
                           tol: float = 1e-8):
    """Simulate iterative best response with damping (Krasnosel'skii--Mann)."""
    N = len(client_types)
    if p_init is None:
        p_init = 1.0
    p = np.full(N, p_init, dtype=float)
    history = [p.copy()]
    p_eq = solve_stackelberg(client_types, V)["p"]
    err = [np.linalg.norm(p - p_eq, ord=np.inf)]
    for t in range(T):
        for i in range(N):
            p_i_star, _ = optimal_price_for_client(client_types[i], V)
            p[i] = (1.0 - damping) * p[i] + damping * p_i_star
        history.append(p.copy())
        e = np.linalg.norm(p - p_eq, ord=np.inf)
        err.append(e)
        if e < tol:
            break
    return np.array(history), np.array(err), p_eq


# ---------------------------------------------------------------------------
# Convenience generators
# ---------------------------------------------------------------------------
def make_heterogeneous_clients(N: int, seed: int = 42,
                               theta_range=(0.5, 5.0),
                               mu_range=(0.05, 1.0)) -> list[ClientType]:
    rng = np.random.default_rng(seed)
    thetas = rng.uniform(*theta_range, size=N)
    mus = rng.uniform(*mu_range, size=N)
    return [ClientType(theta=float(t), mu=float(m)) for t, m in zip(thetas, mus)]


if __name__ == "__main__":
    # Quick sanity check
    cts = make_heterogeneous_clients(5, seed=1)
    V = 20.0
    res = solve_stackelberg(cts, V)
    print("== QASIM Stackelberg ==")
    print("Prices:    ", np.round(res["p"], 3))
    print("Quality y: ", np.round(res["y"], 3))
    print("Quantity x:", np.round(res["x"], 3))
    print("q_i:       ", np.round(res["q"], 3))
    print(f"Server utility = {res['u_server']:.4f}")
    print(f"Client surplus = {res['u_total_client']:.4f}")
    print(f"Welfare        = {res['welfare']:.4f}")

    print("\n== Uniform Pricing ==")
    res_up = solve_uniform_pricing(cts, V)
    print(f"Uniform p* = {res_up['p'][0]:.4f}")
    print(f"Server utility = {res_up['u_server']:.4f}")
    print(f"Welfare        = {res_up['welfare']:.4f}")

    print("\n== Quantity-Only ==")
    res_qo = solve_quantity_only(cts, V)
    print(f"Server utility = {res_qo['u_server']:.4f}")
    print(f"Welfare        = {res_qo['welfare']:.4f}")

    print("\n== Equal Budget ==")
    res_eb = solve_equal_budget(cts, V)
    print(f"Server utility = {res_eb['u_server']:.4f}")
    print(f"Welfare        = {res_eb['welfare']:.4f}")
