"""
Numerical experiments for QASIM paper.
Generates Figs 2-8 as PDF (vector) at IEEE column width, plus CSV result tables.
"""

from __future__ import annotations

import time
import os
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from matplotlib import rcParams
from matplotlib.lines import Line2D

from qasim_model import (
    ClientType,
    client_best_response,
    quality_contribution,
    server_utility_per_client,
    optimal_price_for_client,
    solve_stackelberg,
    solve_uniform_pricing,
    solve_quantity_only,
    solve_equal_budget,
    best_response_dynamics,
    make_heterogeneous_clients,
    participation_threshold,
)

# ---------------------------------------------------------------------------
# Matplotlib / Style
# ---------------------------------------------------------------------------
mpl.use("Agg")
plt.rcdefaults()
rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "lines.markersize": 4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
})

COL_W = 3.45      # IEEE single-column width in inches
TWO_COL_W = 7.16  # IEEE double-column (full-text) width

RESULTS = "/Users/xjt/claudeworkspace/paper6/results"
FIGS = "/Users/xjt/claudeworkspace/paper6/figs"
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

# Colour palette (color-blind friendly)
C_QASIM = "#1f77b4"
C_UP = "#d62728"
C_QO = "#2ca02c"
C_EB = "#9467bd"
C_GREY = "#7f7f7f"


# ---------------------------------------------------------------------------
# Fig 2: Client utility surface (1 representative client) + BR
# ---------------------------------------------------------------------------
def fig_client_utility_surface():
    """Visualize one client's utility landscape, mark best response."""
    ct = ClientType(theta=2.0, mu=0.4)
    p_i = 6.0
    xs = np.linspace(0.01, 4.0, 200)
    ys = np.linspace(0.05, 0.95, 200)
    X, Y = np.meshgrid(xs, ys)
    U = p_i * X * Y - 0.5 * ct.theta * X**2 - ct.mu * Y / (1.0 - Y)

    x_br, y_br, u_br = client_best_response(p_i, ct)

    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    levels = np.linspace(U.min(), U.max(), 25)
    cf = ax.contourf(X, Y, U, levels=levels, cmap="viridis")
    cs = ax.contour(X, Y, U, levels=10, colors="k", linewidths=0.4, alpha=0.5)
    cb = fig.colorbar(cf, ax=ax, fraction=0.045, pad=0.025)
    cb.set_label(r"$U_i(x_i,y_i;p_i)$", fontsize=8)
    ax.plot(x_br, y_br, marker="*", color="red", markersize=11,
            markeredgecolor="white", markeredgewidth=0.5, zorder=10,
            label=r"$(x_i^*, y_i^*)$")
    ax.set_xlabel(r"data quantity $x_i$")
    ax.set_ylabel(r"data quality $y_i$")
    ax.set_title(r"Client utility landscape ($\theta_i\!=\!2,\,\mu_i\!=\!0.4,\,p_i\!=\!6$)")
    ax.legend(loc="upper right", framealpha=0.9, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_client_utility.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_client_utility.pdf | BR=({:.3f},{:.3f},U={:.3f})".format(
        x_br, y_br, u_br))


# ---------------------------------------------------------------------------
# Fig 3: Best response curves (y*, q*) vs p_i for 3 client types
# ---------------------------------------------------------------------------
def fig_best_response_curves():
    clients = [
        ("Low-cost",  ClientType(theta=1.0, mu=0.1), "#1f77b4", "-"),
        ("Mid-cost",  ClientType(theta=2.5, mu=0.4), "#ff7f0e", "--"),
        ("High-cost", ClientType(theta=4.5, mu=0.9), "#2ca02c", "-."),
    ]
    ps = np.linspace(0.05, 12.0, 200)
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL_W * 0.55, 2.4))
    for label, ct, color, ls in clients:
        y_arr = []
        q_arr = []
        for p in ps:
            x, y, _ = client_best_response(p, ct)
            y_arr.append(y)
            q_arr.append(x * y)
        thr = participation_threshold(ct.theta, ct.mu)
        axes[0].plot(ps, y_arr, color=color, linestyle=ls, label=label)
        axes[0].axvline(thr, color=color, linestyle=":", alpha=0.4, linewidth=0.8)
        axes[1].plot(ps, q_arr, color=color, linestyle=ls, label=label)
        axes[1].axvline(thr, color=color, linestyle=":", alpha=0.4, linewidth=0.8)
    axes[0].set_xlabel(r"unit price $p_i$")
    axes[0].set_ylabel(r"optimal quality $y_i^\ast(p_i)$")
    axes[0].set_title("(a) Quality response")
    axes[0].set_ylim(-0.05, 1.08)
    axes[0].legend(loc="lower right", fontsize=5.5,
                   framealpha=0.85, handlelength=1.8,
                   handletextpad=0.4, borderpad=0.3, labelspacing=0.2,
                   bbox_to_anchor=(1.0, 0.0))
    axes[1].set_xlabel(r"unit price $p_i$")
    axes[1].set_ylabel(r"contribution $q_i^\ast(p_i)$")
    axes[1].set_title("(b) Quality-weighted contribution")
    axes[1].legend(loc="upper left", fontsize=6.5,
                   framealpha=0.8, handlelength=1.8,
                   handletextpad=0.4, borderpad=0.3, labelspacing=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_best_response.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_best_response.pdf")


# ---------------------------------------------------------------------------
# Fig 4: Server per-client utility vs price (concavity & unique max)
# ---------------------------------------------------------------------------
def fig_server_utility_landscape():
    clients = [
        ("Low-cost",  ClientType(theta=1.0, mu=0.1), "#1f77b4"),
        ("Mid-cost",  ClientType(theta=2.5, mu=0.4), "#ff7f0e"),
        ("High-cost", ClientType(theta=4.5, mu=0.9), "#2ca02c"),
    ]
    V = 20.0
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    for label, ct, color in clients:
        ps = np.linspace(participation_threshold(ct.theta, ct.mu) + 1e-3, 15.0, 400)
        u = np.array([server_utility_per_client(p, ct, V) for p in ps])
        ax.plot(ps, u, color=color, label=label)
        p_star, u_star = optimal_price_for_client(ct, V)
        ax.scatter([p_star], [u_star], color=color, marker="o",
                   s=22, zorder=10, edgecolor="black", linewidth=0.5)
    ax.set_xlabel(r"unit price $p_i$")
    ax.set_ylabel(r"server's per-client utility $U_s^{(i)}(p_i)$")
    ax.set_title(r"Server utility landscape ($V\!=\!20$)")
    ax.axhline(0, color="grey", linewidth=0.4)
    ax.legend(loc="lower left", fontsize=6.5,
              framealpha=0.85, handlelength=1.8,
              handletextpad=0.4, borderpad=0.3, labelspacing=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_server_utility.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_server_utility.pdf")


# ---------------------------------------------------------------------------
# Fig 5: Best-response dynamics convergence
# ---------------------------------------------------------------------------
def fig_convergence():
    V = 20.0
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL_W * 0.7, 2.6))

    # (a) Convergence vs N (fixed damping)
    ax = axes[0]
    Ns = [10, 30, 100]
    p_inits = [0.3, 1.0, 3.0]   # different initial guesses make curves distinguishable
    for N, p0, color, ls in zip(Ns, p_inits,
                                ["#1f77b4", "#ff7f0e", "#2ca02c"],
                                ["-", "--", "-."]):
        cts = make_heterogeneous_clients(N, seed=N + 3)
        _, err, _ = best_response_dynamics(cts, V, T=30, p_init=p0, damping=0.4)
        ax.semilogy(np.arange(len(err)), np.maximum(err, 1e-12),
                    color=color, linestyle=ls, marker='o', markersize=2.5,
                    label=fr"$N\!=\!{N}$, $p^{{(0)}}\!=\!{p0}$")
    ax.set_xlabel("iteration $t$")
    ax.set_ylabel(r"$\|p^{(t)} - p^\ast\|_\infty$")
    ax.set_title("(a) Convergence vs initialization")
    ax.legend(loc="upper right", fontsize=5.5,
              framealpha=0.85, handlelength=1.8,
              handletextpad=0.4, borderpad=0.3, labelspacing=0.25)

    # (b) Effect of damping factor
    ax = axes[1]
    N = 30
    cts = make_heterogeneous_clients(N, seed=33)
    dampings = [0.2, 0.4, 0.7, 1.0]
    cmap = plt.cm.viridis(np.linspace(0.15, 0.85, len(dampings)))
    for d, color in zip(dampings, cmap):
        _, err, _ = best_response_dynamics(cts, V, T=30, p_init=0.5, damping=d)
        ax.semilogy(np.arange(len(err)), np.maximum(err, 1e-12),
                    color=color, marker='s', markersize=2.5,
                    label=fr"$\beta\!=\!{d}$")
    ax.set_xlabel("iteration $t$")
    ax.set_ylabel(r"$\|p^{(t)} - p^\ast\|_\infty$")
    ax.set_title(r"(b) Effect of damping $\beta$ ($N\!=\!30$)")
    ax.legend(fontsize=7, ncol=2, columnspacing=0.8)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_convergence.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_convergence.pdf")


# ---------------------------------------------------------------------------
# Fig 6: Mechanism comparison vs N
# ---------------------------------------------------------------------------
def fig_mechanism_comparison():
    Ns = [5, 10, 20, 40, 60, 80, 100]
    V = 20.0
    rows = []
    for N in Ns:
        cts = make_heterogeneous_clients(N, seed=N + 7)
        r_q = solve_stackelberg(cts, V)
        r_u = solve_uniform_pricing(cts, V)
        r_o = solve_quantity_only(cts, V)
        r_b = solve_equal_budget(cts, V)
        rows.append({
            "N": N,
            "QASIM": r_q["u_server"],
            "Uniform": r_u["u_server"],
            "QtyOnly": r_o["u_server"],
            "EqBudget": r_b["u_server"],
            "QASIM_W": r_q["welfare"],
            "Uniform_W": r_u["welfare"],
            "QtyOnly_W": r_o["welfare"],
            "EqBudget_W": r_b["welfare"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "mechanism_comparison.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL_W * 0.7, 2.6))
    ax = axes[0]
    ax.plot(df["N"], df["QASIM"],   "o-", color=C_QASIM, label="QASIM (ours)")
    ax.plot(df["N"], df["EqBudget"], "s--", color=C_EB,  label="Equal Budget")
    ax.plot(df["N"], df["Uniform"], "^-.", color=C_UP,  label="Uniform Price")
    ax.plot(df["N"], df["QtyOnly"], "d:",  color=C_QO,  label="Quantity-Only")
    ax.set_xlabel("number of clients $N$")
    ax.set_ylabel("server utility $U_s$")
    ax.set_title("(a) Server utility")
    ax.legend(loc="upper left", fontsize=7)

    ax = axes[1]
    ax.plot(df["N"], df["QASIM_W"],   "o-", color=C_QASIM, label="QASIM (ours)")
    ax.plot(df["N"], df["EqBudget_W"], "s--", color=C_EB,  label="Equal Budget")
    ax.plot(df["N"], df["Uniform_W"], "^-.", color=C_UP,  label="Uniform Price")
    ax.plot(df["N"], df["QtyOnly_W"], "d:",  color=C_QO,  label="Quantity-Only")
    ax.set_xlabel("number of clients $N$")
    ax.set_ylabel("social welfare $W$")
    ax.set_title("(b) Social welfare")
    ax.legend(loc="upper left", fontsize=7)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_mechanism_comparison.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_mechanism_comparison.pdf")
    return df


# ---------------------------------------------------------------------------
# Fig 7: Sensitivity heatmap — server utility vs (V, avg cost)
# ---------------------------------------------------------------------------
def fig_sensitivity_heatmap():
    Vs = np.linspace(5.0, 40.0, 15)
    scale_mu = np.linspace(0.1, 1.5, 15)  # multiplier of mu
    N = 20
    cts_base = make_heterogeneous_clients(N, seed=11)
    Z = np.zeros((len(Vs), len(scale_mu)))
    for i, V in enumerate(Vs):
        for j, s in enumerate(scale_mu):
            cts = [ClientType(theta=ct.theta, mu=ct.mu * s) for ct in cts_base]
            r = solve_stackelberg(cts, float(V))
            Z[i, j] = r["u_server"]

    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    im = ax.imshow(
        Z, origin="lower", aspect="auto", cmap="magma",
        extent=[scale_mu.min(), scale_mu.max(), Vs.min(), Vs.max()],
    )
    cs = ax.contour(scale_mu, Vs, Z, colors="white", linewidths=0.5, alpha=0.8, levels=8)
    ax.clabel(cs, inline=True, fontsize=6, fmt="%.0f")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.025)
    cb.set_label(r"server utility $U_s$")
    ax.set_xlabel(r"privacy-cost scale $\eta_\mu$")
    ax.set_ylabel(r"model value $V$")
    ax.set_title(r"QASIM utility surface")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_sensitivity.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_sensitivity.pdf")


# ---------------------------------------------------------------------------
# Fig 8: Welfare composition box plot (per-client surplus)
# ---------------------------------------------------------------------------
def fig_welfare_distribution():
    V = 20.0
    N = 60
    cts = make_heterogeneous_clients(N, seed=2026)
    res = {
        "QASIM": solve_stackelberg(cts, V),
        "Equal Budget": solve_equal_budget(cts, V),
        "Uniform": solve_uniform_pricing(cts, V),
        "Quantity-Only": solve_quantity_only(cts, V),
    }
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL_W * 0.7, 2.6))
    # (a) per-client surplus box
    data = [res[k]["u_clients"] for k in res]
    short_labels = ["QASIM", "EqBudget", "Uniform", "QtyOnly"]
    bp = axes[0].boxplot(
        data, tick_labels=short_labels,
        patch_artist=True, widths=0.55, showfliers=True,
    )
    palette = [C_QASIM, C_EB, C_UP, C_QO]
    for patch, c in zip(bp["boxes"], palette):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    for med in bp["medians"]:
        med.set_color("black"); med.set_linewidth(1.0)
    axes[0].set_ylabel("per-client surplus")
    axes[0].set_title("(a) Client surplus distribution")
    axes[0].tick_params(axis='x', labelsize=7.5, rotation=15)

    # (b) Pareto frontier: server utility vs total client surplus
    # connecting curve for QASIM as V varies (plot first so markers overlay it)
    qasim_curve = []
    for V_loop in np.linspace(5, 35, 12):
        r = solve_stackelberg(cts, float(V_loop))
        qasim_curve.append((r["u_total_client"], r["u_server"]))
    qx, qy = zip(*qasim_curve)
    axes[1].plot(qx, qy, "--", color=C_QASIM, alpha=0.45,
                 linewidth=1.0, label=r"QASIM ($V\!\in\![5,35]$)")
    pts = {}
    for k, r in res.items():
        pts[k] = (r["u_total_client"], r["u_server"])
    markers = {"QASIM": "o", "Equal Budget": "s", "Uniform": "^", "Quantity-Only": "d"}
    for k, (x, y) in pts.items():
        axes[1].scatter(x, y, s=80, color=palette[list(res.keys()).index(k)],
                        marker=markers[k], edgecolor="black", linewidth=0.5,
                        label=f"{k} ($V\\!=\\!20$)", zorder=5)
    axes[1].set_xlabel(r"total client surplus $\sum_i U_i$")
    axes[1].set_ylabel(r"server utility $U_s$")
    axes[1].set_title("(b) Server-vs-client trade-off")
    # Use 2-column legend below or upper-left, depending on data spread
    axes[1].legend(loc="upper left", fontsize=6.2, framealpha=0.85,
                   handletextpad=0.4, borderpad=0.3, labelspacing=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_welfare.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_welfare.pdf")


# ---------------------------------------------------------------------------
# Fig 9: Scalability runtime
# ---------------------------------------------------------------------------
def fig_scalability():
    Ns = [5, 10, 20, 40, 80, 160, 320, 640]
    V = 20.0
    times = {"QASIM": [], "Uniform": [], "EqBudget": [], "QtyOnly": []}
    for N in Ns:
        cts = make_heterogeneous_clients(N, seed=N + 19)
        t0 = time.perf_counter(); solve_stackelberg(cts, V); times["QASIM"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); solve_uniform_pricing(cts, V); times["Uniform"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); solve_equal_budget(cts, V); times["EqBudget"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); solve_quantity_only(cts, V); times["QtyOnly"].append(time.perf_counter() - t0)
    df = pd.DataFrame({"N": Ns, **times})
    df.to_csv(os.path.join(RESULTS, "scalability.csv"), index=False)

    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    ax.loglog(Ns, times["QASIM"],    "o-", color=C_QASIM, label="QASIM (ours)")
    ax.loglog(Ns, times["EqBudget"], "s--", color=C_EB,  label="Equal Budget")
    ax.loglog(Ns, times["Uniform"],  "^-.", color=C_UP,  label="Uniform Price")
    ax.loglog(Ns, times["QtyOnly"],  "d:",  color=C_QO,  label="Quantity-Only")
    # reference O(N) line
    ref = np.array(Ns, float) * times["QASIM"][0] / Ns[0]
    ax.loglog(Ns, ref, ":", color="grey", linewidth=0.8, label=r"$\mathcal{O}(N)$ ref.")
    ax.set_xlabel("number of clients $N$")
    ax.set_ylabel("wall-clock time (s)")
    ax.set_title("Solver scalability")
    ax.legend(loc="upper left", fontsize=5.5,
              framealpha=0.85, handlelength=1.8,
              handletextpad=0.4, borderpad=0.3, labelspacing=0.25,
              ncol=2, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_scalability.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_scalability.pdf")


# ---------------------------------------------------------------------------
# Summary table — mean across 10 seeds
# ---------------------------------------------------------------------------
def summary_table():
    V = 20.0
    Ns = [10, 30, 60, 100]
    rows = []
    for N in Ns:
        accum = {"QASIM": [], "Uniform": [], "QtyOnly": [], "EqBudget": []}
        for seed in range(10):
            cts = make_heterogeneous_clients(N, seed=seed * 13 + 1)
            accum["QASIM"].append(solve_stackelberg(cts, V))
            accum["Uniform"].append(solve_uniform_pricing(cts, V))
            accum["QtyOnly"].append(solve_quantity_only(cts, V))
            accum["EqBudget"].append(solve_equal_budget(cts, V))
        row = {"N": N}
        for k in accum:
            us = np.array([r["u_server"] for r in accum[k]])
            w = np.array([r["welfare"] for r in accum[k]])
            row[f"{k}_Us_mean"] = us.mean()
            row[f"{k}_Us_std"]  = us.std()
            row[f"{k}_W_mean"]  = w.mean()
            row[f"{k}_W_std"]   = w.std()
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "summary_table.csv"), index=False)
    with open(os.path.join(RESULTS, "summary_table.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("Saved summary_table.csv")
    return df


# ---------------------------------------------------------------------------
def fig_robustness():
    """Robustness of QASIM under noisy type estimates.

    For each noise level sigma_eta, perturb the *estimated* (\hat\theta_i,
    \hat\mu_i) and solve QASIM with these estimates; then evaluate the
    *actual* server utility under the true types.
    """
    rng = np.random.default_rng(2026)
    V = 20.0
    N = 50
    cts_true = make_heterogeneous_clients(N, seed=99)
    sigmas = np.linspace(0.0, 0.5, 11)
    n_trials = 20
    rel_loss = np.zeros((len(sigmas), n_trials))
    optimum = solve_stackelberg(cts_true, V)["u_server"]
    for k, sig in enumerate(sigmas):
        for t in range(n_trials):
            cts_hat = [ClientType(
                theta=float(np.clip(ct.theta * (1 + rng.normal(0, sig)),
                                    0.05, 50)),
                mu=float(np.clip(ct.mu * (1 + rng.normal(0, sig)),
                                 0.001, 50))
            ) for ct in cts_true]
            res = solve_stackelberg(cts_hat, V)
            p_hat = res["p"]
            # evaluate under true types
            u_act = 0.0
            for i, ct in enumerate(cts_true):
                u_act += server_utility_per_client(p_hat[i], ct, V)
            rel_loss[k, t] = (optimum - u_act) / optimum

    df = pd.DataFrame({
        "sigma": sigmas,
        "mean_loss": rel_loss.mean(axis=1),
        "std_loss": rel_loss.std(axis=1),
    })
    df.to_csv(os.path.join(RESULTS, "robustness.csv"), index=False)

    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    mean = rel_loss.mean(axis=1) * 100
    std = rel_loss.std(axis=1) * 100
    ax.plot(sigmas, mean, "o-", color=C_QASIM, label="mean relative loss")
    ax.fill_between(sigmas, mean - std, mean + std,
                    color=C_QASIM, alpha=0.2, label=r"$\pm 1\sigma$")
    ax.axhline(0, color="grey", linewidth=0.4)
    ax.set_xlabel(r"type-estimation noise $\sigma_\eta$")
    ax.set_ylabel("relative utility loss (\\%)")
    ax.set_title("Robustness under noisy types ($N\\!=\\!50$)")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_robustness.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_robustness.pdf")


def main():
    t0 = time.time()
    fig_client_utility_surface()
    fig_best_response_curves()
    fig_server_utility_landscape()
    fig_convergence()
    fig_mechanism_comparison()
    fig_sensitivity_heatmap()
    fig_welfare_distribution()
    fig_scalability()
    fig_robustness()
    df = summary_table()
    print("\n=== Summary (averaged over 10 seeds) ===")
    cols_show = ["N", "QASIM_Us_mean", "Uniform_Us_mean",
                 "QtyOnly_Us_mean", "EqBudget_Us_mean"]
    print(df[cols_show].to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print(f"\nTotal time: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
