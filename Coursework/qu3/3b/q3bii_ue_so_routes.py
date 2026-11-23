# TMM Coursework Q3(b)(ii): User Equilibrium (UE) and System Optimum (SO) using ROUTE variables
# Run cell-by-cell or: python q3bii_ue_so_routes.py
#
# The plan:
#   1. load the network (from 3a) and the 20 shortest routes (from 3b(i))
#   2. build the link-route incidence matrix A, so that link flows are x = A y
#   3. write the UE problem (minimise Beckmann) and the SO problem (minimise total cost)
#   4. solve them with scipy's optimiser for k = 1..5 routes and a range of demands d
#   5. check the answers really are UE / SO, using a second independent method
#   6. plots and a results table
#
# WHERE THE CODE COMES FROM - every block is tagged:
#   [TOOLBOX]  scipy.optimize.minimize with method "SLSQP" (a standard constrained optimiser)
#   [LAB 3]    the maths (Beckmann function, system cost, x = A y, Wardrop check, complementarity
#              method) follows the Lab 3 sheet Q1, Q9 and networkExampleLecture2021.m
#   [NEW]      written for this coursework with AI help (Claude)

# %% Imports
# [NEW]
import json
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
DATA = HERE / "data"; DATA.mkdir(exist_ok=True)
NET = HERE.parent / "3a" / "data"


# %% 1. Load the network and the routes
# [NEW]
# arcs.csv has one row per one-way arc: from, to, length. Each street is in there twice (both ways).
nodes = pd.read_csv(NET / "nodes.csv")
arcs = pd.read_csv(NET / "arcs.csv")
arc_from = arcs["from"].to_numpy()
arc_to = arcs["to"].to_numpy()
a = arcs["length"].to_numpy()          # free-flow cost of each arc = its length (as the question says)
b = np.ones(len(a))                    # congestion parameter b = 1 on every arc (as the question says)
n_arcs = len(a)

# a dictionary so we can look up "which arc number goes from u to v?"
arc_number = {}
for e in range(n_arcs):
    arc_number[(arc_from[e], arc_to[e])] = e

with open(HERE / "data" / "routes_k20.json") as f:
    saved = json.load(f)
all_routes = saved["routes"]           # each route is a list of nodes from O to D, shortest first
O, D = saved["O"], saved["D"]
print(f"{n_arcs} arcs, {len(all_routes)} saved routes, O = {O}, D = {D}")


# %% 2. The link-route incidence matrix A
# [LAB 3] A[e, r] = 1 if route r uses arc e, otherwise 0. Then the flow on every arc is x = A @ y,
# where y[r] is the number of vehicles on route r.
def incidence_matrix(routes):
    A = np.zeros((n_arcs, len(routes)))
    for r, route in enumerate(routes):
        for i in range(len(route) - 1):
            e = arc_number[(route[i], route[i + 1])]
            A[e, r] = 1
    return A


# %% 3. Costs, the Beckmann function and the total system cost
# [LAB 3]
# cost of using arc e when it carries x_e vehicles:  c_e = a_e + b_e * x_e
# cost of a route = add up the costs of its arcs:     C = A^T c
# UE: minimise the Beckmann function   sum_e ( a_e x_e + b_e x_e^2 / 2 )
# SO: minimise the total system cost   sum_e   x_e c_e = sum_e ( a_e x_e + b_e x_e^2 )
# both subject to: y >= 0 and sum(y) = d.
def link_costs(x):
    return a + b * x

def route_costs(A, y):
    x = A @ y
    return A.T @ link_costs(x)

def marginal_route_costs(A, y):
    # SO version: each arc's cost replaced by its MARGINAL cost d(x c)/dx = a + 2 b x
    x = A @ y
    return A.T @ (a + 2 * b * x)

def beckmann(A, y):
    x = A @ y
    return np.sum(a * x + 0.5 * b * x**2)

def system_cost(A, y):
    x = A @ y
    return np.sum(x * link_costs(x))


# %% 4. Solve with scipy
# [TOOLBOX] scipy's SLSQP handles "y >= 0" (bounds) and "sum(y) = d" (an equality constraint).
# To keep the numbers a sensible size for every d, I solve for the SHARES p = y / d (which add up
# to 1) and divide the objective by d. This does not change where the minimum is.
# scipy passes the extra inputs A, d, kind to these functions through "args=(A, d, kind)".
def objective(p, A, d, kind):
    y = d * p
    if kind == "UE":
        return beckmann(A, y) / d
    return system_cost(A, y) / d


def gradient(p, A, d, kind):
    # derivative of the objective with respect to p: the route costs (UE) or the
    # marginal route costs (SO). This makes the optimiser faster and more accurate.
    y = d * p
    if kind == "UE":
        return route_costs(A, y)
    return marginal_route_costs(A, y)


def shares_minus_1(p):
    # the equality constraint: this must equal 0, i.e. the shares add up to 1
    return np.sum(p) - 1


def shares_minus_1_gradient(p):
    return np.ones(len(p))


def solve(A, d, kind):
    """kind = "UE" (minimise Beckmann) or "SO" (minimise system cost). Returns route flows y."""
    k = A.shape[1]
    shares_add_to_1 = {"type": "eq", "fun": shares_minus_1, "jac": shares_minus_1_gradient}
    start = np.ones(k) / k                         # start with the traffic split equally
    result = minimize(objective, start, args=(A, d, kind), jac=gradient, method="SLSQP",
                      bounds=[(0, 1)] * k, constraints=[shares_add_to_1],
                      options={"ftol": 1e-15, "maxiter": 1000})
    assert result.success, result.message
    p = np.clip(result.x, 0, None)                 # tidy up tiny negative round-off like -1e-17
    p = p / p.sum()
    return d * p


# %% 5a. Check 1: is the answer really a UE / SO? (Wardrop's conditions)
# [LAB 3] UE: every USED route has the same cost, and no unused route is cheaper.
#         SO: the same, but with marginal route costs.
# For these problems (convex, linear constraints) these conditions are enough to prove the answer
# is the true minimum, so passing this check means the optimiser has not stopped too early.
def check_wardrop(A, y, d, kind, tol=1e-7):
    if kind == "UE":
        C = route_costs(A, y)
    else:
        C = marginal_route_costs(A, y)
    used = y > 1e-9 * d
    cheapest = C.min()
    assert np.all(C[used] - cheapest <= tol * cheapest), f"{kind}: used routes have different costs"
    assert np.all(C[~used] >= cheapest - tol * cheapest), f"{kind}: an unused route is cheaper"
    return used


# %% 5b. Check 2: solve the same problem a completely different way (complementarity method)
# [LAB 3] This is the Lab 3 Q1 "by hand" method done by computer: guess which routes are used,
# make their costs equal, solve the equations, and keep the guess that makes sense
# (no negative flows, unused routes no cheaper). With k routes there are 2^k - 1 guesses.
# Route cost vector:  C = alpha + theta * P y   with  alpha = A^T a,  P = A^T diag(b) A,
# theta = 1 for UE and theta = 2 for SO (marginal costs).
def solve_by_complementarity(A, d, kind):
    k = A.shape[1]
    theta = 1 if kind == "UE" else 2
    alpha = A.T @ a
    P = A.T @ (b[:, None] * A)
    best_y, best_value = None, np.inf
    for size in range(1, k + 1):
        for used in combinations(range(k), size):
            used = list(used)
            # unknowns: the flows on the used routes, and their common cost "lam"
            #   theta * P[used,used] y_used - lam = -alpha[used]     (all used costs equal lam)
            #   sum(y_used) = d
            M = np.zeros((size + 1, size + 1))
            rhs = np.zeros(size + 1)
            M[:size, :size] = theta * P[np.ix_(used, used)]
            M[:size, size] = -1
            M[size, :size] = 1
            rhs[:size] = -alpha[used]
            rhs[size] = d
            solution = np.linalg.solve(M, rhs)
            y = np.zeros(k)
            y[used] = solution[:size]
            lam = solution[size]
            costs = alpha + theta * P @ y
            makes_sense = np.all(y >= -1e-12) and np.all(costs >= lam - 1e-10)
            if makes_sense:
                value = beckmann(A, y) if kind == "UE" else system_cost(A, y)
                if value < best_value:
                    best_y, best_value = y, value
    return best_y


# %% 6. Run: k = 1..5 routes, demand d scanned on a log scale
# [NEW]
# Why this range of d: typical arcs are ~0.06 long and a route has ~22 arcs, so the congestion
# term b*x starts to matter when the flow is around 0.001-0.01, and dominates by d ~ 1.
ks = [1, 2, 3, 4, 5]
demands = np.logspace(-4, 1, 61)               # 0.0001 ... 10
rows = []
flows = {}                                     # flows[(k, kind)] = array (len(demands), k)
for k in ks:
    A = incidence_matrix(all_routes[:k])
    assert np.linalg.matrix_rank(A) == k       # independent routes -> the route flows are unique
    for kind in ["UE", "SO"]:
        flows[(k, kind)] = np.zeros((len(demands), k))
    for i, d in enumerate(demands):
        y_ue = solve(A, d, "UE")
        y_so = solve(A, d, "SO")
        used_ue = check_wardrop(A, y_ue, d, "UE")
        used_so = check_wardrop(A, y_so, d, "SO")
        assert np.allclose(y_ue, solve_by_complementarity(A, d, "UE"), atol=1e-7 * d)
        assert np.allclose(y_so, solve_by_complementarity(A, d, "SO"), atol=1e-7 * d)
        assert abs(y_ue.sum() - d) < 1e-12 * max(d, 1) and abs(y_so.sum() - d) < 1e-12 * max(d, 1)
        flows[(k, "UE")][i] = y_ue
        flows[(k, "SO")][i] = y_so
        rows.append({"k": k, "d": d,
                     "TC_UE": system_cost(A, y_ue), "TC_SO": system_cost(A, y_so),
                     "routes_used_UE": int(used_ue.sum()), "routes_used_SO": int(used_so.sum()),
                     "streets_used_UE": int((A @ y_ue > 1e-9 * d).sum()),
                     "streets_used_SO": int((A @ y_so > 1e-9 * d).sum())})
results = pd.DataFrame(rows)
results["PoA"] = results["TC_UE"] / results["TC_SO"]
print("check 1: every UE has equal costs on used routes and no cheaper unused route (Wardrop);"
      " every SO the same with marginal costs")
print("check 2: scipy's answer matches the complementarity method for every k and d")
print("check 3: every assignment puts exactly d vehicles on the routes")

# check 4: SO can never be worse than UE, so the Price of Anarchy is at least 1
assert np.all(results["PoA"] >= 1 - 1e-9)
# check 5: k = 1 has only one route, so UE = SO = everyone on route 1
assert np.allclose(results.loc[results.k == 1, "PoA"], 1)
# check 6: giving the "planner" more routes can never make the SO worse
for d in demands:
    tc = results.loc[results.d == d].sort_values("k")["TC_SO"].to_numpy()
    assert np.all(np.diff(tc) <= 1e-12 * tc[:-1])
print("check 4-6: PoA >= 1 everywhere, k = 1 gives UE = SO, and SO cost never rises when k grows")

# Braess-type effect: does adding a route ever make the UE (selfish) cost go UP?
braess = []
for d in demands:
    tc = results.loc[results.d == d].sort_values("k")["TC_UE"].to_numpy()
    for j in range(1, len(tc)):
        if tc[j] > tc[j - 1] * (1 + 1e-9):          # 1e-9: ignore round-off from the optimiser
            braess.append((d, ks[j - 1], ks[j], tc[j] / tc[j - 1] - 1))
print(f"adding a route made the UE cost go UP in {len(braess)} of {len(demands) * (len(ks) - 1)} cases"
      + (f"; worst: d = {max(braess, key=lambda t: t[3])[0]:.4g}, k {max(braess, key=lambda t: t[3])[1]}"
         f" -> {max(braess, key=lambda t: t[3])[2]}, +{100 * max(braess, key=lambda t: t[3])[3]:.3f}%"
         if braess else ""))
results.to_csv(DATA / "route_results.csv", index=False)


# %% 7. Results table at a few demands
# [NEW]
show_d = [demands[np.argmin(abs(demands - v))] for v in [0.001, 0.01, 0.1, 1, 10]]
table = results[results.d.isin(show_d)].copy()
table["avg cost UE"] = table.TC_UE / table.d
table["avg cost SO"] = table.TC_SO / table.d
print("\naverage cost per vehicle = system cost / d")
print(table[["d", "k", "routes_used_UE", "routes_used_SO", "avg cost UE", "avg cost SO", "PoA"]]
      .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


# %% 8a. Plot: route flows and route costs, one figure for each k = 2..5
# [NEW]
colours = plt.get_cmap("tab10")


def plain_number(value, position):
    # tick label for a log axis: 0.0001, 0.001, ..., 10 instead of 10^-4, 10^-3, ..., 10^1
    return np.format_float_positional(value, trim="-")


def plain_numbers(axis):
    axis.set_major_formatter(FuncFormatter(plain_number))


def plot_route_flows(k):
    """Top row: share of traffic on each route. Bottom row: each route's cost minus the cheapest
    (UE: actual route cost, SO: marginal route cost) - used routes sit on 0 (Wardrop)."""
    A = incidence_matrix(all_routes[:k])
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained", sharex=True)
    for col, kind in enumerate(["UE", "SO"]):
        Y = flows[(k, kind)]
        ax = axes[0, col]
        for r in range(k):
            ax.plot(demands, Y[:, r] / demands, color=colours(r), lw=2, label=f"route {r + 1}")
        ax.set_xscale("log"); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3)
        ax.set_ylabel("share of demand y_r / d"); ax.set_title(f"{kind}: how the traffic is split")
        ax.legend(fontsize=9)

        ax = axes[1, col]
        for r in range(k):
            excess = []
            for i in range(len(demands)):
                if kind == "UE":
                    C = route_costs(A, Y[i])
                else:
                    C = marginal_route_costs(A, Y[i])
                excess.append(C[r] - C.min())
            ax.plot(demands, excess, color=colours(r), lw=2, label=f"route {r + 1}")
        ax.set_xscale("log"); ax.grid(alpha=0.3); ax.set_xlabel("total demand d")
        if kind == "UE":
            ax.set_ylabel("route cost minus the cheapest")
        else:
            ax.set_ylabel("marginal route cost minus the cheapest")
        ax.set_title(f"{kind}: used routes sit on 0 (all equal), unused routes are above 0")
    for ax in axes.flat:
        plain_numbers(ax.xaxis)
    fig.suptitle(f"Q3(b)(ii) route-variable assignment with k = {k} routes", fontsize=13)
    fig.savefig(FIG / f"q3bii_route_flows_k{k}.png", dpi=150)
    plt.close(fig)


for k in [2, 3, 4, 5]:
    plot_route_flows(k)


# %% 8b. Plot: average cost, Price of Anarchy and number of routes used, for each k
# [NEW]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")
for k in ks:
    sub = results[results.k == k]
    axes[0].plot(sub.d, sub.TC_UE / sub.d, "-", color=colours(k - 1), lw=2, label=f"k = {k} UE")
    axes[0].plot(sub.d, sub.TC_SO / sub.d, "--", color=colours(k - 1), lw=1.5, label=f"k = {k} SO")
    if k > 1:
        axes[1].plot(sub.d, sub.PoA, color=colours(k - 1), lw=2, label=f"k = {k}")
    axes[2].step(sub.d, sub.routes_used_UE, where="post", color=colours(k - 1), lw=2, label=f"k = {k} UE")
    axes[2].step(sub.d, sub.routes_used_SO, where="post", color=colours(k - 1), lw=1.2, ls="--")
axes[0].set_xscale("log"); axes[0].set_yscale("log")
axes[0].set_ylabel("average cost per vehicle (system cost / d)")
axes[0].set_title("average cost (solid UE, dashed SO)")
axes[0].legend(fontsize=7, ncol=2)
axes[1].set_xscale("log"); axes[1].set_ylabel("Price of Anarchy = TC_UE / TC_SO")
axes[1].set_title("Price of Anarchy"); axes[1].legend(fontsize=9)
axes[2].set_xscale("log"); axes[2].set_ylabel("number of routes used")
axes[2].set_title("routes used (solid UE, dashed SO)"); axes[2].legend(fontsize=9)
for ax in axes:
    ax.set_xlabel("total demand d"); ax.grid(alpha=0.3, which="both")
    plain_numbers(ax.xaxis)
plain_numbers(axes[0].yaxis)                         # the average-cost axis is log-scale too
fig.suptitle("Q3(b)(ii) route-variable UE and SO for k = 1..5", fontsize=13)
fig.savefig(FIG / "q3bii_cost_poa_routes.png", dpi=150)


# %% 8c. Plot: maps of the street flows at three demands, one figure for each k = 2..5
# [NEW] the flow on a street = flow in one direction + flow in the other direction
G = nx.Graph()
pos = {int(r.node): (r.x, r.y) for r in nodes.itertuples()}
for e in range(n_arcs):
    G.add_edge(int(arc_from[e]), int(arc_to[e]))

map_d = [demands[np.argmin(abs(demands - v))] for v in [0.001, 0.01, 1]]


def plot_flow_maps(k):
    A = incidence_matrix(all_routes[:k])
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.5), layout="constrained")
    for row, kind in enumerate(["UE", "SO"]):
        for col, d in enumerate(map_d):
            ax = axes[row, col]
            i = int(np.where(demands == d)[0][0])
            y = flows[(k, kind)][i]
            x = A @ y
            street_flow = {}
            for e in range(n_arcs):
                s = tuple(sorted((int(arc_from[e]), int(arc_to[e]))))
                street_flow[s] = street_flow.get(s, 0) + x[e]
            nx.draw_networkx_edges(G, pos, ax=ax, width=0.4, edge_color="0.75")
            busy = [s for s in street_flow if street_flow[s] > 1e-9 * d]
            busy.sort(key=street_flow.get)                 # busiest streets drawn last (on top)
            shares = [street_flow[s] / d for s in busy]
            nx.draw_networkx_edges(G, pos, edgelist=busy, ax=ax, width=[0.8 + 2.5 * s for s in shares],
                                   edge_color=shares, edge_cmap=plt.get_cmap("plasma_r"),
                                   edge_vmin=0, edge_vmax=1)
            ax.plot(*pos[O], "o", color="tab:green", ms=8, zorder=5)
            ax.plot(*pos[D], "o", color="tab:red", ms=8, zorder=5)
            split = ", ".join(f"{v / d:.2f}" for v in y)
            ax.set_title(f"{kind}, d = {d:.3g}\nshares on routes 1-{k}: {split}", fontsize=10)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    sm = plt.cm.ScalarMappable(cmap="plasma_r", norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=axes, shrink=0.6, label="street flow / d (share of all traffic using the street)")
    fig.suptitle(f"Q3(b)(ii) where the traffic goes, k = {k} routes (top UE, bottom SO)", fontsize=13)
    fig.savefig(FIG / f"q3bii_flow_maps_k{k}.png", dpi=150)
    plt.close(fig)


for k in [2, 3, 4, 5]:
    plot_flow_maps(k)


# %% 8d. Plot: SO "unfairness" (Lecture 01: "Although the System Optimal assignment achieves lower
# system costs ... it is unfair")
# [NEW] Under UE every used route costs the same. Under SO it is the MARGINAL costs that are equal,
# so the ACTUAL costs that drivers pay can differ from route to route. For each k and d we measure:
#   spread   = (dearest used SO route - cheapest used SO route) / cheapest, in %
#   change   = (actual cost of SO route r) / (the common UE cost) - 1, in %   (> 0: worse off than UE)
#   losers   = share of all drivers whose SO route costs MORE than they would pay at UE
spread = {}
losers = {}
change_k5 = np.full((len(demands), 5), np.nan)       # nan where the route is unused under SO
for k in [2, 3, 4, 5]:
    A = incidence_matrix(all_routes[:k])
    spread[k] = np.zeros(len(demands))
    losers[k] = np.zeros(len(demands))
    for i, d in enumerate(demands):
        y_ue = flows[(k, "UE")][i]
        y_so = flows[(k, "SO")][i]
        used_ue = y_ue > 1e-9 * d
        used_so = y_so > 1e-9 * d
        ue_cost = route_costs(A, y_ue)[used_ue].min()     # every used UE route costs this (Wardrop)
        so_costs = route_costs(A, y_so)                    # what SO drivers actually pay
        spread[k][i] = 100 * (so_costs[used_so].max() / so_costs[used_so].min() - 1)
        worse = used_so & (so_costs > ue_cost * (1 + 1e-9))
        losers[k][i] = y_so[worse].sum() / d
        if k == 5:
            change_k5[i, used_so] = 100 * (so_costs[used_so] / ue_cost - 1)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.9), layout="constrained")
ax = axes[0]
for r in range(5):
    ax.plot(demands, change_k5[:, r], color=colours(r), lw=2, label=f"route {r + 1}")
ax.axhline(0, color="k", lw=1)
ax.set_xscale("log"); ax.grid(alpha=0.3)
ax.set_ylabel("SO cost on route / UE cost - 1  (%)")
ax.set_title("k = 5: above 0 = SO drivers on this route\npay MORE than everyone pays at UE")
ax.legend(fontsize=9)

ax = axes[1]
for k in [2, 3, 4, 5]:
    ax.plot(demands, spread[k], color=colours(k - 1), lw=2, label=f"k = {k}")
ax.axhline(0, color="k", lw=1, ls=":", label="UE (always 0)")
ax.set_xscale("log"); ax.grid(alpha=0.3)
ax.set_ylabel("spread of actual costs on used SO routes (%)")
ax.set_title("dearest used SO route vs cheapest")
ax.legend(fontsize=9)

ax = axes[2]
for k in [2, 3, 4, 5]:
    ax.plot(demands, 100 * losers[k], color=colours(k - 1), lw=2, label=f"k = {k}")
ax.set_xscale("log"); ax.grid(alpha=0.3); ax.set_ylim(-2, 102)
ax.set_ylabel("drivers worse off under SO than UE (%)")
ax.set_title("share of drivers who lose out under SO")
ax.legend(fontsize=9)
for ax in axes:
    ax.set_xlabel("total demand d")
    plain_numbers(ax.xaxis)
fig.suptitle("Q3(b)(ii) SO is cheaper in total but unfair: equal MARGINAL costs, unequal actual costs",
             fontsize=13)
fig.savefig(FIG / "q3bii_so_unfairness.png", dpi=150)

i_max = int(np.argmax(spread[5]))
print(f"\nSO unfairness, k = 5: largest cost spread {spread[5][i_max]:.2f}% at d = {demands[i_max]:.3g}; "
      f"at that d {100 * losers[5][i_max]:.0f}% of drivers pay more than at UE")
for k in [2, 3, 4, 5]:
    print(f"  k = {k}: max spread {spread[k].max():.2f}%, max share of losers {100 * losers[k].max():.0f}%")
plt.show()
