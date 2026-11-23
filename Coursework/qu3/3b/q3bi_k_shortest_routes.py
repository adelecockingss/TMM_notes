# TMM Coursework Q3(b)(i): the k shortest simple routes from O = (0,0) to D = (1,1)

# Run python q3bi_k_shortest_routes.py
#   1. load the Q3 network saved by 3a (N = 200, lune beta = 1.5, seed 1)
#   2. k shortest simple routes with Yen's algorithm (networkx toolbox)
#   3. checks: simple, valid, sorted, distinct, and identical to brute force on a small network
#   4. plots: individual routes for small k, street usage for large k, route lengths / overlap / timing
#   5. saves the k = 20 route list for part (b)(ii)
#
# WHERE THE CODE COMES FROM - every block below is tagged with one of:
#   [TOOLBOX]   networkx.shortest_simple_paths = Yen's algorithm, J. Y. Yen, "Finding the K Shortest
#               Loopless Paths in a Network", Management Science 17(11), 712-716 (1971).
#               The islice(...) wrapper is the k_shortest_paths example from the networkx docs.
#   [NEW]       written for this coursework with AI help (Claude)
# ../q3_setup.py supplies build_network / plot_network (see the tags in that file).

# %% Imports and helpers
# [NEW]
import sys, json, time
from itertools import islice
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib import cm, colors

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))               # so we can import ../q3_setup.py
from q3_setup import build_network, plot_network

FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
DATA = HERE / "data"; DATA.mkdir(exist_ok=True)
NET = HERE.parent / "3a" / "data"


# %% 1. Load the network chosen in 3a
# [NEW] arcs.csv already lists every street in both directions (two-way), so a DiGraph is exact.
def load_network():
    nodes = pd.read_csv(NET / "nodes.csv")
    arcs = pd.read_csv(NET / "arcs.csv")
    
    G = nx.DiGraph()
    for r in nodes.itertuples():
        G.add_node(int(r.node), pos=(r.x, r.y))
    for r in arcs.itertuples():
        G.add_edge(int(r._1), int(r.to), weight=float(r.length))   # r._1 = the "from" column
    O = int(nodes.loc[(nodes.x == 0) & (nodes.y == 0), "node"].iloc[0])
    D = int(nodes.loc[(nodes.x == 1) & (nodes.y == 1), "node"].iloc[0])
    return G, O, D

G, O, D = load_network()
print(f"network: {G.number_of_nodes()} nodes, {G.number_of_edges()} arcs, O = {O}, D = {D}")


# %% 2. k shortest simple routes
# [TOOLBOX] Yen's algorithm via networkx; it is a generator, so islice stops it after k routes.
def k_shortest_routes(G, O, D, k, weight="weight"):
    """The k shortest simple (loop-free) routes from O to D, shortest first.
    Each route is a list of nodes [O, ..., D]."""
    return list(islice(nx.shortest_simple_paths(G, O, D, weight=weight), k))


# [NEW]
def route_length(G, route):
    return sum(G[u][v]["weight"] for u, v in zip(route[:-1], route[1:]))


def route_streets(route):
    """Undirected streets used by a route, as (min, max) node pairs."""
    return {tuple(sorted(e)) for e in zip(route[:-1], route[1:])}


K_MAX = 200
t0 = time.perf_counter()
routes = k_shortest_routes(G, O, D, K_MAX)
print(f"found the {K_MAX} shortest simple routes in {time.perf_counter() - t0:.2f} s")
L = np.array([route_length(G, r) for r in routes])
print(f"route 1: {len(routes[0]) - 1} streets, length {L[0]:.4f};  route {K_MAX}: length {L[-1]:.4f} "
      f"(+{100 * (L[-1] / L[0] - 1):.1f}%)")


# %% 3. Checks
# [NEW]
for r in routes:
    assert r[0] == O and r[-1] == D                          # starts at O, ends at D
    assert len(set(r)) == len(r)                             # simple: no node visited twice
    assert all(G.has_edge(u, v) for u, v in zip(r[:-1], r[1:]))   # every step is a real street
print("check 1: every route runs O -> D along real streets and visits no node twice")

assert np.all(np.diff(L) >= -1e-12)
assert len({tuple(r) for r in routes}) == len(routes)
print("check 2: routes are all different and come out in non-decreasing length order")

assert np.isclose(L[0], nx.dijkstra_path_length(G, O, D, weight="weight"))
print("check 3: route 1 has the same length as Dijkstra's single shortest path")

# check 4: on a small network list EVERY simple O-D route by brute force, sort by length, compare
Gs, Os, Ds = build_network(15, 1.5, rng=3)
Gs = Gs.to_directed()
everything = sorted(nx.all_simple_paths(Gs, Os, Ds), key=lambda r: route_length(Gs, r))
k_small = min(30, len(everything))
yen = k_shortest_routes(Gs, Os, Ds, k_small)
assert np.allclose([route_length(Gs, r) for r in yen], [route_length(Gs, r) for r in everything[:k_small]])
print(f"check 4: small network (17 nodes) has {len(everything)} simple O-D routes in total; "
      f"Yen's first {k_small} match the brute-force {k_small} shortest exactly")


# %% 4a. Plot: individual routes for small k
# [NEW] route 1 is drawn widest and first, later routes thinner on top, so overlapping routes stay visible
def plot_routes(ax, G, O, D, routes, title):
    plot_network(G.to_undirected(), O, D, ax=ax, title=title, width=0.5, ms=2)
    pos = nx.get_node_attributes(G, "pos")
    cols = plt.get_cmap("tab10")
    k = len(routes)
    for j, r in enumerate(routes):
        xy = np.array([pos[n] for n in r])
        ax.plot(xy[:, 0], xy[:, 1], "-", color=cols(j % 10), lw=1 + 2.5 * (k - j) / k,
                solid_capstyle="round", label=f"route {j + 1}: length {route_length(G, r):.4f}")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)

fig, axes = plt.subplots(2, 2, figsize=(11.5, 11.5), layout="constrained")
for ax, k in zip(axes.flat, [1, 2, 3, 5]):
    plot_routes(ax, G, O, D, routes[:k], f"k = {k}")
fig.suptitle("Q3(b)(i) the k shortest simple routes from O = (0,0) to D = (1,1)  "
             "(N = 200, beta = 1.5; route 1 widest)", fontsize=13)
fig.savefig(FIG / "q3bi_routes_small_k.png", dpi=150)


# %% 4b. Plot: street usage for large k (how many of the k routes use each street)
# [NEW]
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), layout="constrained")
Gu = G.to_undirected(); pos = nx.get_node_attributes(G, "pos")
for ax, k in zip(axes, [10, 50, 200]):
    use = {}
    for r in routes[:k]:
        for e in route_streets(r):
            use[e] = use.get(e, 0) + 1
    plot_network(Gu, O, D, ax=ax, width=0.4, ms=1.5,
                 title=f"k = {k}: {len(use)} of {Gu.number_of_edges()} streets used,\n"
                       f"lengths {L[0]:.3f} to {L[k - 1]:.3f} (+{100 * (L[k - 1] / L[0] - 1):.1f}%)")
    norm = colors.Normalize(1, k)
    es = sorted(use, key=use.get)                            # most-used streets drawn last (on top)
    nx.draw_networkx_edges(Gu, pos, edgelist=es, ax=ax, width=[0.8 + 2 * use[e] / k for e in es],
                           edge_color=[use[e] for e in es], edge_cmap=plt.get_cmap("plasma_r"),
                           edge_vmin=1, edge_vmax=k)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap="plasma_r"), ax=ax, shrink=0.7,
                 label=f"number of the {k} routes using the street")
fig.suptitle("Q3(b)(i) larger k: the routes are small detours off a common core", fontsize=13)
fig.savefig(FIG / "q3bi_street_usage_large_k.png", dpi=150)


# %% 4c. Plot: route length vs rank, overlap between routes, run time vs k
# [NEW]
def shared_fraction(G, r1, r2):
    """Fraction of route r1's length that also lies on route r2."""
    s2 = route_streets(r2)
    return sum(G[u][v]["weight"] for u, v in zip(r1[:-1], r1[1:]) if tuple(sorted((u, v))) in s2) \
        / route_length(G, r1)

ks_time = [1, 2, 5, 10, 20, 50, 100, 200, 500]
times = []
for k in ks_time:
    t0 = time.perf_counter(); k_shortest_routes(G, O, D, k); times.append(time.perf_counter() - t0)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
ax = axes[0]
ax.plot(np.arange(1, K_MAX + 1), L, ".-", ms=3)
ax.axhline(np.sqrt(2), color="0.5", ls="--", lw=1, label="straight line sqrt(2)")
ax.set_xlabel("rank j"); ax.set_ylabel("length of j-th shortest route"); ax.grid(alpha=0.3); ax.legend()
ax.set_title("route length vs rank")

ax = axes[1]
k_ov = 10
M = np.array([[shared_fraction(G, routes[i], routes[j]) for j in range(k_ov)] for i in range(k_ov)])
im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1)
ax.set_xticks(range(k_ov), range(1, k_ov + 1)); ax.set_yticks(range(k_ov), range(1, k_ov + 1))
ax.set_xlabel("route j"); ax.set_ylabel("route i")
ax.set_title(f"fraction of route i's length shared with route j (k = {k_ov})")
fig.colorbar(im, ax=ax, shrink=0.85)

ax = axes[2]
ax.loglog(ks_time, times, "o-")
ax.set_xlabel("k"); ax.set_ylabel("run time (s)"); ax.grid(alpha=0.3, which="both")
ax.set_title("Yen's algorithm run time")
fig.suptitle("Q3(b)(i) route lengths, overlap and cost", fontsize=13)
fig.savefig(FIG / "q3bi_lengths_overlap_time.png", dpi=150)

print("\n k | length of k-th route | % above shortest | streets used by first k | time (s)")
for k, t in zip(ks_time, times):
    if k <= K_MAX:
        n_st = len(set().union(*(route_streets(r) for r in routes[:k])))
        print(f"{k:3d} | {L[k - 1]:20.4f} | {100 * (L[k - 1] / L[0] - 1):16.2f} | {n_st:23d} | {t:.3f}")
    else:
        print(f"{k:3d} | {'':20s} | {'':16s} | {'':23s} | {t:.3f}")
print(f"routes 1 and 2 share {100 * M[1, 0]:.0f}% of route 2's length")


# %% 5. Save the first 20 routes for part (b)(ii)
# [NEW]
with open(DATA / "routes_k20.json", "w") as f:
    json.dump({"O": O, "D": D, "routes": routes[:20], "lengths": L[:20].tolist()}, f)
print("saved data/routes_k20.json")
plt.show()
