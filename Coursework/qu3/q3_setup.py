# TMM Coursework Q3: basic set-up
# N nodes uniformly random in (0,1) x (0,1), plus corner nodes (0,0) = origin and (1,1) = destination,
# joined by a beta-skeleton of two-way streets (lune-based: beta = 1 Gabriel ... beta = 2 RNG).
# Run cell-by-cell or: python q3_setup.py
#
# WHERE THE CODE COMES FROM - every block below is tagged with one of:
#   [LAB 2]     copied UNCHANGED from my Lab 2 script lab2_NetworkModelling/qu3.py
#   [LAB 2 mod] copied from lab2_NetworkModelling/qu3.py with the changes listed in the tag
#   [NEW]       written for this coursework with AI help (Claude)
# [MLX] notes point to the matching step in the lecturer's Blackboard attachment
# BuildBetaSkeletonsExample.mlx (Matlab + File Exchange ProximityGraphs toolbox), which the Lab 2
# Python code replaces. Beta convention: standard lune beta (1 = Gabriel, 2 = RNG),
# NOT the toolbox's [-1, 1] convention (where 0 = Gabriel).

# %% Imports
# [LAB 2 mod] same imports as qu3.py, minus pdist/squareform (only needed for the brute-force checks,
# which live in 3a/) and minus "from qu1 import ..." (Lab 2 Q3(a) flow code, not needed here).
# [NEW] Path, used to make the figures/ folder.
from pathlib import Path
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay

FIG = Path(__file__).resolve().parent / "figures"; FIG.mkdir(exist_ok=True)   # [NEW]


# %% Node placement
# [LAB 2] unchanged.  [MLX] = "nodeCoordinates = L*rand(numNode,2);" with L = side.
def random_nodes(N, side=1.0, rng=None):
    """Option (i): N nodes uniformly at random in a side x side square."""
    rng = np.random.default_rng(rng)
    return rng.uniform(0, side, size=(N, 2))


# [NEW] the coursework set-up: add the two corner nodes after the N random ones.
def make_nodes(N, rng=None):
    """N uniform random nodes in the unit square, then O = (0,0) and D = (1,1).
    Returns (pts, O, D): pts is (N+2, 2); O = N and D = N+1 are the node indices."""
    pts = np.vstack([random_nodes(N, side=1.0, rng=rng), [0.0, 0.0], [1.0, 1.0]])
    return pts, N, N + 1


# %% Candidate edges and the forbidden-region test
# [LAB 2] all three functions below are unchanged from qu3.py.
# [MLX] together they replace "cbsg = CircleBetaSkeletonGraph(nodeCoordinates,distanceMatrix,beta);"
#       and "A = cell2mat(cbsg);" (edge 'weight' = length plays the role of A.*distanceMatrix).
def delaunay_edges(pts):
    """Unique undirected Delaunay edges as an (E, 2) int array with i < j."""
    s = Delaunay(pts).simplices                     # (M, 3) triangles
    e = np.vstack([s[:, [0, 1]], s[:, [1, 2]], s[:, [0, 2]]])
    e.sort(axis=1)                                  # (j, i) -> (i, j)
    return np.unique(e, axis=0)                     # each shared side appears twice


def blocked(pts, i, j, beta, kind="lune"):
    """True if any point other than i, j lies strictly inside the forbidden region of (i, j)."""
    p, q = pts[i], pts[j]
    d = np.linalg.norm(q - p)
    R = beta * d / 2                                # radius of both discs
    if kind == "lune":
        # intersection of two discs centred ON the line pq
        c1 = (1 - beta / 2) * p + (beta / 2) * q
        c2 = (beta / 2) * p + (1 - beta / 2) * q
        inside = (np.linalg.norm(pts - c1, axis=1) < R) & (np.linalg.norm(pts - c2, axis=1) < R)
    elif kind == "circle":
        # union of two discs through p and q, centred on the perpendicular bisector
        m = (p + q) / 2
        n_hat = np.array([-(q - p)[1], (q - p)[0]]) / d
        h = (d / 2) * np.sqrt(beta**2 - 1)
        inside = (np.linalg.norm(pts - (m + h * n_hat), axis=1) < R) | \
                 (np.linalg.norm(pts - (m - h * n_hat), axis=1) < R)
    else:
        raise ValueError("kind must be 'lune' or 'circle'")
    inside[[i, j]] = False                          # p, q sit on the boundary; never self-block
    return inside.any()


def beta_skeleton(pts, beta, kind="lune"):
    """beta >= 1 skeleton as nx.Graph: integer nodes with 'pos', edges with 'weight' = length."""
    if beta < 1:
        raise ValueError("beta < 1 skeletons are not subgraphs of Delaunay - need all pairs")
    G = nx.Graph()
    for k, xy in enumerate(pts):
        G.add_node(k, pos=tuple(xy))
    for i, j in delaunay_edges(pts):
        if not blocked(pts, i, j, beta, kind):
            G.add_edge(int(i), int(j), weight=float(np.linalg.norm(pts[i] - pts[j])))
    return G


# %% Two-way streets and the full set-up
# [NEW] [MLX] the lecturer notes the toolbox's adjacency matrix is symmetric ("all streets two-way",
# checked with sum(sum(A-A'))). For assignment we need that as directed arcs: with flows x >= 0 a
# single arc can only carry traffic one way.
def two_way(G):
    """Each undirected street (u, v) -> two arcs u->v and v->u with the same 'weight' (length)."""
    return G.to_directed()


# [NEW]
def build_network(N, beta, rng=None):
    """The full Q3 set-up: returns (G, O, D) with G the undirected lune skeleton."""
    pts, O, D = make_nodes(N, rng)
    G = beta_skeleton(pts, beta)
    # RNG (lune beta = 2) contains the minimum spanning tree, so every 1 <= beta <= 2 skeleton is connected
    assert nx.is_connected(G), "skeleton should be connected for beta <= 2"
    return G, O, D


# %% Plotting
# [NEW], using the same drawing call as the picture loop in qu3.py (draw_networkx_edges with 'pos').
# [MLX] = "plot(G,'XData',nodeCoordinates(:,1),'YData',nodeCoordinates(:,2))", "axis equal".
def plot_network(G, O, D, ax=None, title=None, width=0.7, ms=3):
    ax = ax or plt.gca()
    pos = nx.get_node_attributes(G, "pos")
    nx.draw_networkx_edges(G, pos, ax=ax, width=width, edge_color="0.35")
    xy = np.array([pos[k] for k in G.nodes if k not in (O, D)])
    ax.plot(xy[:, 0], xy[:, 1], ".", color="0.2", ms=ms)
    ax.plot(*pos[O], "o", color="tab:green", ms=8, zorder=5, label="origin (0,0)")       # zorder: on top of routes
    ax.plot(*pos[D], "o", color="tab:red", ms=8, zorder=5, label="destination (1,1)")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03); ax.set_aspect("equal")
    ax.tick_params(left=True, bottom=True, labelleft=True, labelbottom=True)   # networkx hides these
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(title or f"{G.number_of_nodes()} nodes, {G.number_of_edges()} streets")
    return ax


# %% Run: build one network and check it
# [NEW]
if __name__ == "__main__":
    N, beta, seed = 100, 1.5, 1
    G, O, D = build_network(N, beta, rng=seed)
    A = two_way(G)
    pos = nx.get_node_attributes(G, "pos")

    print(f"N = {N} random + 2 corners = {G.number_of_nodes()} nodes, beta = {beta}")
    print(f"{G.number_of_edges()} two-way streets -> {A.number_of_edges()} directed arcs")
    print(f"total street length = {G.size(weight='weight'):.3f}")
    print(f"O = node {O} at {pos[O]}, degree {G.degree[O]};  D = node {D} at {pos[D]}, degree {G.degree[D]}")
    L = nx.shortest_path_length(G, O, D, weight="weight")
    print(f"shortest O->D route length = {L:.4f}  (straight line sqrt(2) = {np.sqrt(2):.4f}, ratio {L / np.sqrt(2):.3f})")

    plot_network(G, O, D, title=f"Q3 set-up: N = {N}, lune beta = {beta}, {G.number_of_edges()} streets")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "q3_setup.png", dpi=150)
    plt.show()
