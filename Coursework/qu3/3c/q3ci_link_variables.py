# TMM Coursework Q3(c)(i): UE and SO using LINK variables (node conservation, no routes needed)
# Run cell-by-cell or: python q3ci_link_variables.py
#
# This is the lecturer's Matlab livescript lab3_assignmentModelling/BigNetworkExperiments.mlx
# converted to Python and made to work on OUR Q3 network (N = 200, lune beta = 1.5, seed 1, two-way
# streets, O = (0,0), D = (1,1)). The sections follow the livescript's sections in the same order.
#
# Notes in the code:
#   ''' TAKEN FROM LAB CODE '''    the line(s) are a direct Python translation of the livescript.
#                                  The original Matlab is shown in a comment next to the Python.
#   ''' ADAPTED FROM LAB CODE '''  based on the livescript, but changed to fit Q3 (reason given)
#   ''' NEW '''                    not in the lab code - written for this coursework with AI help
#
# Maths (Lecture C, "Solving assignment in link variables - summing up"):
#   minimise  a^T x + theta * x^T diag(b) x    subject to   x >= 0  and  B x = s
#   theta = 1/2 -> Beckmann function -> UE;   theta = 1 -> total system cost -> SO

# %% Imports
# ''' NEW '''  (Matlab has these built in; quadprog is the pip package "quadprog", the Python
#              equivalent of Matlab's quadprog - see section 4)
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import quadprog

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
DATA = HERE / "data"; DATA.mkdir(exist_ok=True)
NET = HERE.parent / "3a" / "data"


# %% 1. General setup: the network
# ''' ADAPTED FROM LAB CODE '''
# The livescript builds a 100-node circle-based beta-skeleton with the ProximityGraphs toolbox:
#     L=10; numNode = 100; nodeCoordinates = L*rand(numNode,2); ...
#     cbsg = CircleBetaSkeletonGraph(nodeCoordinates,distanceMatrix,beta);
#     G = graph(A.*distanceMatrix);
# Instead we load the Q3 network that part (a) built and saved (nodes.csv, arcs.csv).
# IMPORTANT CHANGE: Matlab's graph(...) is UNDIRECTED, so G.Edges lists each street ONCE, with one
# orientation. With the lower bound x >= 0 that street can then only carry traffic in that one
# direction. Q3 asks for TWO-WAY streets, so arcs.csv lists every street twice (u->v and v->u).
nodes = pd.read_csv(NET / "nodes.csv")
arcs = pd.read_csv(NET / "arcs.csv")
nodeCoordinates = nodes[["x", "y"]].to_numpy()
numNode = len(nodes)
sNode = arcs["from"].to_numpy()          # start node of each arc (Matlab: G.Edges.EndNodes(:,1))
tNode = arcs["to"].to_numpy()            # end node of each arc   (Matlab: G.Edges.EndNodes(:,2))

# ''' TAKEN FROM LAB CODE '''
numEdge = len(arcs)                      # numEdge = height(G.Edges);
a = arcs["length"].to_numpy()            # a=G.Edges.Weight; % take free flow travel cost to be length of the link.
b = np.ones(numEdge)                     # b=ones(numEdge,1); % set the congestibility of each street to be the same.

# ''' ADAPTED FROM LAB CODE '''
# Matlab: oNode=1; % the bottom LH corner     dNode=100; % the top RH corner
# The livescript sorted its nodes so node 1 was nearest the bottom-left and node 100 the top-right.
# In Q3 the origin and destination are the corner nodes we added, (0,0) and (1,1). Python counts
# from 0, so these are nodes 200 and 201.
oNode = int(nodes.loc[(nodes.x == 0) & (nodes.y == 0), "node"].iloc[0])
dNode = int(nodes.loc[(nodes.x == 1) & (nodes.y == 1), "node"].iloc[0])
print(f"network: {numNode} nodes, {numEdge} arcs (two-way streets), oNode = {oNode}, dNode = {dNode}")


# %% 2. Building the node constraints  B x = s
# ''' TAKEN FROM LAB CODE '''
# "s is rather easy": traffic is conserved at most nodes, generated at rate 1 at O and absorbed at
# rate 1 at D. It is scaled by the demand d later.
s = np.zeros(numNode)                    # s = zeros(numNode,1);
s[oNode] = 1                             # s(oNode)=1;
s[dNode] = -1                            # s(dNode)=-1;

# ''' TAKEN FROM LAB CODE '''
# "B is built up node by node by considering which edges point out (+1) and point in (-1)."
# The livescript does it "ponderously with a loop", and so do we.
B = np.zeros((numNode, numEdge))         # B=zeros(numNode,numEdge);
for i in range(numEdge):                 # for i=1:numEdge
    B[sNode[i], i] = 1                   #     B(sNode(i),listEdge(i))=1;
    B[tNode[i], i] = -1                  #     B(tNode(i),listEdge(i))=-1;
                                         # end


# %% 3. Constructing the objective and the constraints
# ''' TAKEN FROM LAB CODE '''  (kept as small functions so we can re-run for many d and for UE and SO)
def build_constraints(d):
    Aeq = B                              # Aeq=B;     % node conservation matrix
    beq = d * s                          # beq=d*s;   % node conservation vector
    LB = np.zeros(numEdge)               # LB = zeros(numEdge,1); % lower bound of zero for all link flows
    return Aeq, beq, LB                  # A=[]; bvec=[]; UB=[];  (no inequality constraints, no upper bounds)


def build_objective(kind):
    # Matlab: H=diag(b); % ... this is what is needed for the Beckmann functional, because of the way
    #         matlab inserts a factor of 1/2 in front of the quadratic form.
    #         % If we were doing SO, there would need to be a factor of 2 in here.
    #         f=a; % the linear part of the quadratic form
    if kind == "UE":
        H = np.diag(b)                   # 1/2 x^T diag(b) x + a^T x = Beckmann function
    else:
        H = 2 * np.diag(b)               # 1/2 x^T 2diag(b) x + a^T x = system cost   (''' NEW ''': the
                                         # livescript only does UE, and says in a comment what SO needs)
    f = a
    return H, f


# %% 4. quadprog: Matlab's call converted to Python
# ''' NEW '''
# Matlab:  [x,fval,exitflag] = quadprog(H,f,A,bvec,Aeq,beq,LB,UB)
#          minimises 1/2 x^T H x + f^T x  subject to  Aeq x = beq,  x >= LB.
# Python package quadprog:  solve_qp(G, a, C, b, meq)
#          minimises 1/2 x^T G x - a^T x  subject to  C^T x >= b, where the first meq rows are "=".
# So: G = H, a = -f, and C stacks the equality rows (Aeq) on top of the bound rows (identity, x >= LB).
#
# One extra step: quadprog (Goldfarb-Idnani method) needs the equality constraints to be independent.
# The rows of B always add up to zero (every arc leaves one node and enters another), so one row is
# redundant - Matlab's quadprog quietly copes with this, the Python one does not. We drop D's row;
# conservation at D then follows automatically from all the other rows.
def quadprog_matlab(H, f, Aeq, beq, LB, drop_row):
    keep = np.ones(Aeq.shape[0], dtype=bool)
    keep[drop_row] = False
    C = np.vstack([Aeq[keep], np.eye(len(f))]).T
    bvec = np.concatenate([beq[keep], LB])
    x, fval_python, xu, iterations, lagrangian, iact = quadprog.solve_qp(H, -f, C, bvec, meq=int(keep.sum()))
    fval = 0.5 * x @ H @ x + f @ x        # the same "fval" Matlab would return
    return x, fval


def solve_link(d, kind):
    Aeq, beq, LB = build_constraints(d)
    H, f = build_objective(kind)
    x, fval = quadprog_matlab(H, f, Aeq, beq, LB, drop_row=dNode)
    x = np.clip(x, 0, None)              # remove round-off like -1e-18
    return x, fval


# %% 5. Run it once, like the livescript (d = 0.001)
# ''' TAKEN FROM LAB CODE '''
d = 0.001                                # d=0.001; % set the demand - no idea if this is a good value
x, fval = solve_link(d, "UE")            # [x,fval,exitflag]=quadprog(H,f,A,bvec,Aeq,beq,LB,UB);

# ''' ADAPTED FROM LAB CODE '''
# Matlab: "fval contains the minimum value of the Beckmann functional - note this is not the system
#          cost, rather that is   a'*x + x'*H*x"
# That formula uses H = diag(b), which is only right for the UE run. For SO, H = 2 diag(b), so to be
# safe we always write the system cost with diag(b) directly:  sum over arcs of x (a + b x).
def system_cost(x):
    return a @ x + x @ (b * x)

print(f"\nlivescript example, d = {d}: Beckmann (fval) = {fval:.6g}, system cost = {system_cost(x):.6g}, "
      f"{(x > 1e-9 * d).sum()} of {numEdge} arcs used")
print("'Hey presto - x contains the UE link flows. Notice there are some unused links.'")


# %% 6. Checks that the answer is right
# ''' NEW '''
def check_conservation(x, d):
    # every node: flow out - flow in = s * d  (and no negative flows)
    assert np.all(x >= 0)
    assert np.allclose(B @ x, d * s, atol=1e-10 * max(d, 1))


def check_one_direction(x, d):
    # with positive costs, a street should never carry traffic both ways at once
    flow_by_arc = {}
    for i in range(numEdge):
        flow_by_arc[(sNode[i], tNode[i])] = x[i]
    for i in range(numEdge):
        there = x[i]
        back = flow_by_arc[(tNode[i], sNode[i])]
        assert min(there, back) <= 1e-9 * d, "a street is used in both directions"


def check_wardrop_links(x, d, kind, tol=1e-8):
    # Lab 3 Q10(d) idea: give every arc its actual cost at the solution, c = a + b x (UE), or its
    # marginal cost a + 2 b x (SO), and find the cheapest cost pi[v] from O to every node (Dijkstra).
    # Wardrop in link variables: every USED arc lies on a cheapest path, i.e. pi[u] + c_uv = pi[v];
    # every arc satisfies pi[u] + c_uv >= pi[v] (automatic for shortest-path distances).
    if kind == "UE":
        c = a + b * x
    else:
        c = a + 2 * b * x
    W = csr_matrix((c, (sNode, tNode)), shape=(numNode, numNode))
    pi = dijkstra(W, indices=oNode)
    slack = pi[sNode] + c - pi[tNode]
    used = x > 1e-9 * d
    assert np.all(slack >= -tol * pi[dNode])
    assert np.all(slack[used] <= tol * pi[dNode]), f"{kind}: a used arc is not on a cheapest path"
    return pi[dNode]                     # the common cost of every used route (UE) / marginal cost (SO)


for kind in ["UE", "SO"]:
    for d_test in [0.0001, 0.001, 0.01, 0.1, 1, 10]:
        x_test, _ = solve_link(d_test, kind)
        check_conservation(x_test, d_test)
        check_one_direction(x_test, d_test)
        check_wardrop_links(x_test, d_test, kind)
print("\ncheck 1: B x = d s at every node and x >= 0 (traffic conserved)")
print("check 2: no street carries traffic in both directions")
print("check 3: every used arc is on a cheapest O-D path under the solution costs (Wardrop, UE)"
      " / marginal costs (SO)")

# check 4: an independent solver - the exact path-based gradient projection solver from my Lab 3
# answers (lab3_assignmentModelling/answers/assign_utils.py) gives the same link flows
sys.path.insert(0, str(HERE.parents[2] / "lab3_assignmentModelling" / "answers"))
from assign_utils import gradient_projection
for kind in ["UE", "SO"]:
    for d_test in [0.001, 0.1]:
        x_qp, _ = solve_link(d_test, kind)
        x_gp, routes_gp, y_gp = gradient_projection(numNode, np.c_[sNode, tNode], a, b, oNode, dNode,
                                                    d_test, kind, tol=1e-11, max_iter=5000)
        assert np.allclose(x_qp, x_gp, atol=1e-7 * d_test), f"{kind} d={d_test}: solvers disagree"
print("check 4: quadprog's link flows match an independent path-based solver (gradient projection)")


# %% 7. Demand scan (same demands as part (b)(ii)) - saved for the comparison in (c)(ii)
# ''' NEW '''
demands = np.logspace(-4, 1, 61)
rows = []
X = {"UE": np.zeros((len(demands), numEdge)), "SO": np.zeros((len(demands), numEdge))}
for i, d in enumerate(demands):
    row = {"d": d}
    for kind in ["UE", "SO"]:
        x, fval = solve_link(d, kind)
        X[kind][i] = x
        row[f"TC_{kind}"] = system_cost(x)
        row[f"arcs_used_{kind}"] = int((x > 1e-9 * d).sum())
        used_streets = set()
        for e in np.flatnonzero(x > 1e-9 * d):
            used_streets.add(tuple(sorted((sNode[e], tNode[e]))))
        row[f"streets_used_{kind}"] = len(used_streets)
    rows.append(row)
results = pd.DataFrame(rows)
results["PoA"] = results.TC_UE / results.TC_SO
assert np.all(results.PoA >= 1 - 1e-9)
results.to_csv(DATA / "link_results.csv", index=False)
np.savez_compressed(DATA / "link_flows.npz", demands=demands, x_UE=X["UE"], x_SO=X["SO"])
print("check 5: PoA >= 1 at every demand")

show = results[results.d.isin([demands[np.argmin(abs(demands - v))] for v in [0.001, 0.01, 0.1, 1, 10]])]
print("\nlink-variable UE and SO (all routes allowed):")
print(show.assign(avg_UE=show.TC_UE / show.d, avg_SO=show.TC_SO / show.d)
      [["d", "streets_used_UE", "streets_used_SO", "avg_UE", "avg_SO", "PoA"]]
      .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


# %% 8. Plot: where the traffic goes (UE top row, SO bottom row) at three demands
# ''' ADAPTED FROM LAB CODE '''  the livescript plots the network with
#     plot(G,'XData',nodeCoordinates(:,1),'YData',nodeCoordinates(:,2))
# Here the streets are also coloured by how much traffic uses them (flow both ways added together).
Gplot = nx.Graph()
pos = {}
for v in range(numNode):
    pos[v] = tuple(nodeCoordinates[v])
for i in range(numEdge):
    Gplot.add_edge(int(sNode[i]), int(tNode[i]))

map_d = [demands[np.argmin(abs(demands - v))] for v in [0.001, 0.01, 1]]
fig, axes = plt.subplots(2, 3, figsize=(15, 10.5), layout="constrained")
for row, kind in enumerate(["UE", "SO"]):
    for col, d in enumerate(map_d):
        ax = axes[row, col]
        i = int(np.where(demands == d)[0][0])
        x = X[kind][i]
        street_flow = {}
        for e in range(numEdge):
            st = tuple(sorted((int(sNode[e]), int(tNode[e]))))
            street_flow[st] = street_flow.get(st, 0) + x[e]
        busy = [st for st in street_flow if street_flow[st] > 1e-9 * d]
        busy.sort(key=street_flow.get)                       # busiest streets drawn last (on top)
        shares = [street_flow[st] / d for st in busy]
        nx.draw_networkx_edges(Gplot, pos, ax=ax, width=0.4, edge_color="0.75")
        nx.draw_networkx_edges(Gplot, pos, edgelist=busy, ax=ax, width=[0.8 + 2.5 * sh for sh in shares],
                               edge_color=shares, edge_cmap=plt.get_cmap("plasma_r"), edge_vmin=0, edge_vmax=1)
        ax.plot(*pos[oNode], "o", color="tab:green", ms=8, zorder=5)
        ax.plot(*pos[dNode], "o", color="tab:red", ms=8, zorder=5)
        r = results.iloc[i]
        ax.set_title(f"{kind}, d = {d:.3g}: {int(r[f'streets_used_{kind}'])} streets used\n"
                     f"average cost {r[f'TC_{kind}'] / d:.4f}", fontsize=10)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
sm = plt.cm.ScalarMappable(cmap="plasma_r", norm=plt.Normalize(0, 1))
fig.colorbar(sm, ax=axes, shrink=0.6, label="street flow / d (share of all traffic using the street)")
fig.suptitle("Q3(c)(i) link-variable assignment (all routes allowed): top UE, bottom SO", fontsize=13)
fig.savefig(FIG / "q3ci_flow_maps.png", dpi=150)


# %% 9. Plot: system cost, PoA and streets used against demand
# ''' NEW '''
def plain_number(value, position):
    # tick label for a log axis: 0.0001, 0.001, ..., 10 instead of 10^-4, ..., 10^1
    return np.format_float_positional(value, trim="-")


fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")
axes[0].plot(results.d, results.TC_UE / results.d, "-", lw=2, label="UE")
axes[0].plot(results.d, results.TC_SO / results.d, "--", lw=2, label="SO")
axes[0].set_yscale("log"); axes[0].set_ylabel("average cost per vehicle (system cost / d)")
axes[0].set_title("average cost")
axes[1].plot(results.d, results.PoA, lw=2, color="tab:purple")
axes[1].set_ylabel("Price of Anarchy = TC_UE / TC_SO"); axes[1].set_title("Price of Anarchy")
axes[2].plot(results.d, results.streets_used_UE, "-", lw=2, label="UE")
axes[2].plot(results.d, results.streets_used_SO, "--", lw=2, label="SO")
axes[2].axhline(len(Gplot.edges), color="0.5", ls=":", label=f"all {len(Gplot.edges)} streets")
axes[2].set_ylabel("number of streets carrying traffic"); axes[2].set_title("streets used")
for ax in axes:
    ax.set_xscale("log"); ax.set_xlabel("total demand d"); ax.grid(alpha=0.3, which="both")
    ax.xaxis.set_major_formatter(FuncFormatter(plain_number))
axes[0].legend(); axes[2].legend()
axes[0].set_yticks([2, 5, 10, 20, 50])
axes[0].yaxis.set_major_formatter(FuncFormatter(plain_number))
fig.suptitle("Q3(c)(i) link-variable UE and SO as demand grows", fontsize=13)
fig.savefig(FIG / "q3ci_cost_poa_streets.png", dpi=150)
plt.show()
