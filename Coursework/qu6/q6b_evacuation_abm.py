# TMM Coursework Q6(b): event-driven, agent-based evacuation simulation on the network from Q6(a)
# Run: python q6b_evacuation_abm.py   (runs the validation tests and one example evacuation)
# Import: from q6b_evacuation_abm import load_network, Params, make_agents, EvacSim
#
# MODEL = my adaptation of HyDEFS (Klamroth, Lang, Seyfried & Stiglmayr 2020, "Network simulation for
# pedestrian flows with HyDEFS", Collective Dynamics 5, A24, doi:10.17815/CD.2020.24).
#
#   KEPT from HyDEFS (paper Fig. 1):
#     * a network G = (V, E); people enter at source nodes and leave at sink (exit) nodes
#     * event-driven dynamics: an event = "something arrives at a node at time t"; all known events
#       sit in a priority queue ordered by time and are processed earliest-first (heapq here)
#     * every edge keeps a load (number of people on it); a person entering an edge gets a speed
#       v = f_e(rho) from the CURRENT density rho = load / size of the edge, and the arrival event at
#       the far node is scheduled at t + len(e) / v (the speed is frozen on entry, as in HyDEFS)
#     * the paper's simple 2-door scenario is reproduced as a validation test (section V2 below)
#   CHANGED:
#     * "groups" of q persons (fractional) -> individual AGENTS (q = 1) with their own attributes:
#       free walking speed, pre-movement time, start position in the room, route choice
#     * route split by fixed edge probabilities prob(e) -> route choice by each agent
#       ('shortest', 'familiar' = head for the main entrance with prob p, 'quickest' = queue-aware,
#       re-evaluated at every junction)
#     * HyDEFS models a door as a 1 m edge with velocity f3(1, c, 2c); here a door is a NODE with a
#       FIFO server of capacity c = Fs * effective width (SFPE), which gives exact flow limits and
#       visible queues. Both are compared against the analytical answer in test V1.
#     * density = persons per m^2 of edge AREA (length x width) and f_e = Weidmann (1993) fundamental
#       diagram (the course's FD), times 0.71 on stairs (SFPE descent speed)
#   ADDED:
#     * pre-movement time (PD 7974-6 lognormal), correlated within a room
#     * finite storage on edges (max 4 persons/m^2): a full corridor blocks the door/queue behind it
#       (spill-back), which HyDEFS does not have
#
# WHY heapq AND NOT MESA: Mesa 2.2 advances all agents in fixed time steps (schedulers call step()).
# HyDEFS is continuous-time and event-driven: nothing is computed between events. A plain heapq
# priority queue is exactly the paper's "event point schedule", so it is the more faithful choice
# (and ~100x cheaper for Monte Carlo). Agents are still explicit objects with their own state.
#
# WHERE THE CODE COMES FROM:  [PAPER] HyDEFS algorithm (Fig. 1 of the paper);  [LAB 4] Weidmann FD,
# door flows;  [NEW] written for this coursework with AI help (Claude).

# %% Imports
import heapq
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIG = HERE / "figures"
PX_PER_M = 7.55                       # from q6a_network.py (1:500 at A3, 96 dpi scan)


# %% Parameters  [NEW] (sources in comments)
@dataclass
class Params:
    # free walking speed, Weidmann (1993): mean 1.34 m/s, sd 0.26 m/s (truncated)
    v0_mean: float = 1.34
    v0_sd: float = 0.26
    v0_min: float = 0.5
    v0_max: float = 2.0
    # Weidmann FD: v(rho) = v0 [1 - exp(-gamma (1/rho - 1/rho_max))]
    gamma: float = 1.913
    rho_max: float = 5.4
    rho_store: float = 4.0            # [NEW] max persons per m^2 an edge can hold (spill-back)
    stair_factor: float = 0.95 / 1.34 # SFPE: max unimpeded speed on a 7/11 stair 0.95 m/s (along slope)
    aisle_factor: float = 1.2         # GUESS: detour round desks/seat rows, room walk = 1.2 x straight line
    # specific flows (persons / s / m effective width), SFPE Handbook 5th ed. (Gwynne & Rosenbaum 2016)
    fs_door: float = 1.32
    fs_stair: float = 1.01
    door_flow_scale: float = 1.0      # sensitivity multiplier on all door / exit capacities
    # pre-movement (s): lognormal fitted to 1st and 99th percentiles (PD 7974-6:2019 style)
    pre_p1: float = 30.0
    pre_p99: float = 120.0
    pre_room_corr: float = 0.5        # [NEW] share of log-variance common to everyone in a room
    occupancy: str = "central"        # 'central' or 'upper' (q6a estimates)
    route: str = "shortest"           # 'shortest' | 'familiar' | 'quickest'
    p_familiar: float = 0.5           # prob. of heading for the main entrance under 'familiar'
    main_exit: str = "U_X_MAIN"
    blocked: tuple = ()               # exits (or doors) unavailable, e.g. ('F_X_W16',)
    reroute_gain: float = 0.9         # 'quickest': switch exit if new cost < 0.9 x current cost


BOUND = {"door": 0.15, "exit": 0.15, "stair": 0.15}


def node_capacity(G, n, P):
    """Flow limit (persons/s) of a node, or None = no limit. [NEW]"""
    a = G.nodes[n]
    if a.get("cap_override") is not None:
        return a["cap_override"]
    k = a["kind"]
    if k in ("door", "exit"):
        return P.fs_door * P.door_flow_scale * max(a["width_m"] - 2 * BOUND[k], 0.3)
    if k == "stair" and str(n).endswith("_T"):          # stair HEAD controls flow onto the stair
        return P.fs_stair * max(a["width_m"] - 2 * BOUND["stair"], 0.3)
    return None


# %% Network loading  [NEW]
def load_network(data_dir=DATA):
    nodes = pd.read_csv(Path(data_dir) / "nodes.csv")
    edges = pd.read_csv(Path(data_dir) / "edges.csv")
    G = nx.Graph()
    for _, r in nodes.iterrows():
        G.add_node(r["id"], **{k: v for k, v in r.items() if not (isinstance(v, float) and np.isnan(v))})
    for _, r in edges.iterrows():
        G.add_edge(r["u"], r["v"], **{k: v for k, v in r.items() if not (isinstance(v, float) and np.isnan(v))})
    return G


# %% Agents  [NEW]
@dataclass
class Agent:
    id: int
    room: str
    t_pre: float                       # time (after the alarm) at which the agent starts moving
    v0: float                          # free walking speed (m/s)
    xy: tuple = (0.0, 0.0)             # spawn point in pixels (for the seat -> door walk)
    route: list = field(default_factory=list)
    i: int = 0                         # index of the node the agent is at / heading to in route
    t_exit: float = np.nan
    exit: str = ""
    t_free: float = 0.0                # time it would take on an empty network
    forced: bool = False               # route fixed (no re-routing)


def make_agents(G, P, rng):
    """One agent per occupant of every room (start) node. [NEW]"""
    mu = 0.5 * (np.log(P.pre_p1) + np.log(P.pre_p99))
    sig = (np.log(P.pre_p99) - np.log(P.pre_p1)) / (2 * 2.3263)
    agents = []
    for n, a in G.nodes(data=True):
        if a["kind"] != "room":
            continue
        N = int(a["occ_central"] if P.occupancy == "central" else a["occ_upper"])
        z_room = rng.standard_normal()
        for _ in range(N):
            z = np.sqrt(P.pre_room_corr) * z_room + np.sqrt(1 - P.pre_room_corr) * rng.standard_normal()
            v0 = np.clip(rng.normal(P.v0_mean, P.v0_sd), P.v0_min, P.v0_max)
            xy = (rng.uniform(a["bx0"], a["bx1"]), rng.uniform(a["by0"], a["by1"]))
            agents.append(Agent(len(agents), n, float(np.exp(mu + sig * z)), float(v0), xy))
    return agents


# %% Router: shortest-path trees to every exit, on the network WITHOUT room nodes  [NEW]
class Router:
    def __init__(self, G, P):
        self.G, self.P = G, P
        blocked = set(P.blocked)
        self.exits = [n for n, a in G.nodes(data=True) if a["kind"] == "exit" and n not in blocked]
        Gt = G.subgraph([n for n, a in G.nodes(data=True) if a["kind"] != "room" and n not in blocked])
        self.dist, self.path = {}, {}
        for x in self.exits:
            d, p = nx.single_source_dijkstra(Gt, x, weight="length_m")
            self.dist[x], self.path[x] = d, p             # path[x][n] runs x -> ... -> n

    def route_from(self, n, x):
        return self.path[x][n][::-1]                      # n -> ... -> x

    def room_len(self, ag, d):
        a = self.G.nodes[d]
        return max(self.P.aisle_factor * np.hypot(ag.xy[0] - a["x_px"], ag.xy[1] - a["y_px"]) / PX_PER_M, 0.5)

    def queue_cost(self, sim, nodes):
        return sum(len(sim.queue[k]) / sim.cap[k] for k in nodes if sim.cap.get(k))

    def initial_route(self, ag, sim, rng):
        """Choose a door of the agent's room and an exit. [NEW]"""
        best = (np.inf, None, None)
        target = None
        if self.P.route == "familiar" and self.P.main_exit in self.exits and rng.random() < self.P.p_familiar:
            target = self.P.main_exit
        for d in self.G.neighbors(ag.room):
            if d in self.P.blocked:
                continue
            for x in ([target] if target else self.exits):
                if d not in self.dist[x]:
                    continue
                c = self.room_len(ag, d) + self.dist[x][d]
                if self.P.route == "quickest":
                    c = c / ag.v0 + self.queue_cost(sim, self.route_from(d, x))
                if c < best[0]:
                    best = (c, d, x)
        _, d, x = best
        return [ag.room] + self.route_from(d, x)

    def maybe_reroute(self, ag, sim, n):
        """'quickest' only: at a junction, re-pick the exit if a clearly quicker one exists. [NEW]"""
        cur_x = ag.route[-1]

        def cost(x):
            return self.dist[x][n] / ag.v0 + self.queue_cost(sim, self.route_from(n, x)[1:])
        if n not in self.dist[cur_x]:
            return
        c_now = cost(cur_x)
        c_best, x_best = min((cost(x), x) for x in self.exits if n in self.dist[x])
        if x_best != cur_x and c_best < self.P.reroute_gain * c_now:
            ag.route = ag.route[:ag.i] + self.route_from(n, x_best)


# %% ======================  THE EVENT-DRIVEN SIMULATION (main code for the answer)  ======================
class EvacSim:
    """Event-driven agent-based evacuation on a network (adapted HyDEFS). [PAPER] + [NEW]

    Event types (all in ONE priority queue ordered by time, as in HyDEFS Fig. 1):
      START  (t, agent)   agent's pre-movement ends; it leaves its seat for the chosen room door
      ARRIVE (t, agent)   agent reaches the next node of its route (leaves the edge it was on)
      SERVE  (t, node)    the flow-limited node (door / exit / stair head) lets its first queued agent through
      ENTER  (t, agent)   a blocked agent retries to enter a full edge (spill-back)
    """

    def __init__(self, G, agents, P, rng, router=None):
        self.G, self.A, self.P, self.rng = G, agents, P, rng
        self.R = router or Router(G, P)
        self.cap = {n: node_capacity(G, n, P) for n in G}            # persons / s (None = unlimited)
        self.queue = {n: deque() for n in G}                          # FIFO queue at each node
        self.free_at = {n: 0.0 for n in G}                            # when the node server is free again
        self.serve_pending = {n: False for n in G}
        self.blocked = {n: False for n in G}                          # server waiting for space downstream
        self.load = {e: 0 for e in self._ekeys()}                     # persons on each edge (HyDEFS load(e))
        self.wait = {e: deque() for e in self._ekeys()}               # who waits to enter a full edge
        self.ev, self.seq = [], 0
        # statistics
        self.qlog = {n: [(0.0, 0)] for n in G if self.cap[n]}         # queue length over time
        self.ecount = {e: 0 for e in self._ekeys()}                   # how many people used each edge
        self.epeak = {e: 0.0 for e in self._ekeys()}                  # peak density on each edge
        self.n_events = 0

    def _ekeys(self):
        return [tuple(sorted(e)) for e in self.G.edges]

    def push(self, t, kind, obj):
        self.seq += 1
        heapq.heappush(self.ev, (t, self.seq, kind, obj))

    # ---- speed on an edge: HyDEFS f_e(rho) with the Weidmann fundamental diagram ----
    def speed(self, ag, e, rho):
        d = self.G.edges[e]
        model = d.get("speed_model", "weidmann")
        if model == "const":                                         # HyDEFS f1 with vmax = vmin
            return d["v_const"]
        if model == "f3":                                            # HyDEFS f3(vmax, rho1, rho2)
            r = self.load[e] / d["length_m"]                        # 1-D density, as in the paper
            vmax, r1, r2 = d["f3"]
            return vmax if r <= r1 else vmax / (1 + (r - r1) / (r2 - r1))
        if d["kind"] == "room":                                      # inside a room: free walking
            return ag.v0
        g = 1.0 if rho <= 0 else 1 - np.exp(-self.P.gamma * (1 / rho - 1 / self.P.rho_max))
        g = max(g, 0.05)                                             # never fully stopped
        f = self.P.stair_factor if d["kind"] == "stair" else 1.0
        return ag.v0 * f * g

    def storage(self, e):
        d = self.G.edges[e]
        if d["kind"] == "room" or "width_m" not in d:
            return np.inf
        return max(self.P.rho_store * d["length_m"] * d["width_m"], 2)

    # ---- try to put an agent onto the next edge of its route ----
    def try_enter(self, t, ag):
        u, v = ag.route[ag.i], ag.route[ag.i + 1]
        e = tuple(sorted((u, v)))
        if self.load[e] + 1 > self.storage(e):                       # edge full -> wait (spill-back)
            self.wait[e].append(("agent", ag))
            return False
        self.load[e] += 1                                            # HyDEFS: increase load(e_out)
        d = self.G.edges[e]
        L = self.R.room_len(ag, v) if d["kind"] == "room" else d["length_m"]
        rho = self.load[e] / (d["length_m"] * d["width_m"]) if "width_m" in d else 0.0
        vel = self.speed(ag, e, rho)                                 # v_out = f_e(rho(e_out))
        f = self.P.stair_factor if d["kind"] == "stair" else 1.0
        ag.t_free += L / (ag.v0 * f) if d.get("speed_model", "weidmann") == "weidmann" else L / vel
        self.ecount[e] += 1
        self.epeak[e] = max(self.epeak[e], rho)
        ag.i += 1
        self.push(t + L / vel, "ARRIVE", ag)                         # t_next = t + len(e)/v
        return True

    # ---- an edge lost a person: let the first waiting agent / blocked door in ----
    def release(self, t, e):
        free = self.storage(e) - self.load[e]                        # free places on the edge
        while self.wait[e] and free >= 1:
            kind, obj = self.wait[e].popleft()
            free -= 1
            if kind == "agent":
                self.push(t, "ENTER", obj)
            else:                                                    # a door server was blocked
                self.blocked[obj] = False
                if not self.serve_pending[obj]:
                    self.serve_pending[obj] = True
                    self.push(max(t, self.free_at[obj]), "SERVE", obj)

    def log_q(self, t, n):
        self.qlog[n].append((t, len(self.queue[n])))

    # ---- MAIN LOOP ----
    def run(self, t_max=3600.0):
        for ag in self.A:                                            # initial events: pre-movement ends
            self.push(ag.t_pre, "START", ag)
        while self.ev:
            t, _, kind, obj = heapq.heappop(self.ev)                 # earliest event first
            self.n_events += 1
            if t > t_max:
                break

            if kind == "START":                                      # choose route, walk seat -> door
                ag = obj
                if not ag.route:
                    ag.route = self.R.initial_route(ag, self, self.rng)
                self.try_enter(t, ag)

            elif kind == "ENTER":                                    # retry after being blocked
                if not self.try_enter(t, obj):
                    self.wait[tuple(sorted(obj.route[obj.i:obj.i + 2]))].rotate(1)   # keep its place

            elif kind == "ARRIVE":                                   # agent reaches node n
                ag = obj
                n = ag.route[ag.i]
                e_in = tuple(sorted((ag.route[ag.i - 1], n)))
                self.load[e_in] -= 1                                 # HyDEFS: reduce load(e_in)
                self.release(t, e_in)
                if self.P.route == "quickest" and not ag.forced and self.G.nodes[n]["kind"] == "junction":
                    self.R.maybe_reroute(ag, self, n)                # route decision at a junction
                if self.cap[n] is None:                              # junction: no flow limit
                    if n == ag.route[-1]:                            # unlimited sink
                        ag.t_exit, ag.exit = t, n
                    else:
                        self.try_enter(t, ag)
                else:                                                # door / exit / stair head: join queue
                    self.queue[n].append(ag)
                    self.log_q(t, n)
                    if not self.serve_pending[n] and not self.blocked[n]:
                        self.serve_pending[n] = True
                        self.push(max(t, self.free_at[n]), "SERVE", n)

            elif kind == "SERVE":                                    # flow-limited node passes one agent
                n = obj
                self.serve_pending[n] = False
                if not self.queue[n]:
                    continue
                ag = self.queue[n][0]
                if n == ag.route[-1]:                                # final exit: agent is safe
                    self.queue[n].popleft()
                    ag.t_exit, ag.exit = t, n
                else:
                    e = tuple(sorted((n, ag.route[ag.i + 1])))
                    if self.load[e] + 1 > self.storage(e):           # downstream full: door blocked
                        self.wait[e].append(("node", n))
                        self.blocked[n] = True
                        continue
                    self.queue[n].popleft()
                    self.try_enter(t, ag)
                self.free_at[n] = t + 1.0 / self.cap[n]              # headway 1/c between passages
                self.log_q(t, n)
                if self.queue[n]:
                    self.serve_pending[n] = True
                    self.push(self.free_at[n], "SERVE", n)
        return self.results()

    def results(self):
        df = pd.DataFrame(dict(id=[a.id for a in self.A], room=[a.room for a in self.A],
                               floor=[self.G.nodes[a.room]["floor"] for a in self.A],
                               t_pre=[a.t_pre for a in self.A], v0=[a.v0 for a in self.A],
                               t_exit=[a.t_exit for a in self.A], exit=[a.exit for a in self.A],
                               t_free=[a.t_free for a in self.A]))
        df["t_move"] = df.t_exit - df.t_pre
        df["delay"] = df.t_move - df.t_free
        return df
# %% ================================  end of main simulation code  ==================================


def simulate(G, P, seed, extra_agents=None):
    """Convenience: build agents, run once, return (agent table, sim). [NEW]"""
    rng = np.random.default_rng(seed)
    agents = make_agents(G, P, rng)
    if extra_agents:
        agents += extra_agents(len(agents), rng)
    sim = EvacSim(G, agents, P, rng)
    df = sim.run()
    if df.t_exit.isna().any():
        raise RuntimeError(f"seed {seed}: {df.t_exit.isna().sum()} agents never got out (deadlock?)")
    return df, sim


# %% Validation tests  [NEW]
def test_one_room_one_door(N=100, L=10.0, w=1.0, door_model="server"):
    """V1: N people start together L metres from a door of clear width w.
    Analytic: first passes at L/v, then one every 1/c seconds -> T_last = L/v + (N-1)/c."""
    P = Params(pre_room_corr=0.0)
    c = P.fs_door * (w - 0.3)
    G = nx.Graph()
    G.add_node("ROOM", kind="room", floor="T", x_px=0, y_px=0)
    G.add_node("A", kind="junction", floor="T", x_px=L * PX_PER_M, y_px=0)
    if door_model == "server":
        G.add_node("DOOR", kind="exit", floor="T", x_px=L * PX_PER_M, y_px=0, width_m=w)
        G.add_edge("ROOM", "A", kind="room", length_m=L)
        G.add_edge("A", "DOOR", kind="landing", length_m=0.01, width_m=5.0, speed_model="const", v_const=1e3)
        route = ["ROOM", "A", "DOOR"]
    else:                                     # HyDEFS: door = 1 m edge with f3(1, c, 2c), unlimited sink
        G.add_node("OUT", kind="exit", floor="T", x_px=L * PX_PER_M + 1, y_px=0, cap_override=None, width_m=99)
        G.add_edge("ROOM", "A", kind="room", length_m=L)
        G.add_edge("A", "OUT", kind="door", length_m=1.0, speed_model="f3", f3=(1.0, c, 2 * c))
        route = ["ROOM", "A", "OUT"]
    agents = [Agent(i, "ROOM", 0.0, 1.34, (0, 0), list(route), forced=True) for i in range(N)]
    sim = EvacSim(G, agents, P, np.random.default_rng(0), router=_DummyRouter(L))
    if door_model != "server":
        sim.cap["OUT"] = None
    df = sim.run()
    return np.sort(df.t_exit.values), L / 1.34 + (N - 1) / c, c


class _DummyRouter:
    """Router stand-in for hand-built test networks (routes are fixed). [NEW]"""
    def __init__(self, L=1.0):
        self.L = L

    def room_len(self, ag, d):
        return self.L


def test_hydefs_two_doors(p1, c2, N=100, T=10.0, c1=1.0):
    """V2: the 'simple scenario' of Klamroth et al. (2020, Sec. 3, Fig. 3): N persons arrive at node 1
    over [0, T]; door 1 via 10 m + 1 m + 10 m, door 2 via 20 m + 1 m + 20 m, speed 1 m/s, door
    capacities c1, c2. A share p1 goes to door 1. Returns (t_max, t_avg)."""
    P = Params()
    G = nx.Graph()
    for n in "123456":
        G.add_node(n, kind="junction", floor="T", x_px=0, y_px=0)
    G.nodes["1"]["kind"] = "room"
    G.add_node("D1", kind="door", floor="T", cap_override=c1, x_px=0, y_px=0)
    G.add_node("D2", kind="door", floor="T", cap_override=c2, x_px=0, y_px=0)
    G.nodes["6"]["cap_override"] = None
    spec = [("1", "2", 10), ("2", "D1", 0.5), ("D1", "4", 0.5), ("4", "6", 10),
            ("1", "3", 20), ("3", "D2", 0.5), ("D2", "5", 0.5), ("5", "6", 20)]
    for u, v, L in spec:
        G.add_edge(u, v, kind="corridor", length_m=L, speed_model="const", v_const=1.0)
    G.edges["1", "2"]["kind"] = G.edges["1", "3"]["kind"] = "room"
    agents = []
    for i in range(N):                       # deterministic interleaving = continuous split p1 : 1 - p1
        via1 = np.floor((i + 1) * p1) > np.floor(i * p1)
        r = ["1", "2", "D1", "4", "6"] if via1 else ["1", "3", "D2", "5", "6"]
        agents.append(Agent(i, "1", i * T / N, 1.0, (0, 0), r, forced=True))
    sim = EvacSim(G, agents, P, np.random.default_rng(0), router=_DummyRouter())
    sim.cap["6"] = None
    sim.R.room_len = lambda ag, d: 10.0 if d == "2" else 20.0
    df = sim.run()
    return df.t_exit.max(), df.t_exit.mean()


def hydefs_analytic(p1, c2, N=100, T=10.0, c1=1.0, len1=21.0, len2=41.0):
    """Klamroth et al. (2020) eq. (1)-(2): continuous model."""
    tmax = max(len1 + p1 * N / c1, len1 + T, len2 + (1 - p1) * N / c2, len2 + T)
    tavg = (p1 * (len1 + T / 2 * max(p1 / c1 * N / T, 1))
            + (1 - p1) * (len2 + T / 2 * max((1 - p1) / c2 * N / T, 1)))
    return tmax, tavg


# %% Main: validation figure + one example evacuation
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)

    # ---- V1: one room, one door ----
    t_srv, T_an, c = test_one_room_one_door(door_model="server")
    t_f3, _, _ = test_one_room_one_door(door_model="f3")
    print(f"V1 one room/one door: analytic last exit {T_an:.1f} s, FIFO-door model {t_srv[-1]:.1f} s, "
          f"HyDEFS f3-edge door {t_f3[-1]:.1f} s (c = {c:.3f} p/s)")
    assert abs(t_srv[-1] - T_an) < 0.05, "FIFO door must reproduce the analytic answer exactly"

    # ---- V2: reproduce HyDEFS Fig. 4 (simple scenario) ----
    p1s = np.linspace(0, 1, 41)
    res = {c2: np.array([test_hydefs_two_doors(p, c2) for p in p1s]) for c2 in (1.0, 3.0)}
    ana = {c2: np.array([hydefs_analytic(p, c2) for p in p1s]) for c2 in (1.0, 3.0)}
    for c2 in (1.0, 3.0):
        k = np.argmin(res[c2][:, 0])
        print(f"V2 HyDEFS scenario c2={c2:.0f}: simulated optimum p1={p1s[k]:.3f}, t_max={res[c2][k, 0]:.1f} s "
              f"(paper analytic: p1*={'0.6' if c2 == 1 else '0.4'}, t_max={'81' if c2 == 1 else '61'} s)")

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    n = np.arange(1, len(t_srv) + 1)
    axs[0].step(t_srv, n, where="post", color="#2a78d6", lw=2, label="FIFO door node (this model)")
    axs[0].step(t_f3, n, where="post", color="#eb6834", lw=2, ls="--", label="HyDEFS door edge f3(1,c,2c)")
    tt = np.linspace(0, T_an + 10, 200)
    axs[0].plot(tt, np.clip(1 + np.floor(c * (tt - 10 / 1.34)), 0, 100) * (tt >= 10 / 1.34), color="#0b0b0b",
                lw=1, label=f"analytic: L/v + (N-1)/c = {T_an:.1f} s")
    axs[0].set(xlabel="time (s)", ylabel="persons out", title="V1: 100 people, one 1.0 m door")
    axs[0].legend(fontsize=7, frameon=False)
    for j, c2 in enumerate((1.0, 3.0)):
        ax = axs[j + 1]
        ax.plot(p1s, ana[c2][:, 0], color="#0b0b0b", lw=1, label="paper eq. (1): max (analytic)")
        ax.plot(p1s, ana[c2][:, 1], color="#0b0b0b", lw=1, ls="--", label="paper: avg (analytic)")
        ax.plot(p1s, res[c2][:, 0], "o", ms=4, color="#2a78d6", label="this model: max")
        ax.plot(p1s, res[c2][:, 1], "s", ms=4, color="#eb6834", label="this model: avg")
        ax.set(xlabel="share of people using door 1, p1", ylabel="arrival time (s)",
               title=f"V2: HyDEFS simple scenario, c2 = {c2:.0f} p/s", ylim=(40, 145))
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Validation of the event-driven engine against analytical answers", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "q6b_validation.png", dpi=180)
    plt.close(fig)

    # ---- one example run on the Ada Lovelace network ----
    G = load_network()
    P = Params()
    df, sim = simulate(G, P, seed=1)
    print(f"\nexample run (central occupancy, seed 1): {len(df)} agents, {sim.n_events} events, "
          f"last out at {df.t_exit.max():.0f} s, mean delay in queues {df.delay.mean():.1f} s")
    print(df.groupby("exit").size().sort_values(ascending=False).to_string())
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    t = np.sort(df.t_exit.values)
    axs[0].step(np.sort(df.t_pre), np.arange(1, len(df) + 1), where="post", color="#52514e", lw=1.5,
                label="started moving (pre-movement over)")
    axs[0].step(t, np.arange(1, len(t) + 1), where="post", color="#2a78d6", lw=2, label="reached a final exit")
    axs[0].set(xlabel="time after alarm (s)", ylabel="persons", title="Example run: cumulative counts")
    axs[0].legend(fontsize=8, frameon=False)
    busiest = sorted(sim.qlog, key=lambda n: -max(q for _, q in sim.qlog[n]))[:4]
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
    for n, col in zip(busiest, cols):
        tq = np.array(sim.qlog[n])
        axs[1].step(tq[:, 0], tq[:, 1], where="post", color=col, lw=1.5, label=n)
    axs[1].set(xlabel="time after alarm (s)", ylabel="persons queuing", title="Example run: busiest queues")
    axs[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "q6b_example_run.png", dpi=180)
    plt.close(fig)
