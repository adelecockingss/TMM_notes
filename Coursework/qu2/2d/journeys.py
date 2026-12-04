# TMM Coursework Q2(d): journey searches on the BODS feed (Bristol & Bath), for comparison
# with Google Maps.
# Run from this folder: python journeys.py      (about 2 minutes)
# Uses the part (c) code in ../2c. Results are printed and saved to journeys_output.txt.
# To add a journey, add a line to JOURNEYS. To compare with Google Maps, search the same
# origin, destination, day (Wednesday 9 December 2026) and "Depart at" time by hand.
#
# Reading a path: in the part (a) model every node is a bus call, so a path can only start
# and finish at a call. Two consequences are handled in describe():
#   * walking away from the origin goes through a call at the origin first (just standing
#     at the stop, not a ride), so it is reported as "start at ... walk to ...";
#   * walking to the destination has to end at some bus call there, so the real arrival time
#     is the end of the last ride plus the walking time, not the time of that call.

# %% Imports and settings
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "2c"))
import gtfs_graph as gg
from build_graphs import build_feed, FEEDS, GTFS

FEED = "BODS"

JOURNEYS = [  # (from, to, leave at): a stop name, or an exact stop_id when a name is used
    #            in more than one place (look it up in ../GTFS/<feed>/stops.txt)
    ("Temple Meads", "Bath Bus Station", "09:00"),               # 1 direct
    ("Southmead Hospital", "Hengrove Park", "09:00"),            # 2 across the city
    ("Emersons Green", "Ashton Gate", "09:00"),                  # 3 east to west, one change
    ("Royal United Hospital", "Keynsham Station", "09:00"),      # 4 Bath local + intercity
    ("Weston-super-Mare Station", "Airport Bus Station", "09:00"),  # 5 infrequent services
    ("01000053227", "0100BRA10087", "09:00"),                    # 6 Anchor Road -> Vicarage Road
    ("Temple Meads", "Bath Bus Station", "23:00"),               # 7 late evening
]

# (Bishopsworth); both names exist twice
WALK = dict(d_max=300, v_walk=1.25, tau_walk=2)    # walking settings from part (a)
out = []


def say(text=""):
    print(text)
    out.append(text)


# %% Build the network twice: without walking (lazy passenger) and with walking
calls, G = build_feed(FEED)
G_walk = gg.build_graph(calls, walk=True, **WALK)
stops = gg.load_stops(GTFS / FEEDS[FEED][0])


def find_place(name, radius=250):
    """A place = every served stop within `radius` m of the busiest stop named `name`.

    Big interchanges are often split into separate stops (e.g. one per bay at Bristol
    Airport, each used by a different route), and Google Maps searches from a place, not a
    single stop, so the journey may start or finish at any stop in the group.
    """
    hit = stops[(stops.stop_id == name)
                | stops.stop_name.str.contains(name, case=False, na=False)]
    keys = set(hit.stop_key) | set(hit.stop_id)
    served = calls[calls.stop_key.isin(keys)]
    if served.empty:
        raise ValueError(f"no stop called '{name}' is served in this network")
    centre = served[served.stop_key == served.stop_key.value_counts().idxmax()].iloc[0]
    lat0 = np.radians(centre.stop_lat)
    d = np.hypot((calls.stop_lon - centre.stop_lon) * 111_320 * np.cos(lat0),
                 (calls.stop_lat - centre.stop_lat) * 110_574)
    return set(calls.stop_key[d <= radius])


def journey_between(G, origins, dests, t0):
    """gg.journey() for groups of stops: virtual source S joined to every departure from any
    origin stop at or after t0 (weight t_i - t0); every call at any destination stop joined
    to the virtual destination D (weight 0); Dijkstra from S to D."""
    n, t = G["n"], calls.t.to_numpy()
    S, D = n, n + 1
    starts = np.flatnonzero(calls.stop_key.isin(origins).to_numpy() & (t >= t0)
                            & ~calls.is_last.to_numpy() & (calls.pickup_type != "1").to_numpy())
    ends = np.flatnonzero(calls.stop_key.isin(dests).to_numpy() & ~calls.is_first.to_numpy())
    src = np.concatenate([G["src"], np.full(len(starts), S), ends])
    dst = np.concatenate([G["dst"], starts, np.full(len(ends), D)])
    w = np.concatenate([G["w"], t[starts] - t0, np.zeros(len(ends))])
    A = gg.coo_matrix((w + 1e-6, (src, dst)), shape=(n + 2, n + 2)).tocsr()
    dist, pred = gg.dijkstra(A, indices=S, return_predecessors=True)
    if np.isinf(dist[D]):
        return None
    path, v = [], pred[D]
    while v != S:
        path.append(v)
        v = pred[v]
    return path[::-1]


def edge_kind(G, i, j):
    """Kind of the edge i -> j (travel, transfer or walk)."""
    k = G["kind"][(G["src"] == i) & (G["dst"] == j)]
    return int(k[0])


def walk_minutes(i, j):
    """Walking time between the stops of calls i and j, as in build_graph."""
    lat0 = np.radians(calls.stop_lat[i])
    dx = (calls.stop_lon[j] - calls.stop_lon[i]) * 111_320 * np.cos(lat0)
    dy = (calls.stop_lat[j] - calls.stop_lat[i]) * 110_574
    return np.hypot(dx, dy), np.hypot(dx, dy) / WALK["v_walk"] / 60


def describe(G, path, t0):
    """Turn a node path into readable steps; returns (lines, arrival time, rides)."""
    kinds = [edge_kind(G, a, b) for a, b in zip(path[:-1], path[1:])]
    lines, rides, arrive, i = [], 0, calls.t[path[0]], 0
    while i < len(kinds):
        a = path[i]
        if kinds[i] == gg.TRAVEL:                  # a ride: follow travel edges on one trip
            j = i
            while j < len(kinds) and kinds[j] == gg.TRAVEL:
                j += 1
            b = path[j]
            route = calls.route_short_name[a]
            lines.append(f"ride {route:<5} {gg.hm(calls.t[a])} {calls.stop_name[a]}  ->  "
                         f"{gg.hm(calls.t[b])} {calls.stop_name[b]}")
            rides += 1
            arrive = calls.t[b]
            i = j
        else:                                      # a change at the stop, or a walk
            b = path[i + 1]
            if kinds[i] == gg.WALK:
                d, tw = walk_minutes(a, b)
                lines.append(f"walk  {calls.stop_name[a]} -> {calls.stop_name[b]} "
                             f"({d:.0f} m, {tw:.0f} min)")
                arrive = (arrive if rides else t0) + tw
            if i + 1 < len(kinds):                 # waiting for the next ride
                lines.append(f"wait  until {gg.hm(calls.t[b])} at {calls.stop_name[b]}")
            i += 1
    if rides == 0:
        arrive = calls.t[path[-1]]
    return lines, arrive, rides


def node_path(G, path, t0, compact=True):
    """The path through the graph as nodes v = (s, t, r, k) and the edges between them,
    from the virtual source S to the virtual destination D, as defined in part (a).
    compact=True shortens a long run of travel edges on one trip to its first and last node."""
    t = calls.t
    def node(v):
        return (f"v = ({calls.stop_name[v]}, {gg.hm(t[v])}, route {calls.route_short_name[v]} "
                f"trip {calls.trip_id[v][:10]}.., k={calls.k[v]})")
    kinds = [edge_kind(G, a, b) for a, b in zip(path[:-1], path[1:])]
    lines = [f"S  (virtual source, t0 = {gg.hm(t0)})",
             f"     --start edge, wait {t[path[0]] - t0:.0f} min-->", node(path[0])]
    i = 0
    while i < len(kinds):
        if compact and kinds[i] == gg.TRAVEL:
            j = i
            while j < len(kinds) and kinds[j] == gg.TRAVEL:
                j += 1
            if j - i > 2:
                lines += [f"     --{j - i} travel edges ({j - i - 1} intermediate stops), "
                          f"{t[path[j]] - t[path[i]]:.0f} min-->", node(path[j])]
                i = j
                continue
        name = {gg.TRAVEL: "travel", gg.TRANSFER: "transfer", gg.WALK: "walk"}[kinds[i]]
        lines += [f"     --{name} edge, {t[path[i + 1]] - t[path[i]]:.0f} min-->", node(path[i + 1])]
        i += 1
    lines += ["     --end edge, 0 min-->", "D  (virtual destination)",
              f"T(P) = sum of edge weights = {t[path[-1]] - t0:.0f} min "
              f"({len(path)} nodes, {len(path) + 1} edges including S and D)"]
    return lines


def search(G, origin, dest, depart):
    """Returns (itinerary lines, node path lines, full node path lines)."""
    h, m = map(int, depart.split(":"))
    t0 = h * 60 + m
    path = journey_between(G, find_place(origin), find_place(dest), t0)
    if path is None:
        return ["no journey found"], ["no path from S to D"], ["no path from S to D"]
    lines, arrive, rides = describe(G, path, t0)
    lines += [f"ARRIVE {gg.hm(arrive)}: {arrive - t0:.0f} min after {depart}, "
              f"{rides} bus(es), {max(rides - 1, 0)} change(s)"]
    return lines, node_path(G, path, t0), node_path(G, path, t0, compact=False)


# %% Search each journey, with and without walking
say(f"Journey searches on {FEED}, Wednesday 9 December 2026")
paths, paths_full = [], []
for origin, dest, depart in JOURNEYS:
    name = lambda p: stops.stop_name[stops.stop_id == p].iloc[0] if (stops.stop_id == p).any() else p
    title = (f"{name(origin)} ({len(find_place(origin))} stops) -> {name(dest)} "
             f"({len(find_place(dest))} stops), leaving {depart}")
    say(f"\n{title}")
    for label, graph in [("no walking (lazy passenger)", G), ("with walking", G_walk)]:
        lines, nodes, nodes_full = search(graph, origin, dest, depart)
        say(f"  {label}:")
        for line in lines:
            say(f"    {line}")
        paths += [f"\n{title} - {label}"] + [f"  {x}" for x in nodes]
        paths_full += [f"\n{title} - {label}"] + [f"  {x}" for x in nodes_full]

(HERE / "journeys_output.txt").write_text("\n".join(out), encoding="utf-8")
(HERE / "journeys_paths.txt").write_text("\n".join(paths), encoding="utf-8")
(HERE / "journeys_paths_full.txt").write_text("\n".join(paths_full), encoding="utf-8")
print("\nsaved to journeys_output.txt, journeys_paths.txt and journeys_paths_full.txt")
